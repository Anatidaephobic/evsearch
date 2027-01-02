"""Use the reranker in ordinary search (the launcher, ``/v1/search`` and ``evsearch search``).

Search finds its passages as before. Then the text passages among the best 20 are read again next
to the query and re-sorted into each other's places; pictures, sound and video keep theirs. It
happens only when the rerank model is already downloaded and the switch is on, and whenever it
can't, the first order stands: search never fails or downloads anything because of it.

:meth:`SearchReranker.status` also says whether it's worth it on this computer
(:mod:`evsearch.rerank_fit`): at first from the speed check, and from real timings once it has run.

The switch is saved in ``rerank.json`` in evsearch's data folder. Until someone sets it, it is on
exactly when the model has been downloaded.
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, ContextManager, Optional, Sequence

from .reranker import (
    DEFAULT_RERANK_MODEL,
    RerankError,
    Reranker,
    RerankNoRoom,
    RerankUnsupported,
)
from . import rerank_fit
from . import reranker as rerank_model
from .llama_runtime import Device

RERANK_DEPTH = 20
# After a failure (no GPU, card full), leave search alone for a while instead of trying on every key.
RETRY_AFTER_SECONDS = 60.0
# A search with fewer passages than this says little about how long a usual one takes.
TIMED_PASSAGES = 10
# The launcher asks for the status every second or two, and each look at the card starts a process.
_CARD_SECONDS = 4.0
_NO_CARD = "Needs a graphics card, and evsearch found none it can use."


def _has_torch() -> bool:
    return importlib.util.find_spec("torch") is not None


def settings_path() -> Path:
    from .llama_runtime import data_dir

    return data_dir() / "rerank.json"


def load_switch() -> Optional[bool]:
    try:
        value = json.loads(settings_path().read_text(encoding="utf-8")).get("enabled")
    except (OSError, ValueError, AttributeError):
        return None
    return value if isinstance(value, bool) else None


def save_switch(enabled: bool) -> None:
    path = settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".tmp")
    partial.write_text(json.dumps({"enabled": bool(enabled)}), encoding="utf-8")
    partial.replace(path)


def download_rerank_model(model_id: str, *, backend: str) -> None:
    """Fetch the model for the switch. With llama.cpp, look for a card first: it's 0.6 GB for nothing without."""
    if backend == "llama":
        from . import llama_rerank
        from .llama_runtime import ensure_server

        ensure_server(llama_rerank.flavor(), quiet=True)
        if not _on_processor() and llama_rerank.graphics_memory_mib() is None:
            raise RerankUnsupported(_NO_CARD)
    rerank_model.download_rerank_model(model_id, backend=backend)


def _on_processor() -> bool:
    """Whether someone asked for reranking on the processor (an environment variable, for testing)."""
    return os.environ.get("EVSEARCH_RERANK_DEVICE", "").strip().lower() == "cpu"


def _own_embedding_model() -> bool:
    """Whether search uses a model of your own, so evsearch's isn't on the card."""
    from .own_model import OwnModelError, load_choice

    try:
        return load_choice() is not None
    except OwnModelError:
        return False


def sample_search() -> tuple[str, list[str]]:
    """A query and 20 passages of about 300 words, the size a file is cut into."""
    from .runtime_pick import text_set

    texts, queries = text_set()
    passages = [" ".join(texts[(start + i) % len(texts)] for i in range(20)) for start in range(RERANK_DEPTH)]
    return queries[0], passages


class SearchReranker:
    """One reranker, as search uses it."""

    def __init__(self, reranker: Reranker) -> None:
        self.reranker = reranker
        # Set by the server: whether the speed check is going, and whether search's own model is loaded.
        self.checking: Callable[[], bool] = lambda: False
        self.search_loaded: Callable[[], bool] = lambda: False
        self.timing = False
        self._no_room = False
        self._card_seen: Optional[tuple[float, Any]] = None
        self._timing_key: Optional[str] = None
        self.downloading = False
        self.error: Optional[str] = None
        self._retry_at = 0.0
        self._lock = threading.Lock()

    def enabled(self) -> bool:
        saved = load_switch()
        return self.reranker.is_downloaded() if saved is None else saved

    def ready(self) -> bool:
        """Whether a search should try to rerank. Cheap: it doesn't import PyTorch."""
        return (
            self.reranker.backend != "mlx"
            and (self.reranker.backend == "llama" or _has_torch())
            and time.monotonic() >= self._retry_at
            and self.reranker.is_downloaded()
            and self.enabled()
        )

    def candidates(self, hits: Sequence[Any]) -> list[int]:
        """Positions of the hits to re-sort: text passages near the top."""
        if any(getattr(hit, "is_lookup", False) for hit in hits):
            return []  # The query is a code or ID (like TRX50): the exact match should stay first.
        slots = [
            i for i, hit in enumerate(hits[:RERANK_DEPTH])
            if hit.centering_bucket == "text" and hit.chunk_id is not None
        ]
        return slots if len(slots) > 1 else []

    def reorder(self, store: Any, query: str, hits: Sequence[Any]) -> tuple[list[int], dict[int, float]]:
        """A new order for ``hits`` (their old positions) and the score of each re-sorted one.

        With nothing to do, or when reranking can't run, the old order and no scores.
        """
        order = list(range(len(hits)))
        slots = self.candidates(hits)
        if not slots:
            return order, {}
        texts = store.get_chunk_texts([hits[i].chunk_id for i in slots])
        slots = [i for i in slots if texts.get(hits[i].chunk_id)]
        if len(slots) < 2:
            return order, {}
        warm = getattr(self.reranker, "is_loaded", False)
        started = time.perf_counter()
        try:
            scores = dict(zip(slots, self.reranker.score(query, [texts[hits[i].chunk_id] for i in slots])))
        except ValueError as exc:  # A very long query: only this search goes without.
            self.error = str(exc)
            return order, {}
        except Exception as exc:  # Search must answer whatever goes wrong here.
            self.error = str(exc)
            self._no_room = isinstance(exc, RerankNoRoom)
            self._retry_at = time.monotonic() + RETRY_AFTER_SECONDS
            print(f"Search kept its first order: {exc}", file=sys.stderr, flush=True)
            return order, {}
        seconds = time.perf_counter() - started
        self.error, self._no_room = None, False
        if warm and len(slots) >= TIMED_PASSAGES:
            self._remember(seconds, search=True)
        for slot, source in zip(slots, sorted(slots, key=lambda i: (-scores[i], i))):
            order[slot] = source
        return order, scores

    # --- the launcher's switch ----------------------------------------------------

    def unsupported_reason(self) -> Optional[str]:
        """Why this computer can't rerank, in plain words, or None. May import PyTorch."""
        if self.reranker.backend == "mlx":
            return "Not on a Mac yet."
        if self.reranker.backend == "llama":
            from . import llama_rerank

            return self._llama_reason(llama_rerank.flavor())
        if not _has_torch():
            return "Needs PyTorch, which this install doesn't have."
        try:
            self.reranker.pick_device()
        except (RerankError, RerankUnsupported):
            return "Needs a graphics card that PyTorch can use."
        return self._size_reason("torch")

    def _llama_reason(self, flavor: str, by_hand: bool = False) -> Optional[str]:
        if self.reranker.model_id != DEFAULT_RERANK_MODEL:
            return "This rerank model needs PyTorch."
        if _on_processor() or not self._llama_here():
            return None  # Turning it on downloads llama.cpp too, and looks for a card then.
        card = self._card()
        if card is None or os.environ.get("EVSEARCH_DEVICE", "").strip().lower() == "cpu":
            return _NO_CARD
        small = self._size_reason("llama")
        if small is None and flavor == "cpu":
            return self._processor_reason(rerank_fit.friendly_name(card.description), by_hand=by_hand)
        return small

    def _processor_reason(self, name: str, *, by_hand: bool) -> str:
        from .runtime_pick import load_choice, load_pick

        if by_hand or load_pick() == "llama-cpu":
            return f"You picked the processor as the engine. The reranker needs your {name}."
        if ((load_choice() or {}).get("llama") or {}).get("flavor") != "cpu":  # Set by a variable.
            return f"evsearch is set to run on the processor. The reranker needs your {name}."
        # The card is big enough, so the speed check passed it over for want of free memory.
        return (f"Your {name} was short of memory during the speed check, so search runs on the processor. "
                "Close games and check the speed again in Settings.")

    def _llama_here(self) -> bool:
        from .llama_runtime import find_server

        return find_server("vulkan") is not None

    def _size_reason(self, backend: str) -> Optional[str]:
        card = self._card()
        # Having run here counts for more than what it should need.
        if card is None or self._timings().seconds(f"{backend}:{card.description}") is not None:
            return None
        return rerank_fit.too_small(card, self.reranker.needed_mib() + self._search_mib())

    def _card(self) -> Optional[Any]:
        from . import llama_rerank

        now = time.monotonic()
        if self._card_seen is None or now - self._card_seen[0] > _CARD_SECONDS:
            self._card_seen = (now, llama_rerank.card())
        card = self._card_seen[1]
        if card is None and self.reranker.backend == "torch" and not self._llama_here():
            # PyTorch runs without llama.cpp, which is what knows the card's name and memory.
            return Device("", "graphics card", None, None)
        return card

    def _search_mib(self) -> int:
        return 0 if _own_embedding_model() else rerank_fit.SEARCH_MIB

    def status(self, engine: Optional[str] = None) -> dict[str, Any]:
        """What the switch in setup and Settings shows.

        ``engine`` is one picked in setup (a key of ``runtime_pick.ENGINES``) that isn't in use yet:
        the answer is then for that one.
        """
        own = self.reranker
        backend = own.backend
        if engine is not None and backend != "mlx":
            backend = "torch" if engine == "torch" else "llama"
        reranker = own if backend == own.backend else Reranker(own.model_id, backend=backend)
        if reranker is not own and backend == "torch":
            # Not added, or not loaded here yet: PyTorch is only offered for cards it can use.
            reason = None if not self._llama_here() or self._card() is not None else _NO_CARD
            reason = reason or self._size_reason("torch")
        elif engine is not None and backend == "llama":
            reason = self._llama_reason("cpu" if engine == "llama-cpu" else "vulkan", by_hand=True)
        else:
            reason = self.unsupported_reason()
        fit = None
        if backend != "mlx":
            fit = rerank_fit.cannot(reason) if reason is not None else self._fit(reranker)
        return {
            "model": reranker.model_id,
            "supported": reason is None,
            "reason": reason,
            "downloaded": reranker.is_downloaded(),
            "enabled": reason is None and self.enabled(),
            "downloading": self.downloading,
            "timing": self.timing,
            "download_gb": reranker.download_gb(),
            # "fit" says it when there's no room, and keeps looking at how much there is.
            "error": None if self._no_room else self.error,
            "fit": fit,
        }

    def _fit(self, reranker: Reranker) -> dict[str, Any]:
        from .runtime_pick import load_choice

        card = self._card()
        seconds, estimated = None, False
        if card is not None:
            seconds = self._timings().seconds(f"{reranker.backend}:{card.description}")
            if seconds is None and reranker.model_id == DEFAULT_RERANK_MODEL:
                seconds = rerank_fit.estimate(load_choice(), reranker.backend, card.description)
                estimated = seconds is not None
        # The speed check fills the card itself, so the free memory means nothing while it runs.
        if self.checking():
            if seconds is None:
                return rerank_fit.checking()
            return rerank_fit.judge(card, seconds, estimated=estimated)
        if reranker.is_loaded or _on_processor():
            return rerank_fit.judge(card, seconds, estimated=estimated)
        needed = reranker.needed_mib() + (0 if self.search_loaded() else self._search_mib())
        return rerank_fit.judge(card, seconds, estimated=estimated, needed_mib=needed)

    # --- timing it --------------------------------------------------------------------

    def _timings(self) -> rerank_fit.Timings:
        return rerank_fit.Timings(settings_path().with_name("rerank-speed.json"))

    def _remember(self, seconds: float, *, search: bool) -> None:
        if self._timing_key is None:
            card = self._card()
            if card is None or _on_processor():
                return
            self._timing_key = f"{self.reranker.backend}:{card.description}"
        try:
            self._timings().add(self._timing_key, seconds, search=search)
        except OSError as exc:  # A full disk mustn't cost a search its new order.
            print(f"Couldn't save how long reranking took: {exc}", file=sys.stderr, flush=True)

    def time_when_ready(self, quiet: Optional[Callable[[], ContextManager[Any]]] = None) -> None:
        """Once the model is here, rerank one made-up search in the background and remember the time.

        ``quiet`` keeps indexing off the graphics card meanwhile. Does nothing if it was timed before.
        """
        with self._lock:
            if self.timing or not self.enabled() and not self.downloading:
                return
            self.timing = True
        threading.Thread(target=self._time, args=(quiet or contextlib.nullcontext,),
                         name="evsearch-reranker-timing", daemon=True).start()

    def _time(self, quiet: Callable[[], ContextManager[Any]]) -> None:
        try:
            while self.downloading or self.checking():
                time.sleep(0.5)
            card = self._card()
            if card is None or _on_processor() or not self.ready():
                return
            if self._timings().seconds(f"{self.reranker.backend}:{card.description}") is not None:
                return
            query, passages = sample_search()
            self.reranker.score(query, passages[:2])  # Loads it, which isn't part of a usual search.
            with quiet():
                started = time.perf_counter()
                self.reranker.score(query, passages)
                self._remember(time.perf_counter() - started, search=False)
            self.error, self._no_room = None, False
        except Exception as exc:  # The verdict stays an estimate, and the next search tries again.
            self.error, self._no_room = str(exc), isinstance(exc, RerankNoRoom)
            self._retry_at = time.monotonic() + RETRY_AFTER_SECONDS
        finally:
            self.timing = False

    def set_enabled(self, enabled: bool) -> None:
        """Save the switch. Turning it on downloads the model if it isn't here yet."""
        if enabled and (reason := self.unsupported_reason()) is not None:
            raise RerankUnsupported(reason)
        save_switch(enabled)
        self._retry_at = 0.0
        self.error = None
        self._no_room = False
        if not enabled:
            self.reranker.unload()
            return
        with self._lock:
            if self.downloading or self.reranker.is_downloaded():
                return
            self.downloading = True
        threading.Thread(target=self._download, name="evsearch-reranker-download", daemon=True).start()

    def _download(self) -> None:
        try:
            download_rerank_model(self.reranker.model_id, backend=self.reranker.backend)
        except Exception as exc:
            self.error = f"The download didn't finish: {exc}"
        finally:
            self.downloading = False
