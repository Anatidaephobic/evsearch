"""Use the reranker in ordinary search (the launcher, ``/v1/search`` and ``evsearch search``).

Search finds its passages as before. Then the text passages among the best 20 are read again next
to the query and re-sorted into each other's places; pictures, sound and video keep theirs. It
happens only when the rerank model is already downloaded and the switch is on, and whenever it
can't, the first order stands: search never fails or downloads anything because of it.

The switch is saved in ``rerank.json`` in evsearch's data folder. Until someone sets it, it is on
exactly when the model has been downloaded.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any, Optional, Sequence

from . import downloads
from .reranker import (
    DEFAULT_RERANK_MODEL,
    RerankError,
    Reranker,
    RerankUnsupported,
    download_rerank_model,
)

RERANK_DEPTH = 20
# After a failure (no GPU, card full), leave search alone for a while instead of trying on every key.
RETRY_AFTER_SECONDS = 60.0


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


class SearchReranker:
    """One reranker, as search uses it."""

    def __init__(self, reranker: Reranker) -> None:
        self.reranker = reranker
        self.downloading = False
        self.error: Optional[str] = None
        # The download going on, for the progress bar.
        self.progress: Optional[dict[str, Any]] = None
        self._cancel = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.runs = 0  # Downloads started, to tell one from the next.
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
        try:
            scores = dict(zip(slots, self.reranker.score(query, [texts[hits[i].chunk_id] for i in slots])))
        except ValueError as exc:  # A very long query: only this search goes without.
            self.error = str(exc)
            return order, {}
        except Exception as exc:  # Search must answer whatever goes wrong here.
            self.error = str(exc)
            self._retry_at = time.monotonic() + RETRY_AFTER_SECONDS
            print(f"Search kept its first order: {exc}", file=sys.stderr, flush=True)
            return order, {}
        self.error = None
        for slot, source in zip(slots, sorted(slots, key=lambda i: (-scores[i], i))):
            order[slot] = source
        return order, scores

    # --- the launcher's switch ----------------------------------------------------

    def unsupported_reason(self) -> Optional[str]:
        """Why this computer can't rerank, in plain words, or None. May import PyTorch."""
        if self.reranker.backend == "mlx":
            return "Not on a Mac yet."
        if self.reranker.backend == "llama":
            return self._llama_unsupported_reason()
        if not _has_torch():
            return "Needs PyTorch, which this install doesn't have."
        try:
            self.reranker.pick_device()
        except (RerankError, RerankUnsupported):
            return "Needs a graphics card that PyTorch can use."
        return None

    def _llama_unsupported_reason(self) -> Optional[str]:
        from . import llama_rerank

        if self.reranker.model_id != DEFAULT_RERANK_MODEL:
            return "This rerank model needs PyTorch."
        if llama_rerank.find_server() is None:
            return None  # Turning it on downloads llama.cpp too.
        try:
            self.reranker.pick_device()
        except (RerankError, RerankUnsupported):
            return "Needs a graphics card that llama.cpp can use."
        return None

    def status(self) -> dict[str, Any]:
        reason = self.unsupported_reason()
        return {
            "model": self.reranker.model_id,
            "supported": reason is None,
            "reason": reason,
            "downloaded": self.reranker.is_downloaded(),
            "enabled": reason is None and self.enabled(),
            "downloading": self.downloading,
            "download_gb": self.reranker.download_gb(),
            "error": self.error,
        }

    def set_enabled(self, enabled: bool) -> None:
        """Save the switch. Turning it on downloads the model if it isn't here yet."""
        if enabled and (reason := self.unsupported_reason()) is not None:
            raise RerankUnsupported(reason)
        save_switch(enabled)
        self._retry_at = 0.0
        self.error = None
        if not enabled:
            self.reranker.unload()
            return
        stopping = self._thread
        if stopping is not None and self._cancel.is_set():
            stopping.join(10)  # A stopped download is still winding up.
        with self._lock:
            if self.downloading or self.reranker.is_downloaded():
                return
            self.downloading = True
            self.runs += 1
            self._cancel.clear()
        self._thread = threading.Thread(target=self._download, name="evsearch-reranker-download", daemon=True)
        self._thread.start()

    def stop_download(self) -> bool:
        """Stop the download; what arrived is kept. False when none is going."""
        with self._lock:
            if not self.downloading:
                return False
            self._cancel.set()
        return True

    def _download(self) -> None:
        try:
            with downloads.reporting(lambda progress: setattr(self, "progress", progress or None), self._cancel):
                download_rerank_model(self.reranker.model_id, backend=self.reranker.backend)
        except downloads.Stopped:
            pass
        except Exception as exc:
            self.error = f"The download didn't finish: {exc}"
        finally:
            self.progress = None
            self.downloading = False
