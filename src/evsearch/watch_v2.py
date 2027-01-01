"""Three-phase, two-pass watch scheduler and interactive GPU gate."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
import sys
import threading
import time
from collections import Counter, defaultdict
from contextlib import ExitStack, closing, contextmanager
from dataclasses import asdict, dataclass, field, replace
from functools import partial
from importlib.metadata import version
from itertools import islice, product
from pathlib import Path
from tempfile import TemporaryDirectory, gettempdir
from typing import Any, Callable, Iterable, Iterator, Optional, Protocol, Sequence
from weakref import finalize

import numpy as np

from . import _fsio, _iwork, _watch_cpu, _watch_discovery, _watch_reconcile, chunking_v2, fs_guards, media_v2, ranking_v2
from ._watch_state import FileStage, QueuedFile, RootScan, WatchState
from .engine import DEFAULT_MODEL_ID, has_audio_stream
from .engine_common import (
    ImageDecodeError,
    decode_text_bytes,
    ffmpeg_install_hint,
    has_video_stream,
    missing_audio_tools,
    read_text_file,
)
from .macos_helper import MAX_HTML_RENDER_BYTES
from .macos_helper import HelperClient as MacHelperClient
from .linux_helper import LinuxHelperClient
from .windows_helper import WindowsHelperClient

# The optional helper for this platform, under one name so callers and tests
# replace a single factory.
HelperClient = (WindowsHelperClient if sys.platform == "win32"
                else LinuxHelperClient if sys.platform.startswith("linux") else MacHelperClient)
from .store import (
    AUDIO_EXTENSIONS,
    CODE_EXTENSIONS,
    IMAGE_EXTENSIONS,
    TEXT_EXTENSIONS,
    VIDEO_EXTENSIONS,
)
from .own_model import engine_for, is_own
from .store_v2 import DEFAULT_DB_V2_PATH, ChunkInput, StoreV2, sqlite_int

_TS_EXTENSIONS: frozenset[str] = frozenset({".ts", ".mts", ".m2ts"})
_OFFICE_EPUB_EXTENSIONS: frozenset[str] = frozenset({".docx", ".pptx", ".xlsx", ".epub"})
_HTML_EXTENSIONS: frozenset[str] = frozenset({".html", ".htm", ".xhtml"})
_JSON_EXTENSIONS: frozenset[str] = frozenset({".json", ".jsonl", ".ndjson"})
_SUBTITLE_EXTENSIONS = frozenset({".srt", ".vtt"})
_MARKDOWN_EXTENSIONS = frozenset({".md", ".markdown", ".mdx"})
_README_NAMES = ("readme", "readme.md", "readme.markdown", "readme.txt", "readme.rst")
_CAPTION_EXTENSIONS = (".caption", ".txt", ".description")
_MAX_CAPTION_BYTES = 16 * 1024
_PHASES = ("text", "vision", "audio")
_GOLDEN_TEXT = "EmbeddingGemma golden reference: A quiet river flows beneath the old stone bridge."
_GIST_DEV = -1  # Negative inodes reserve a separate namespace from OS stat tuples.
_CPU_RECHECK_SECONDS = 3.0
_FILES_PER_ROOT = 8  # Directories whose README lookup is remembered across nearby files.
# Files gathered per root before one pass over the towers (text, then vision, then audio).
# Each tower is loaded once per window instead of once per few files, which on a mixed folder
# cut the model swaps to about a sixth (Kata ctm3). Per-file cursors are saved as each file's
# phase finishes, so an interrupted window resumes where it stopped.
_FILES_PER_WINDOW = 48
# Discovery fills a window for at most this long before the files found so far are indexed.
_WINDOW_FILL_SECONDS = 5.0
_LABELS_PER_SLICE = 4
_GISTS_PER_SLICE = 2
_GIST_REVIEW_ENTRIES = 256  # Don't turn a reconciliation page into a wide directory crawl.
# Each root gets its own phase batch so a text-heavy peer cannot claim
# the second root's turn for vision/audio work.
_ROOTS_PER_ROUND = 1
_PHASE_RESIDENT_BYTES: dict[str, int] = {
    "text": 275 * 1024 * 1024,
    "vision": 595 * 1024 * 1024,
    "audio": 857 * 1024 * 1024,
}


def default_interactive_lock_path() -> Path:
    override = (os.environ.get("EVSEARCH_INTERACTIVE_LOCK") or "").strip()
    return Path(override).expanduser() if override else Path(gettempdir()) / f"evsearch-interactive-{_fsio.user_tag()}.lock"


class InteractiveGPUGate:
    """Bounded interactive priority within a process and across an optional lock file."""

    def __init__(self, lock_path: Path | None = None) -> None:
        self._cond = threading.Condition()
        self._in_flight_interactive = 0
        self._lock_path = lock_path
        self._fd: int | None = None
        self._close_fd: finalize | None = None
        self._last_activity: float | None = None

    def _open_lock(self, *, create: bool) -> int | None:
        # Called with the condition held. Never unlink the rendezvous inode.
        if self._fd is None and self._lock_path is not None:
            try:
                fd = _fsio.open_lock_file(self._lock_path, create=create)
            except (OSError, ValueError):
                return None
            usable = False
            try:
                st = os.fstat(fd)
                usable = stat.S_ISREG(st.st_mode) and _fsio.owned_by_current_user(st)
            except OSError:
                pass
            finally:
                if not usable:
                    os.close(fd)
            if not usable:
                return None
            self._fd = fd
            self._close_fd = finalize(self, os.close, fd)
        return self._fd

    def _close_lock(self) -> None:
        if self._close_fd is not None:
            try:
                self._close_fd()
            except OSError:
                pass
        self._fd = self._close_fd = None

    def _unlock(self) -> None:
        if self._fd is not None:
            try:
                _fsio.unlock(self._fd)
            except OSError:
                pass
            self._close_lock()

    def _mark_activity(self) -> None:
        # Called with the condition held. The lock file's mtime tells a Watch run in another
        # process that someone searched a moment ago, so it can let a burst of searches go first.
        self._last_activity = time.monotonic()
        if self._lock_path is not None:
            try:
                os.utime(self._lock_path)
            except (OSError, ValueError, NotImplementedError):
                pass

    def recently_active(self, linger: float) -> bool:
        """True while interactive work ended less than `linger` seconds ago, here or in another process."""
        if linger <= 0.0:
            return False
        last = self._last_activity
        if last is not None and time.monotonic() - last < linger:
            return True
        if self._lock_path is None:
            return False
        try:
            st = os.stat(self._lock_path, follow_symlinks=False)
        except (OSError, ValueError):
            return False
        if not stat.S_ISREG(st.st_mode) or not _fsio.owned_by_current_user(st):
            return False
        age = time.time() - st.st_mtime
        return 0.0 <= age < linger

    @property
    def in_flight(self) -> int:
        with self._cond:
            return self._in_flight_interactive

    @property
    def is_busy(self) -> bool:
        return self.in_flight > 0

    @contextmanager
    def interactive(self) -> Iterator[None]:
        """Mark an interactive GPU request as active, waking background waiters on exit."""
        with self._cond:
            if self._in_flight_interactive == 0 and (fd := self._open_lock(create=True)) is not None:
                try:
                    _fsio.lock_shared(fd)
                except OSError:
                    pass  # Interactive work must not wait or fail at the priority gate.
            self._in_flight_interactive += 1
            self._mark_activity()
        try:
            yield
        finally:
            with self._cond:
                self._in_flight_interactive -= 1
                self._mark_activity()
                if self._in_flight_interactive == 0:
                    self._unlock()
                    self._cond.notify_all()

    def yield_if_busy(self, timeout: float = 0.25, *, linger: float = 0.0) -> bool:
        """Wait up to `timeout` seconds while interactive work is active; return True if yielded.

        With `linger`, also wait while interactive work ended less than `linger` seconds ago, so
        background work stays out of the way between the searches of someone still typing.
        """
        deadline = time.monotonic() + max(0.0, float(timeout))
        yielded = False
        try:
            while True:
                with self._cond:
                    while self._in_flight_interactive:
                        yielded = True
                        remaining = deadline - time.monotonic()
                        if remaining <= 0.0:
                            return yielded
                        self._cond.wait(timeout=remaining)
                    if (fd := self._open_lock(create=False)) is None:
                        if not self.recently_active(linger):
                            return yielded
                        yielded = True
                    else:
                        try:
                            _fsio.lock_exclusive(fd)
                        except BlockingIOError:
                            yielded = True
                        except OSError:
                            return yielded
                        else:
                            self._unlock()
                            if not self.recently_active(linger):
                                return yielded
                            yielded = True
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return yielded
                time.sleep(min(0.05 if linger > 0.0 else 0.025, remaining))
        finally:
            with self._cond:
                if self._in_flight_interactive == 0:
                    self._close_lock()


class PhaseEmbedder(Protocol):
    """Minimal single-phase embedder protocol (never triggers `mode="all"` during watch)."""

    def embed_texts(self, texts: Sequence[str], *, dim: int, task: str = "Document") -> np.ndarray:
        ...

    def embed_images(
        self,
        images: Sequence[Any],
        *,
        texts: Optional[Sequence[Optional[str]]] = None,
        dim: int = 256,
        max_soft_tokens: Optional[int] = None,
    ) -> np.ndarray:
        ...

    def embed_audio(self, waveforms: Sequence[np.ndarray], *, dim: int = 256) -> np.ndarray:
        ...

    def unload(self) -> None:
        ...

    def resident_weights_bytes(self, phase: str) -> int:
        ...


class _MLXPhaseEmbedder:
    """Lazy embedder enforcing single-tower phase isolation.

    The name is historical: it wraps whichever backend `evsearch.engine` picked
    (MLX on Apple Silicon, PyTorch on Windows and Linux).
    """

    def __init__(self, model_id: str) -> None:
        self.model_id = model_id
        self._engine: Any = None
        self._active_phase: Optional[str] = None

    def _ensure_phase(self, phase: str) -> Any:
        if phase not in ("text", "vision", "audio"):
            raise ValueError(f"Unsupported background watch phase {phase!r}; never use 'all'.")
        if self._engine is None:
            from .engine import EmbeddingEngine

            self._engine = EmbeddingEngine(
                model_id=self.model_id, mode=None, auto_upgrade=False, checkpoint_text_layers=True,
            )
        if self._active_phase != phase:
            if self._active_phase is not None:
                self._engine.unload(keep_tokenizer=True)
            self._engine.load(phase)
            self._active_phase = phase
        return self._engine

    def embed_texts(self, texts: Sequence[str], *, dim: int, task: str = "Document") -> np.ndarray:
        engine = self._ensure_phase("text")
        return engine.embed_texts(list(texts), task=task, dim=dim)

    def embed_images(
        self,
        images: Sequence[Any],
        *,
        texts: Optional[Sequence[Optional[str]]] = None,
        dim: int = 256,
        max_soft_tokens: Optional[int] = None,
    ) -> np.ndarray:
        engine = self._ensure_phase("vision")
        from .engine import MultimodalItem

        items = [
            MultimodalItem(
                text=texts[i] if texts is not None else None,
                images=list(img) if isinstance(img, (list, tuple)) else [img],
            )
            for i, img in enumerate(images)
        ]
        return engine.embed_items(items, dim=dim, max_soft_tokens=max_soft_tokens)

    def embed_audio(self, waveforms: Sequence[np.ndarray], *, dim: int = 256) -> np.ndarray:
        engine = self._ensure_phase("audio")
        return engine.embed_audio(list(waveforms), dim=dim)

    @property
    def last_text_probes(self) -> Sequence[Any]:
        return self._engine.last_text_probes if self._engine is not None else ()

    @property
    def last_audio_probes(self) -> Sequence[Any]:
        return self._engine.last_audio_probes if self._engine is not None else ()

    def parity_versions(self) -> tuple[str, dict[str, str]]:
        from .audio_probe import DEFAULT_PROBE_PATH
        from .text_probe import DEFAULT_TEXT_LID_PROBE_PATH, DEFAULT_TEXT_ROLE_PROBE_PATH

        probes = {}
        for name, path in (
            ("audio", DEFAULT_PROBE_PATH), ("text", DEFAULT_TEXT_LID_PROBE_PATH),
            ("text_role", DEFAULT_TEXT_ROLE_PROBE_PATH),
        ):
            if path.is_file():
                with path.open("rb") as source:
                    probes[name] = hashlib.file_digest(source, "sha256").hexdigest()
        from .engine_common import BACKEND

        if BACKEND == "mlx":
            return version("mlx-vlm"), probes
        if BACKEND == "llama":
            from .engine_llama import version_label

            return version_label(), probes
        # Vectors from different backends/precisions differ slightly, so the
        # parity key names the backend; an index built on a Mac re-embeds here.
        return f"torch-{version('torch')}+transformers-{version('transformers')}", probes

    def unload(self) -> None:
        if self._engine is not None and self._engine.is_loaded:
            self._engine.unload(keep_tokenizer=True)
        self._active_phase = None

    def close(self) -> None:
        if self._engine is not None:
            self._engine.unload(keep_tokenizer=False)
            self._engine = None
        self._active_phase = None

    def resident_weights_bytes(self, phase: str) -> int:
        return _PHASE_RESIDENT_BYTES.get(phase, _PHASE_RESIDENT_BYTES["audio"])


def _default_apply_mlx_caps(memory_limit_bytes: int, cache_limit_bytes: int) -> None:
    """Cap MLX unified memory per phase. PyTorch has no equivalent process-wide cap; no-op there."""
    from .engine_common import BACKEND

    if BACKEND != "mlx":
        return
    import mlx.core as mx

    mx.set_memory_limit(memory_limit_bytes)
    mx.set_cache_limit(cache_limit_bytes)


@dataclass(frozen=True)
class WatchConfig:
    """Configuration for a bounded `evsearch watch` indexing slice."""

    roots: tuple[Path, ...]
    db_path: Path = DEFAULT_DB_V2_PATH
    state_dir: Path = Path.home() / ".local" / "share" / "evsearch" / "watch_state"
    scope: str = "personal"
    model_id: str = DEFAULT_MODEL_ID
    dim: int = 256
    # Wall-clock budget for one run, CPU waits included. Zero means no cap: run until the work is
    # done, waiting out busy-CPU pauses. Battery, Low Power and heat holds still stop a run at once.
    max_minutes: float = 10.0
    allow_on_battery: bool = False
    include_system: bool = False  # Alias for include=("system",); apps are separate.
    include: tuple[str, ...] = ()  # Skipped-by-default categories to index: "system", "apps".
    allow: tuple[Path, ...] = ()  # Paths indexed over every built-in rule except the hard floor.
    deny: tuple[Path, ...] = ()  # Paths never indexed. Most specific entry wins; a tie goes to deny.
    # Pause while other programs keep the CPU busy (fs_guards.evaluate_throttle). False when this
    # process already runs at low priority, where the OS makes Watch wait instead, or for an overnight
    # catch-up run. Battery, Low Power and heat holds apply either way.
    pause_when_busy: bool = True
    priority: str = "normal"  # How this process runs, in words, for the run's stats.
    first_share_chunks: int = 25
    extraction_slow_seconds: float = 10.0
    extraction_timeout_seconds: float = 45.0
    hid_micro_sleep_seconds: float = 0.05
    # A search waits for the batch in flight, then Watch stays paused while searches keep coming
    # and for `interactive_linger` seconds after the last one, up to `gpu_yield_timeout` per pause.
    gpu_yield_timeout: float = 20.0
    interactive_linger: float = 4.0
    headroom_bytes: int = 512 * 1024 * 1024
    working_floor_bytes: int = 256 * 1024 * 1024


@dataclass(frozen=True)
class DiscoveredFile:
    """Safe, non-dataless file discovered by `scan_and_reconcile`."""

    path: Path
    rel_path: str
    dir_id: int
    dir_path: Path
    kind: str
    dev: int
    ino: int
    mtime: float
    size: int
    needs_embed: bool
    needs_backfill: bool
    sidecars: tuple[Path, ...] = ()
    subtitle_stamp: list[list[Any]] = field(default_factory=list)
    policy: fs_guards.WatchEligibility | None = field(default=None, repr=False)
    directory_stamp: list[int] = field(default_factory=list, repr=False)


@dataclass(frozen=True)
class ScanSummary:
    """Results of filesystem discovery, move reconciliation, and orphan pruning."""

    files: list[DiscoveredFile]
    files_scanned: int
    files_moved: int
    files_deleted: int
    orphans_pruned: int
    skipped_dataless: int = 0
    skipped_datasets: int = 0


@dataclass
class WatchStats:
    """Execution telemetry and counters from `run_watch_slice`."""

    phase_order: list[str] = field(default_factory=list)
    files_scanned: int = 0
    files_moved: int = 0
    files_deleted: int = 0
    orphans_pruned: int = 0
    chunks_embedded_pass1: int = 0
    chunks_reused_dedup: int = 0
    chunks_fts_only: int = 0
    chunks_backfilled_pass2: int = 0
    dirs_embedded: int = 0
    files_quarantined: int = 0
    # Files set aside in this slice because they couldn't be read (first _MAX_LISTED_SKIPS).
    quarantined_files: list[str] = field(default_factory=list)
    # Audio and video files whose sound waits for ffmpeg (and ffprobe) to be installed. They're
    # left unfinished, not set aside, so the next run after installing picks them up.
    audio_waiting_files: int = 0
    missing_audio_tools: list[str] = field(default_factory=list)
    ffmpeg_install_hint: str = ""
    held: bool = False
    hold_reason: Optional[str] = None
    # Someone pressed Stop; what was indexed is saved and the next run carries on.
    stopped: bool = False
    timed_out_slice: bool = False
    yields_to_interactive: int = 0
    micro_sleeps: int = 0
    mlx_caps_applied: list[tuple[str, int, int]] = field(default_factory=list)
    cpu_wait_seconds: float = 0.0
    cpu_wait_timed_out: bool = False
    cpu_busy_fraction: Optional[float] = None  # Last valid sample excluding this process.
    priority: str = ""  # How this run was scheduled by the OS (WatchConfig.priority).
    roots_complete: int = 0
    roots_partial: int = 0
    roots_skipped: int = 0
    discovery_queue_depth: int = 0
    discovery_skips: dict[str, int] = field(default_factory=dict)
    discovery_seconds: float = 0.0
    allow_notes: list[tuple[str, str]] = field(default_factory=list)  # (--allow entry, floor reason)


_MAX_LISTED_SKIPS = 50


def _classify_watch_kind(path: Path) -> Optional[str]:
    ext = path.suffix.lower()
    if ext in _TS_EXTENSIONS:
        return "ts"  # Delay magic bytes until the approved file is dequeued.
    if ext in IMAGE_EXTENSIONS:
        return "image"
    if ext in AUDIO_EXTENSIONS:
        return "audio"
    if ext in VIDEO_EXTENSIONS:
        return "video"
    if ext == ".pdf":
        return "pdf"
    if ext in _HTML_EXTENSIONS:
        return "html"
    if (ext in TEXT_EXTENSIONS or ext in _OFFICE_EPUB_EXTENSIONS or ext in _iwork.EXTENSIONS
            or ext in _CAPTION_EXTENSIONS or path.name.casefold() == "readme"):
        return "doc"
    if ext in CODE_EXTENSIONS or ext in _JSON_EXTENSIONS:
        return "code"
    return None


def _dir_rel_label(store: StoreV2, root: Path, dir_path: Path) -> str:
    rel = "." if dir_path == root else dir_path.relative_to(root).as_posix()
    base = root.name if rel == "." else f"{root.name}/{rel}"
    contexts = store.get_contexts_for_path(dir_path)
    if contexts:
        notes = " | ".join(desc for _, desc in contexts)
        return f"{base} — {notes}"
    return base


def _hash_key(prefix: str, model_id: str, dim: int, payload: str) -> str:
    raw = f"{prefix}|{model_id}|d{dim}|{payload}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:32]


def _uses_bounded_record_chunks(path: Path, kind: str) -> bool:
    return kind == "pdf" or path.suffix.lower() in {".json", ".jsonl", ".ndjson"}


def _discovered_file(
    store: StoreV2,
    policy: fs_guards.WatchEligibility,
    job: QueuedFile,
    quarantined: Callable[[Path], bool],
    helper_available: bool,
    *,
    move: bool = True,
) -> tuple[DiscoveredFile | None, int]:
    path = Path(job.path)
    probe_iwork = path.suffix.lower() in _iwork.EXTENSIONS
    if probe_iwork and quarantined(path):
        return None, 0
    reason, st = policy.check(path, probe_iwork=probe_iwork)
    if reason is not None or st is None or not stat.S_ISREG(st.st_mode) or (not probe_iwork and quarantined(path)):
        return None, 0
    directory = path.parent
    try:
        if _watch_reconcile.directory_stamp(_fsio.lstat(directory)) != job.payload["dir_stamp"]:
            return None, 0  # A newer traversal must vet this directory again.
    except OSError:
        return None, 0
    existing = store.get_file(path)
    if (existing is not None and existing.scope != policy.scope) or store._conn.execute(
        "SELECT 1 FROM files WHERE dev=? AND ino=? AND scope<>? LIMIT 1",
            (sqlite_int(st.st_dev), sqlite_int(st.st_ino), policy.scope),
    ).fetchone():
        return None, 0  # An overlapping default scope must not publish code-only rows.
    kind = job.payload["kind"]
    if kind == "ts":
        try:
            fd = _fsio.open_dir(directory)
            try:
                current = _fsio.fstat_dir(fd)
                if (_watch_reconcile.directory_stamp(current) != job.payload["dir_stamp"]
                        or fs_guards._stat_is_dataless(current)):
                    return None, 0
                kind = "video" if fs_guards.is_mpeg_ts_at(fd, path.name, st) else "code"
            finally:
                _fsio.close_dir(fd)
        except OSError:
            return None, 0
    if kind == "image" and media_v2.is_screenshot(path):
        kind = "screenshot"
    rel_path = path.relative_to(policy.root).as_posix()
    label = _dir_rel_label(store, policy.root, directory)
    row = store._conn.execute(
        "SELECT chunk_key, rel_label FROM directories WHERE path=?", (str(directory),),
    ).fetchone()
    if row and row[0] and row[1] != label:
        store._conn.execute("INSERT OR IGNORE INTO watch_orphans(key) VALUES (?)", (row[0],))
    dir_id = store.upsert_directory(
        directory, label, scope=policy.scope, chunk_key=row[0] if row and row[1] == label else None,
    )
    moved = 0
    if existing is None and move:
        moved_id = _watch_reconcile.move_file(store, path, st, dir_id, policy.scope, rel_path)
        if moved_id is not None:
            existing = store.get_file(moved_id)
            moved = 1

    if (kind == "video" and existing is not None and existing.kind == "audio"
            and (existing.mtime, existing.size) == (st.st_mtime, st.st_size)):
        kind = "audio"  # Sound alone in a video container, found when it was indexed; a change re-checks it.
    sidecars: list[Path] = []
    stamps: list[list[Any]] = []
    if kind == "video":
        seen = set()
        for ext in sorted(_SUBTITLE_EXTENSIONS):
            # An exact same-stem lookup avoids a full directory scan for each video.
            for chars in product(*(tuple(dict.fromkeys((ch, ch.upper()))) for ch in ext)):
                sidecar = directory / (path.stem + "".join(chars))
                skip, info = policy.check(sidecar)
                if info is None or not stat.S_ISREG(info.st_mode):
                    continue
                identity = (info.st_dev, info.st_ino)
                if identity in seen:
                    continue
                seen.add(identity)  # A denied inode stays denied under alternate case spellings.
                if skip or quarantined(sidecar):
                    continue
                sidecars.append(sidecar)
                stamps.append([sidecar.name, *identity, info.st_mtime_ns, info.st_size])
    needs_embed = (
        existing is None
        or (existing.mtime, existing.size, existing.dev, existing.ino, existing.kind)
        != (st.st_mtime, st.st_size, sqlite_int(st.st_dev), sqlite_int(st.st_ino), kind)
        or existing.info.get("watch_subtitles", []) != stamps
        or (helper_available and kind in {"html", "screenshot"} and not existing.info.get("watch_helper"))
    )
    if (existing is not None and not needs_embed and _uses_bounded_record_chunks(path, kind)
            and (kind != "pdf" or helper_available)
            and existing.info.get("watch_text_chunk_cap") != chunking_v2.MAX_CHARS):
        # Legacy PDF text counted pages; an already skipped layout page can now
        # have text continuations, even if no oversized chunk was saved yet.
        old_pdf_cursor = kind == "pdf" and not existing.backfill_complete and bool(
            existing.info.get("watch_cursor", {}).get("text", 0)
        )
        needs_embed = old_pdf_cursor or store._conn.execute(
            "SELECT 1 FROM chunks c WHERE c.file_id=? AND EXISTS ("
            "SELECT 1 FROM fts WHERE rowid=c.id AND length(body)>?) LIMIT 1",
            (existing.id, chunking_v2.MAX_CHARS),
        ).fetchone() is not None
        if not needs_embed and existing.backfill_complete:
            with store._conn:
                store._conn.execute(
                    "UPDATE files SET info_json=json_set(info_json, '$.watch_text_chunk_cap', ?) WHERE id=?",
                    (chunking_v2.MAX_CHARS, existing.id),
                )
    return DiscoveredFile(
        path, rel_path, dir_id, directory, kind, st.st_dev, st.st_ino, st.st_mtime, st.st_size,
        needs_embed, not needs_embed and existing.backfill_complete == 0,
        tuple(sidecars), stamps, policy=policy, directory_stamp=job.payload["dir_stamp"],
    ), moved


def _nested_roots(root: str, roots: Iterable[str]) -> list[str]:
    """Other configured roots inside ``root``; their own rules decide what is excluded there."""
    return [other for other in roots if other != root and Path(other).is_relative_to(root)]


def _review_root(
    store: StoreV2, state: WatchState, scan: RootScan,
    *, stale_gist: Callable[[int, Path, int], bool] | None = None,
    policy: fs_guards.WatchEligibility | None = None, nested: Sequence[str] = (),
) -> tuple[int, int]:
    with state.review_transaction(scan):
        cursor, deleted, pruned, done = _watch_reconcile.review_files(
            store, Path(scan.root), scan.scope, state.review_after(scan) or "",
            lambda p: state.coverage(scan, str(p)), stale_gist=stale_gist, policy=policy, nested=nested,
        )
        state.set_review_after(scan, cursor)
        if done:
            state.mark_reviewed(scan)
    return deleted, pruned


def _migrate_gist_identities(store: StoreV2) -> None:
    with store._conn:
        store._conn.execute(
            "UPDATE files SET dev = ?, ino = -dir_id WHERE kind = 'folder' AND dev = 0 AND ino = 0",
            (_GIST_DEV,),
        )


def scan_and_reconcile(
    store: StoreV2,
    roots: Sequence[Path | str],
    *,
    scope: str = "personal",
    quarantine: Optional[fs_guards.ExtractionQuarantine] = None,
    helper_available: bool = False,
    include_system: bool = False,
) -> ScanSummary:
    """Synchronous compatibility adapter. Timed Watch does not materialize this list."""
    _migrate_gist_identities(store)
    journal_dir = quarantine._state_dir if quarantine is not None else Path("/dev/null")
    policies = _watch_discovery.configured_policies(
        roots, scope, store.db_path, journal_dir, include_system=include_system,
    )
    quarantine_check = quarantine.is_quarantined if quarantine is not None else lambda _: False
    items = []
    moves = deletes = pruned = 0
    skips: Counter[str] = Counter()
    with TemporaryDirectory(prefix="evsearch-discovery-") as scratch, StoreV2(Path(scratch) / "frontier.db") as frontier:
        state = WatchState(frontier)
        scans = [state.begin(root, scope) for root in policies]
        for scan in scans:
            policy = policies[scan.root]
            while not state.is_exhausted(scan):
                batch = _watch_discovery.advance(
                    state, scan, policy, _classify_watch_kind, expired=lambda: False,
                    quarantined=quarantine_check, uncapped=True,
                )
                skips.update(batch.skips)
                for job in state.files(scan, 32):
                    item, moved = _discovered_file(store, policy, job, quarantine_check, helper_available)
                    moves += moved
                    if item is not None:
                        items.append(item)
                    state.finish(scan, job.sequence)
        for scan in scans:
            cursor: str = ""
            while True:
                cursor, n, g, done = _watch_reconcile.review_files(
                    store, Path(scan.root), scope, cursor, lambda p: state.coverage(scan, str(p)),
                    policy=policies[scan.root], nested=_nested_roots(scan.root, policies),
                )
                deletes += n
                pruned += g
                if done:
                    break
    return ScanSummary(items, len(items), moves, deletes, pruned, skips["dataless"], skips["dataset"])


def _finish_discovery_stats(
    stats: WatchStats, state: WatchState, scans: Sequence[RootScan], skips: Counter[str],
) -> None:
    for scan in scans:
        root_evidence = state.coverage(scan, scan.root)
        if root_evidence and root_evidence[0] == "excluded":
            stats.roots_skipped += 1
        elif state.is_exhausted(scan) and not state.has_unavailable(scan):
            stats.roots_complete += 1
    stats.roots_partial = len(scans) - stats.roots_complete - stats.roots_skipped
    stats.discovery_queue_depth = sum(state.file_count(scan) for scan in scans)
    stats.discovery_skips = dict(skips)


def _slice_budget(config: WatchConfig) -> float:
    seconds = float(config.max_minutes) * 60.0
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("max_minutes must be finite and non-negative")
    return seconds


def preview_watch(config: WatchConfig, *, clock_fn: Callable[[], float] = time.monotonic) -> WatchStats:
    """Run only static discovery; no helper, model, or configured DB/journal access."""
    budget = _slice_budget(config)
    started = clock_fn()
    deadline = started + budget if budget else None
    policies = _watch_discovery.configured_policies(
        config.roots, config.scope, config.db_path, config.state_dir, include_system=config.include_system,
        include=config.include, allow=config.allow, deny=config.deny,
    )
    stats = WatchStats(roots_partial=len(policies))
    stats.allow_notes = [note for policy in policies.values() for note in policy.allow_notes]
    skips: Counter[str] = Counter()

    def expired() -> bool:
        stats.timed_out_slice = deadline is not None and clock_fn() >= deadline
        return stats.timed_out_slice

    with TemporaryDirectory(prefix="evsearch-watch-preview-") as tmp, StoreV2(Path(tmp) / "preview.db") as store:
        state = WatchState(store)
        scans = [state.begin(root, config.scope) for root in policies]
        while not expired():
            active = [scan for scan in scans if not state.is_exhausted(scan)]
            if not active:
                break
            for scan in active:
                if expired():
                    break
                batch = _watch_discovery.advance(
                    state, scan, policies[scan.root], _classify_watch_kind,
                    expired=expired, quarantined=lambda _: False, uncapped=deadline is None,
                )
                stats.files_scanned += batch.files
                skips.update(batch.skips)
        _finish_discovery_stats(stats, state, scans, skips)
    stats.discovery_seconds = clock_fn() - started
    return stats


def _default_telemetry() -> dict[str, Any]:
    if sys.platform == "win32":
        from .windows_platform import telemetry_dict

        return telemetry_dict()
    if sys.platform.startswith("linux"):
        from .linux_platform import telemetry_dict as linux_telemetry

        return linux_telemetry()
    return {
        "low_power": False,
        "thermal_state": "nominal",
        "on_battery": False,
        "num_cores": os.cpu_count() or 8,
        "hid_idle_seconds": None,
    }


def _extract_file_text(path: Path, *, iwork_timeout: float = 10.0) -> str:
    ext = path.suffix.lower()
    if ext in _iwork.EXTENSIONS:
        return _iwork.extract_text(path, timeout=iwork_timeout)
    if ext == ".docx":
        return media_v2.extract_docx_text(path)
    if ext == ".pptx":
        return "\n\n".join(media_v2.extract_pptx_slides(path))
    if ext == ".xlsx":
        return "\n\n".join(
            f"# {name}\n{body}" for name, body in media_v2.extract_xlsx_sheets(path) if body
        )
    if ext == ".epub":
        return "\n\n".join(
            f"# {title}\n{body}" for title, body in media_v2.extract_epub_chapters(path) if body
        )
    return read_text_file(path)


_FileStamp = tuple[str, int, int, int, int]


def _file_stamp(path: Path, st: os.stat_result) -> _FileStamp:
    return str(path), st.st_mtime_ns, st.st_size, st.st_dev, st.st_ino


@contextmanager
def _summary_directory(path: Path, stamp: list[int]) -> Iterator[_fsio.DirRef]:
    fd = _fsio.open_dir(path)
    try:
        opened = _fsio.fstat_dir(fd)
        if (_watch_reconcile.directory_stamp(opened) != stamp
                or fs_guards._stat_is_dataless(opened)):
            raise OSError(f"Not the approved local directory: {path}")
        yield fd
    finally:
        _fsio.close_dir(fd)


def _read_summary(
    path: Path, stamp: _FileStamp, directory_stamp: list[int], limit: int,
) -> str | None:
    """Read a bounded UTF-8 summary from a previously approved local file."""
    try:
        with _summary_directory(path.parent, directory_stamp) as parent, open(
            path, "rb", buffering=0,
            opener=lambda _, flags: _fsio.open_at(parent, path.name, flags),
        ) as file:
            opened = os.fstat(file.fileno())
            if (not stat.S_ISREG(opened.st_mode) or _file_stamp(path, opened) != stamp
                    or fs_guards._stat_is_dataless(opened)):
                return None
            data = file.read(limit + 1)
            return " ".join(decode_text_bytes(data[:limit], complete=len(data) <= limit).split())
    except OSError:
        return None  # A disappearing/unreadable optional source does not block the primary.


def _file_sha256_local(path: Path) -> str:
    if fs_guards.is_dataless(path):
        raise OSError(f"Refusing to hash dataless file: {path}")
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


_VISUAL_HTML = re.compile(r"<(?:img|picture|svg|canvas|video|object|table)\b", re.IGNORECASE)
_HTML_NONCONTENT = re.compile(r"<!--.*?-->|<(script|style)\b[^>]*>.*?</\1\s*>", re.IGNORECASE | re.DOTALL)


def _rendered_image(path: Path, scratch: Path) -> tuple[Path, str]:
    image = path.resolve(strict=True)
    if not image.is_relative_to(scratch.resolve()):
        raise ValueError(f"Helper rendered outside its temporary directory: {path}")
    return image, _file_sha256_local(image)


_AUDIO_RATE = 16000
_AUDIO_HOP = 25 * _AUDIO_RATE


def _iter_audio_windows(
    blocks: Iterator[np.ndarray], *, start_sample: int = 0,
) -> Iterator[tuple[int, Optional[media_v2.AudioWindow]]]:
    """Yield (next sample or -1 at EOF, window or None for silence), with one lookahead block."""
    sr = _AUDIO_RATE
    window = 30 * sr
    offset = start_sample
    carry = np.empty(0, dtype=np.float32)
    while True:
        parts = [carry]
        length = len(carry)
        # Look past an exact window boundary to distinguish EOF from a full hop.
        while length <= window:
            block = next(blocks, None)
            if block is None:
                break
            parts.append(block)
            length += len(block)
        if length == 0 or (offset and length < 2 * sr):
            return
        samples = np.concatenate(parts)
        active = media_v2.slice_audio_windows(samples[:window])
        next_sample = offset + _AUDIO_HOP if length > window else -1
        start = offset / sr
        audio = replace(active[0], loc_start=start, loc_end=start + active[0].loc_end) if active else None
        yield next_sample, audio
        if next_sample == -1:
            return
        carry = samples[_AUDIO_HOP:].copy()
        offset = next_sample


@dataclass
class _FileProgress:
    item: DiscoveredFile
    phases: tuple[str, ...]
    # Next logical slot per phase (-1 when complete). Streaming audio and PDF
    # text track the source position separately from the first-share slot count.
    cursor: dict[str, int]
    reset: bool
    caption_stamp: _FileStamp | None = None
    replace_caption: bool = False


class _ExtractionFailed(Exception):
    pass


class _SlicePaused(Exception):
    pass


class _OwnModelEmbedder:
    """Text embedding through your own model's server. It holds no weights here."""

    def __init__(self, model_id: str) -> None:
        self._engine = engine_for(model_id)

    def embed_texts(self, texts: Sequence[str], *, dim: int, task: str = "Document") -> np.ndarray:
        return self._engine.embed_texts(list(texts), task=task, dim=dim)

    def unload(self) -> None:
        pass

    def resident_weights_bytes(self, phase: str) -> int:
        return 0

    def parity_versions(self) -> tuple[str, dict[str, str]]:
        return "own", {}


def run_watch_slice(
    config: WatchConfig,
    *,
    embedder: Optional[PhaseEmbedder] = None,
    gpu_gate: Optional[InteractiveGPUGate] = None,
    helper_client: Optional[HelperClient] = None,
    telemetry_fn: Optional[Callable[[], dict[str, Any]]] = None,
    apply_mlx_caps_fn: Optional[Callable[[int, int], None]] = None,
    text_extractor: Optional[Callable[[Path], str]] = None,
    audio_decoder: Optional[Callable[[Path], np.ndarray]] = None,
    clock_fn: Optional[Callable[[], float]] = None,
    sleep_fn: Optional[Callable[[float], None]] = None,
    on_cpu_wait: Optional[Callable[[], None]] = None,
    should_stop: Optional[Callable[[], bool]] = None,
) -> WatchStats:
    """Run a resumable watch slice, notifying once per CPU wait via `on_cpu_wait`.

    A supplied `telemetry_fn` replaces native measurements; its optional
    `non_self_cpu_load` is a CPU utilization fraction, not a load average.
    """
    clock = clock_fn or time.monotonic
    sleeper = sleep_fn or time.sleep
    caps_applier = apply_mlx_caps_fn or _default_apply_mlx_caps
    extract_text = text_extractor or partial(
        _extract_file_text, iwork_timeout=min(10.0, config.extraction_timeout_seconds),
    )
    gate = gpu_gate if gpu_gate is not None else InteractiveGPUGate(default_interactive_lock_path())
    # Your own model reads text only: pictures and sound are left out of its index.
    text_only = is_own(config.model_id)
    active_embedder = embedder or (
        _OwnModelEmbedder(config.model_id) if text_only else _MLXPhaseEmbedder(config.model_id)
    )

    budget_sec = _slice_budget(config)
    deadline = clock() + budget_sec if budget_sec else None
    phase_deadline: float | None = None
    cpu_sampler = _watch_cpu.CpuBusySampler(clock=clock, sleep=sleeper) if telemetry_fn is None else None
    head_limit = max(1, config.first_share_chunks)
    policies = _watch_discovery.configured_policies(
        config.roots, config.scope, config.db_path, config.state_dir, include_system=config.include_system,
        include=config.include, allow=config.allow, deny=config.deny,
    )
    stats = WatchStats(roots_partial=len(policies), priority=config.priority)
    stats.allow_notes = [note for policy in policies.values() for note in policy.allow_notes]
    failed: set[Path] = set()
    approved: dict[Path, DiscoveredFile] = {}
    hashes: dict[Path, str] = {}
    # Sound needs the ffmpeg programs (an injected decoder, as in tests, doesn't). Without them,
    # audio waits: it is neither set aside nor marked done.
    audio_missing = [] if audio_decoder is not None or text_only else missing_audio_tools()
    audio_waiting: set[Path] = set()
    if audio_missing:
        stats.missing_audio_tools = audio_missing
        stats.ffmpeg_install_hint = ffmpeg_install_hint()

    def _poll_throttle() -> tuple[dict[str, Any], fs_guards.ThrottleDecision]:
        reading = dict(get_telemetry())
        cores = int(reading.get("num_cores") or os.cpu_count() or 8)
        inputs: dict[str, Any] = dict(
            low_power=bool(reading.get("low_power", False)),
            thermal_state=reading.get("thermal_state", "nominal"),
            on_battery=bool(reading.get("on_battery", False)),
            allow_on_battery=config.allow_on_battery,
            num_cores=cores,
            hid_idle_seconds=reading.get("hid_idle_seconds"),
        )
        if not config.pause_when_busy:
            # Low priority (or an overnight catch-up): the OS gives other programs the CPU first, so
            # busy CPU alone doesn't pause Watch. Skip sampling; the safety holds still apply.
            reading["non_self_cpu_load"] = None
            return reading, fs_guards.evaluate_throttle(**inputs)
        if cpu_sampler is not None:
            # Ignore the installed helper's legacy getloadavg value, even when it is below 1.
            reading["non_self_cpu_load"] = None
            safety = fs_guards.evaluate_throttle(**inputs)
            if safety.hold:
                return reading, safety  # Do not wait to prime a CPU sample on a hard stop.
            reading["non_self_cpu_load"] = cpu_sampler.sample(cores, deadline=deadline)
        fraction = reading.get("non_self_cpu_load")
        if fraction is not None and 0.0 <= fraction <= 1.0:
            stats.cpu_busy_fraction = float(fraction)
        return reading, fs_guards.evaluate_throttle(**inputs, non_self_cpu_load=fraction)

    def _deadline_reached(*, waiting_for_cpu: bool = False) -> bool:
        if deadline is None or clock() < deadline:
            return False
        stats.timed_out_slice = True
        stats.cpu_wait_timed_out = waiting_for_cpu
        return True

    def _ready(*, wait_for_cpu: bool = True) -> bool:
        """Check readiness, optionally waiting when all in-flight work has been saved."""
        nonlocal active_phase
        if should_stop is not None and not stats.stopped and should_stop():
            stats.stopped = True
        if stats.held or stats.stopped or stats.timed_out_slice or _deadline_reached():
            return False
        reading, decision = _poll_throttle()
        if decision.cpu_only_hold:
            # A capped run waits inside its budget; an uncapped one (max_minutes 0) waits until the
            # CPU is quiet again. Safety holds below still end either at once.
            if not wait_for_cpu:
                return False  # Close extraction and save the cursor before polling again.
            wait_started = clock()
            active_embedder.unload()
            active_phase = None
            try:
                if on_cpu_wait is not None:
                    on_cpu_wait()
                while decision.cpu_only_hold:
                    remaining = deadline - clock() if deadline is not None else _CPU_RECHECK_SECONDS
                    if remaining > 0:
                        sleeper(min(_CPU_RECHECK_SECONDS, remaining))
                    if _deadline_reached(waiting_for_cpu=True):
                        return False
                    reading, decision = _poll_throttle()
            finally:
                stats.cpu_wait_seconds += clock() - wait_started
        if decision.hold:
            stats.held = True
            stats.hold_reason = (
                f"thermal={reading.get('thermal_state')},low_power={reading.get('low_power')},"
                f"on_battery={reading.get('on_battery')},cpu_busy_fraction={reading.get('non_self_cpu_load')}"
            )
            return False
        if decision.micro_sleep and config.hid_micro_sleep_seconds > 0.0:
            if _deadline_reached():
                return False
            stats.micro_sleeps += 1
            sleeper(config.hid_micro_sleep_seconds)
        return not _deadline_reached()

    def _phase_expired() -> bool:
        return phase_deadline is not None and clock() >= phase_deadline

    def _yield_gpu() -> None:
        if gate.yield_if_busy(config.gpu_yield_timeout, linger=config.interactive_linger):
            stats.yields_to_interactive += 1

    def _apply_caps(phase: str) -> None:
        resident = active_embedder.resident_weights_bytes(phase)
        mem_lim, cache_lim = fs_guards.compute_mlx_memory_caps(
            resident, config.working_floor_bytes, config.headroom_bytes,
        )
        caps_applier(mem_lim, cache_lim)
        stats.mlx_caps_applied.append((phase, mem_lim, cache_lim))

    def _set_aside(path: Path) -> None:
        """Quarantine this version of a file that can't be read, so the run goes on without it."""
        quarantine.quarantine_file(path)
        stats.files_quarantined += 1
        if len(stats.quarantined_files) < _MAX_LISTED_SKIPS:
            stats.quarantined_files.append(str(path))

    def _extract(path: Path, fn: Callable[..., Any], *args: Any) -> Any:
        """Journal native or decoder work; don't quarantine model or store failures."""
        started = False
        try:
            item = approved.get(path)
            if item is None or not _eligible_now(item, path):
                raise OSError(f"Not an eligible local regular file: {path}")
            quarantine.mark_started(path)
            started = True
            start = clock()
            value = fn(path, *args)
            if clock() - start > config.extraction_timeout_seconds:
                raise TimeoutError(f"Extraction exceeded {config.extraction_timeout_seconds}s")
            return value
        except StopIteration:
            raise
        except Exception as exc:
            if started:
                _set_aside(path)
            raise _ExtractionFailed from exc
        finally:
            if started:
                quarantine.mark_finished(path)

    def _eligible_stat(
        item: DiscoveredFile, path: Path, *, synthesized_name: bool = False,
    ) -> os.stat_result | None:
        if item.policy is None or path.parent != item.dir_path:
            return None
        reason, st = item.policy.check(path, probe_iwork=path == item.path)
        if reason or st is None or not stat.S_ISREG(st.st_mode):
            return None
        if quarantine.is_quarantined(path, case_alias=st if synthesized_name else None):
            return None
        try:
            if _watch_reconcile.directory_stamp(_fsio.lstat(item.dir_path)) != item.directory_stamp:
                return None
        except OSError:
            return None
        if path == item.path and (st.st_dev, st.st_ino, st.st_mtime, st.st_size) != (
            item.dev, item.ino, item.mtime, item.size,
        ):
            return None
        return st

    def _eligible_now(item: DiscoveredFile, path: Path) -> bool:
        return _eligible_stat(item, path) is not None

    def _caption_source(item: DiscoveredFile) -> _FileStamp | None:
        try:
            with _summary_directory(item.dir_path, item.directory_stamp) as fd:
                for base in (item.path.stem, item.path.name):
                    for ext in _CAPTION_EXTENSIONS:
                        name = base + ext
                        # Cheap metadata-only lookup for the common case (no sidecar).
                        try:
                            _fsio.stat_at(fd, name)
                        except OSError:
                            continue
                        path = item.dir_path / name
                        st = _eligible_stat(item, path, synthesized_name=True)
                        if st is not None and st.st_size <= _MAX_CAPTION_BYTES:
                            return _file_stamp(path, st)
        except OSError:
            pass
        return None

    def _markdown_units(item: DiscoveredFile, text: str) -> list[media_v2.CompositeUnit]:
        return media_v2.extract_markdown_composites(
            text, item.path, root_dir=item.dir_path, image_eligible=lambda path: _eligible_now(item, path),
        )

    def _sha(path: Path) -> str:
        if path not in hashes:
            hashes[path] = _extract(path, _file_sha256_local)
        return hashes[path]

    # A cache only for this file/phase (in-flight chunks aren't yet in SQLite).
    probe_cache: dict[tuple[str, str], dict[str, Any]] = {}

    def _embed(
        chunk: ChunkInput, forward: Callable[[], np.ndarray], *, probe: Optional[str] = None,
        path: Optional[Path] = None,
    ) -> ChunkInput:
        key = chunk.chunk_key
        if key is None:
            stats.chunks_fts_only += 1
            return chunk
        metadata = chunk.metadata
        if store.has_vector(key):
            stats.chunks_reused_dedup += 1
            if probe:
                cached = probe_cache.get((key, probe))
                if cached is None and path is not None:
                    row = store._conn.execute(
                        """SELECT json_extract(metadata_json, ?) FROM watch_replaced_probes
                           WHERE file_id = (SELECT id FROM files WHERE path = ?) AND chunk_key = ?
                           AND json_type(metadata_json, ?) = 'object'""",
                        (f"$.{probe}", str(path), key, f"$.{probe}"),
                    ).fetchone()
                    cached = json.loads(row[0]) if row else None
                if cached is None:
                    row = store._conn.execute(
                        """SELECT json_extract(metadata_json, ?) FROM chunks
                           WHERE chunk_key = ? AND json_type(metadata_json, ?) = 'object' LIMIT 1""",
                        (f"$.{probe}", key, f"$.{probe}"),
                    ).fetchone()
                    cached = json.loads(row[0]) if row else None
                if cached is not None:
                    metadata = {**metadata, probe: cached}
        else:
            _yield_gpu()
            vec = forward()
            if probe and (results := getattr(active_embedder, f"last_{probe}s", ())):
                if results[0] is not None:
                    value = results[0].to_dict()
                    metadata = {**metadata, probe: value}
                    probe_cache[key, probe] = value
            store.upsert_vector(key, np.asarray(vec, dtype=np.float32).reshape(config.dim), dtype="float16")
            if chunk.sets_scale:
                stats.chunks_embedded_pass1 += 1
            else:
                stats.chunks_backfilled_pass2 += 1
        return replace(chunk, metadata=metadata)

    def _text_input(
        item: DiscoveredFile, chunk: chunking_v2.TextChunk, sets_scale: int,
        *, start: Optional[float] = None, end: Optional[float] = None,
    ) -> ChunkInput:
        return _embed(
            ChunkInput(
                0, chunk.chunk_key if ranking_v2.has_prose(chunk.body) else None, "text",
                loc_start=float(chunk.loc_start) if start is None else start,
                loc_end=float(chunk.loc_end) if end is None else end,
                sets_scale=sets_scale, preview=chunk.body[:200], title=item.path.name,
                rel_path=item.rel_path, body=chunk.body,
            ),
            lambda: active_embedder.embed_texts([chunk.formatted_text], dim=config.dim, task="Document"),
            probe="text_probe", path=item.path,
        )

    def _text_chunks(
        item: DiscoveredFile, text: str, *, label: Optional[str] = None,
    ) -> list[chunking_v2.TextChunk]:
        return chunking_v2.chunk_text(
            text, label or item.rel_path, model_id=config.model_id, dim=config.dim,
            scope=config.scope, size_bytes=item.size, verified_iwork=item.path.suffix.lower() in _iwork.EXTENSIONS,
        )

    def _vision_input(
        item: DiscoveredFile, bucket: str, images: Sequence[Any], digest: str, sets_scale: int,
        *, prompt: str = "", body: str = "", ocr: str = "", title: Optional[str] = None,
        start: Optional[float] = None, end: Optional[float] = None,
    ) -> ChunkInput:
        key = _hash_key(f"v2|{bucket}", config.model_id, config.dim, f"{digest}|{prompt}")

        def forward() -> np.ndarray:
            try:
                return active_embedder.embed_images(
                    [tuple(images)] if prompt else images, texts=[prompt] if prompt else None, dim=config.dim,
                )
            except ImageDecodeError as exc:
                # A photo the decoder can't read (corrupt, or a format with no decoder) must not stop
                # the run: set this version aside like a failed extraction and go on.
                _set_aside(item.path)
                raise _ExtractionFailed from exc

        return _embed(
            ChunkInput(
                0, key, bucket, loc_start=start, loc_end=end, sets_scale=sets_scale,
                preview=(body or ocr or item.path.name)[:200], title=title or item.path.stem,
                rel_path=item.rel_path, body=body, ocr_text=ocr,
            ),
            forward,
            probe="text_probe" if prompt.removesuffix("<|image|>").strip() else None,
            path=item.path,
        )

    def _standalone_image(item: DiscoveredFile, sets_scale: int) -> ChunkInput:
        ocr = _extract(item.path, helper.ocr_image) if helper is not None and item.kind == "screenshot" else ""
        return _vision_input(item, "image", (item.path,), _sha(item.path), sets_scale, ocr=ocr)

    def _caption_image(item: DiscoveredFile, stamp: _FileStamp, sets_scale: int) -> ChunkInput | None:
        path = Path(stamp[0])
        st = _eligible_stat(item, path, synthesized_name=True)
        if st is None or _file_stamp(path, st) != stamp or not _eligible_now(item, item.path):
            return None
        caption = _read_summary(path, stamp, item.directory_stamp, _MAX_CAPTION_BYTES)
        if caption is None or not ranking_v2.has_words(caption := caption[:1000]):
            return None
        unit = media_v2.build_caption_composite(caption, item.path)
        return _vision_input(
            item, unit.centering_bucket, unit.image_paths, json.dumps([_sha(item.path), stamp]), sets_scale,
            prompt=unit.prompt_text, body=unit.prompt_text.removesuffix(" <|image|>"),
        )

    def _pdf_vision(item: DiscoveredFile, page: media_v2.PdfPageRoute, sets_scale: int) -> ChunkInput:
        assert helper is not None
        with TemporaryDirectory(prefix="evsearch-pdf-") as scratch:
            out_dir = Path(scratch)

            def render(path: Path) -> tuple[Path, str, str]:
                png, digest = _rendered_image(helper.render_pdf_page(path, page.page_number, out_dir), out_dir)
                return png, digest, helper.ocr_image(png) if page.needs_ocr else ""

            png, digest, ocr = _extract(item.path, render)
            prompt = page.prompt_text if page.run_text_probe else ""
            return _vision_input(
                item, page.route, (png,), digest, sets_scale, prompt=prompt,
                body=prompt.removesuffix(" <|image|>"), ocr=ocr,
                start=page.page_number, end=page.page_number,
            )

    def _audio_input(item: DiscoveredFile, win: media_v2.AudioWindow, sets_scale: int) -> ChunkInput:
        key = _hash_key("v2|aud", config.model_id, config.dim, f"{_sha(item.path)}:{win.loc_start}:{win.loc_end}")
        return _embed(
            ChunkInput(
                0, key, "audio", loc_start=win.loc_start, loc_end=win.loc_end, sets_scale=sets_scale,
                preview=f"{item.path.name} [{win.loc_start:.1f}s-{win.loc_end:.1f}s]",
                title=item.path.stem, rel_path=item.rel_path,
            ),
            lambda: active_embedder.embed_audio([win.waveform], dim=config.dim),
            probe="audio_probe", path=item.path,
        )

    def _stream_audio_input(
        work: _FileProgress, win: media_v2.AudioWindow, next_sample: int, sets_scale: int,
    ) -> ChunkInput:
        chunk = _audio_input(work.item, win, sets_scale)
        work.cursor["audio_sample"] = next_sample  # Advance audible windows only after indexing.
        return chunk

    def _pdf_text_step(
        work: _FileProgress, chunk: chunking_v2.TextChunk | None,
        next_page: int, next_part: int, sets_scale: int,
    ) -> ChunkInput | None:
        result = _text_input(work.item, chunk, sets_scale) if chunk is not None else None
        # Save the subpage position only when the corresponding work succeeded.
        work.cursor.update(pdf_text_page=next_page, pdf_text_part=next_part)
        return result

    def _work(
        work: _FileProgress, phase: str, cursor: int,
    ) -> Iterator[tuple[int, Callable[[int], ChunkInput | None] | None]]:
        """Yield ordered work; defer page rendering and embeddings until selected for this pass."""
        item = work.item
        if item.kind == "pdf":
            assert helper is not None
            count = _extract(item.path, helper.pdf_page_count)
            start_page = work.cursor.get("pdf_text_page", cursor) if phase == "text" else cursor
            start_part = work.cursor.get("pdf_text_part", 0) if phase == "text" else 0
            for page_idx in range(start_page, count):
                page = _extract(item.path, helper.extract_pdf_page, page_idx + 1)
                route = media_v2.route_pdf_page(
                    page.text, page_number=page.page_number,
                    has_visual_layout=page.has_visual_layout and not text_only,
                )
                if phase == "vision":
                    yield page_idx, partial(_pdf_vision, item, route) if route.route != "text" else None
                    continue

                bodies = route.text_continuation
                if route.route == "text":
                    bodies = (route.prompt_text, *bodies)
                if not bodies:
                    # Keep the skipped page's slot so small PDFs use the same
                    # opening-share assignments as before.
                    yield cursor, partial(_pdf_text_step, work, None, page_idx + 1, 0)
                    cursor += 1
                    continue
                label = f"{item.rel_path} > page {page.page_number}"
                for part in range(start_part if page_idx == start_page else 0, len(bodies)):
                    body = bodies[part]
                    key = _hash_key("v2|pdf-text", config.model_id, config.dim, f"{label}|{body}")
                    chunk = chunking_v2.TextChunk(
                        cursor, key, item.rel_path, None, body,
                        f"title: {label} | text: {body}", page.page_number, page.page_number,
                    )
                    next_page, next_part = ((page_idx, part + 1) if part + 1 < len(bodies)
                                            else (page_idx + 1, 0))
                    yield cursor, partial(_pdf_text_step, work, chunk, next_page, next_part)
                    cursor += 1
        elif phase == "text" and item.kind == "video":
            cues = []
            for path in item.sidecars:
                try:
                    cues.extend(media_v2.parse_subtitles(_extract(path, extract_text), fmt=path.suffix))
                except _ExtractionFailed:
                    continue  # An optional sidecar must not block the video and soundtrack.
            # Timestamp-aligned text rows remain independent of video/audio embeddings.
            cues.sort(key=lambda cue: (cue.loc_start, cue.loc_end))
            for idx, cue in enumerate(cues[cursor:], cursor):
                prompt = f"title: {item.rel_path} | text: {cue.text}"
                key = _hash_key("v2|subtitle", config.model_id, config.dim, prompt)
                chunk = chunking_v2.TextChunk(idx, key, item.rel_path, None, cue.text, prompt, 0, 0)
                yield idx, partial(_text_input, item, chunk, start=cue.loc_start, end=cue.loc_end)
        elif phase == "text":
            text = _extract(item.path, extract_text)
            if item.path.suffix.lower() in _MARKDOWN_EXTENSIONS and "vision" not in work.cursor:
                if not _markdown_units(item, text):
                    work.cursor["vision"] = -1
            chunks = _text_chunks(item, text)
            del text
            del chunks[:cursor]
            chunks.reverse()
            idx = cursor
            while chunks:
                chunk = chunks.pop()
                fn = partial(_text_input, item, chunk)
                del chunk
                yield idx, fn
                del fn
                idx += 1
        elif phase == "vision" and item.kind in {"image", "screenshot"}:
            if cursor == 0:
                yield 0, partial(_standalone_image, item)
            if cursor <= 1 and work.caption_stamp is not None:
                yield 1, partial(_caption_image, item, work.caption_stamp)
        elif phase == "vision" and item.kind == "video":
            shots = _extract(item.path, media_v2.sample_video_frames)
            del shots[:cursor]
            shots.reverse()
            idx = cursor
            while shots:
                shot = shots.pop()
                fn = partial(
                    _vision_input, item, "video", (shot.image,),
                    f"{_sha(item.path)}:{shot.loc_start}:{shot.ahash}",
                    start=shot.loc_start, end=shot.loc_end,
                )
                del shot
                yield idx, fn
                del fn
                idx += 1
        elif phase == "vision" and item.kind == "html":
            if (
                item.size > MAX_HTML_RENDER_BYTES
                or (config.scope == "code" and item.size < chunking_v2.HTML_RAW_LIMIT)
            ):
                return
            source = _extract(item.path, extract_text)
            if not _VISUAL_HTML.search(_HTML_NONCONTENT.sub("", source)):
                return
            body = "\n\n".join(ch.body for ch in _text_chunks(item, source))[:chunking_v2.MAX_CHARS]
            assert helper is not None
            with TemporaryDirectory(prefix="evsearch-html-") as scratch:
                out_dir = Path(scratch)

                def render(path: Path) -> list[tuple[Path, str]]:
                    # WebKit's allowed read directory must contain only the vetted page,
                    # never arbitrary siblings (secrets, cloud placeholders or caches).
                    isolated = out_dir / "source"
                    isolated.mkdir()
                    source_copy = isolated / path.name
                    source_copy.write_text(source, encoding="utf-8")
                    result = helper.render_html(source_copy, out_dir)
                    return [_rendered_image(Path(p), out_dir) for p in result["images"][:2]]

                viewports = _extract(item.path, render)
                for idx, (png, digest) in enumerate(viewports[cursor:], cursor):
                    yield idx, partial(
                        _vision_input, item, "composite_vision", (png,), digest,
                        prompt=f"{body} <|image|>".strip(), body=body,
                    )
                    png.unlink(missing_ok=True)
        elif phase == "vision":
            units = _markdown_units(item, _extract(item.path, extract_text))
            for idx, unit in enumerate(units[cursor:], cursor):
                for image_path in unit.image_paths:
                    approved[image_path] = item
                yield idx, partial(
                    _vision_input, item, "composite_vision", unit.image_paths,
                    _sha(unit.image_paths[0]), prompt=unit.prompt_text,
                    body=unit.prompt_text.removesuffix(" <|image|>"), title=unit.title,
                )
        elif phase == "audio":
            if item.kind == "video" and audio_decoder is None and not _extract(item.path, has_audio_stream):
                return
            if audio_decoder is not None:
                windows = media_v2.slice_audio_windows(_extract(item.path, audio_decoder))
                for idx in range(cursor, len(windows)):
                    yield idx, partial(_audio_input, item, windows[idx])
                return
            start_sample = work.cursor.get("audio_sample", 0)
            legacy = cursor > 0 and "audio_sample" not in work.cursor
            if legacy:
                # Old cursors only count audible windows. Replay the last committed
                # window to recover its lookahead/EOF without decoding the silent prefix.
                last = store._conn.execute(
                    "SELECT loc_start FROM chunks WHERE file_id = (SELECT id FROM files WHERE path = ?) "
                    "AND centering_bucket = 'audio' ORDER BY chunk_index DESC LIMIT 1",
                    (str(item.path),),
                ).fetchone()
                assert last is not None  # The cursor and its audio occurrences were saved atomically.
                start_sample = round(last[0] * _AUDIO_RATE)
            with closing(iter(media_v2.decode_audio_pcm16k(item.path, start_sample=start_sample))) as blocks:
                windows = _iter_audio_windows(blocks, start_sample=start_sample)
                idx = cursor
                while True:
                    if _phase_expired() or not _ready(wait_for_cpu=False):
                        raise _SlicePaused
                    try:
                        next_sample, win = _extract(item.path, lambda _: next(windows))
                    except StopIteration:
                        break
                    if legacy or win is None:
                        work.cursor["audio_sample"] = next_sample
                        legacy = False
                        continue

                    yield idx, partial(_stream_audio_input, work, win, next_sample)
                    idx += 1

    def _save(work: _FileProgress, chunks: list[ChunkInput]) -> None:
        item = work.item
        existing = store.get_file(item.path)
        complete = all(work.cursor.get(p) == -1 for p in work.phases)
        info: dict[str, Any] = {
            "watch_cursor": work.cursor, "watch_subtitles": item.subtitle_stamp,
            "watch_helper": helper is not None,
        }
        if _uses_bounded_record_chunks(item.path, item.kind):
            info["watch_text_chunk_cap"] = chunking_v2.MAX_CHARS
        # Persist the dependency only after its slot was consumed. Cursor 1 means
        # the pure image is already saved, but the caption has not been processed.
        caption_done = work.cursor.get("vision") in {-1, 2}
        if work.caption_stamp is not None and caption_done:
            info["watch_caption"] = work.caption_stamp
        with store._conn:
            if existing and (work.reset or (work.replace_caption and caption_done)):
                _watch_reconcile.remember_file_vectors(store, existing.id)
            fid = store.upsert_file(
                dir_id=item.dir_id, path=item.path, dev=item.dev, ino=item.ino, mtime=item.mtime,
                size=item.size, kind=item.kind, scope=config.scope, sha256=hashes.get(item.path),
                backfill_complete=int(complete),
                info=info, _commit=False,
            )
            if work.reset:
                # The opening share replaces old occurrences. Keep their probe
                # metadata in SQLite until the tail finishes, possibly in another slice.
                if not complete:
                    store._conn.execute(
                        "INSERT OR REPLACE INTO watch_replaced_probes(file_id, chunk_key, metadata_json) "
                        "SELECT file_id, chunk_key, metadata_json FROM chunks "
                        "WHERE file_id=? AND chunk_key IS NOT NULL AND metadata_json != '{}'",
                        (fid,),
                    )
                store._clear_file_chunks(fid)
            elif work.replace_caption and caption_done:
                store._conn.execute(
                    "DELETE FROM fts WHERE rowid IN (SELECT id FROM chunks WHERE file_id=? AND chunk_index=1)", (fid,),
                )
                store._conn.execute("DELETE FROM chunks WHERE file_id=? AND chunk_index=1", (fid,))
                work.replace_caption = False
            if chunks:
                row = store._conn.execute(
                    "SELECT chunk_index FROM chunks WHERE file_id=? ORDER BY chunk_index DESC LIMIT 1", (fid,),
                ).fetchone()
                start = row[0] + 1 if row else 0
                store._insert_file_chunks(fid, [replace(ch, chunk_index=start + i) for i, ch in enumerate(chunks)])
            if complete:
                store._conn.execute("DELETE FROM watch_replaced_probes WHERE file_id=?", (fid,))
        work.reset = False

    def _run_file_phase(work: _FileProgress, phase: str, sets_scale: int) -> bool:
        """Return False on a pause, after closing extraction and saving progress."""
        item = work.item
        start = work.cursor.get(phase, 0)
        start_sample = work.cursor.get("audio_sample")
        cursor = start
        chunks = []
        paused = False
        try:
            with closing(_work(work, phase, start)) as source:
                while not _phase_expired():
                    try:
                        idx, make_chunk = next(source)
                    except StopIteration:
                        cursor = -1
                        break
                    cursor = idx
                    if sets_scale and idx >= head_limit:
                        break
                    if not _ready(wait_for_cpu=False):
                        raise _SlicePaused
                    if make_chunk is not None:
                        if (chunk := make_chunk(sets_scale)) is not None:
                            chunks.append(chunk)
                        make_chunk = None
                    cursor = idx + 1
        except _SlicePaused:
            paused = True
        except _ExtractionFailed:
            failed.add(item.path)
        finally:
            probe_cache.clear()
        if phase == "audio":
            if work.cursor.get("audio_sample") == -1:
                cursor = -1  # EOF confirmed, even if no time remains to pull the generator again.
            if cursor == -1 or (audio_decoder is not None and cursor != start):
                work.cursor.pop("audio_sample", None)
        if phase == "text" and item.kind == "pdf" and cursor == -1:
            work.cursor.pop("pdf_text_page", None)
            work.cursor.pop("pdf_text_part", None)
        if cursor != start or chunks or work.cursor.get("audio_sample") != start_sample:
            work.cursor[phase] = cursor
            _save(work, chunks)
        return not paused

    def _wait_for_audio(path: Path) -> None:
        audio_waiting.add(path)
        stats.audio_waiting_files = len(audio_waiting)

    def _video_opens(item: DiscoveredFile) -> bool:
        try:
            return bool(_extract(item.path, media_v2.video_opens))
        except _ExtractionFailed:
            failed.add(item.path)  # Set aside like any unreadable file.
            return True

    def _open_phases(work: _FileProgress) -> tuple[str, ...]:
        """The phases this run can do; sound waits while ffmpeg is missing."""
        if audio_missing and "audio" in work.phases:
            return tuple(p for p in work.phases if p != "audio")
        return work.phases

    def _phases_for(item: DiscoveredFile) -> tuple[str, ...]:
        if text_only:
            if item.kind == "video":
                return ("text",) if item.sidecars else ()  # Its subtitles are text.
            if item.kind in {"image", "screenshot", "audio"}:
                return ()
            if item.kind == "pdf":
                return ("text",) if helper is not None else ()
            return ("text",)
        if item.kind == "pdf":
            return ("text", "vision") if helper is not None else ()
        if item.kind == "video":
            return _PHASES
        if item.kind in {"image", "screenshot"}:
            return ("vision",)
        if item.kind == "audio":
            return ("audio",)
        if item.path.suffix.lower() in _MARKDOWN_EXTENSIONS or (item.kind == "html" and helper is not None):
            return ("text", "vision")
        return ("text",)

    # Reuse name lookups across small crawl batches in the same directory, but
    # restat the selected README before every read (edits needn't change the directory).
    readme_names: dict[int, tuple[list[int], Path | None]] = {}

    def _readme_source(item: DiscoveredFile) -> _FileStamp | None:
        cached = readme_names.get(item.dir_id)
        if cached is not None and cached[0] == item.directory_stamp:
            path = cached[1]
            if path is None:
                return None
            if (st := _eligible_stat(item, path)) is not None:
                return _file_stamp(path, st)
        best: tuple[int, str] | None = None
        stamp = None
        with _summary_directory(item.dir_path, item.directory_stamp) as fd, os.scandir(fd) as entries:
            for entry in entries:
                if _deadline_reached():
                    return None
                name = entry.name.casefold()
                if name not in _README_NAMES:
                    continue
                order = (_README_NAMES.index(name), entry.name)
                if best is not None and order >= best:
                    continue
                path = item.dir_path / entry.name
                if (st := _eligible_stat(item, path)) is not None:
                    best, stamp = order, _file_stamp(path, st)
        if len(readme_names) >= _FILES_PER_ROOT:
            readme_names.pop(next(iter(readme_names)))
        readme_names[item.dir_id] = item.directory_stamp, Path(stamp[0]) if stamp is not None else None
        return stamp

    def _gist_jobs(
        items: Sequence[DiscoveredFile],
    ) -> Iterator[tuple[DiscoveredFile, media_v2.CompositeUnit, str, _FileStamp | None]]:
        folders: dict[int, list[DiscoveredFile]] = defaultdict(list)
        for item in items:
            if item.kind in {"image", "screenshot"} or item.path.name.casefold() in _README_NAMES:
                folders[item.dir_id].append(item)
        for dir_id, files in folders.items():
            directory = store.get_directory(dir_id)
            if directory is None:
                continue
            item = files[0]
            # A folder's eligible images may arrive across multiple crawl batches.
            sources = {f.path for f in files if f.kind in {"image", "screenshot"}}
            sources.update(Path(row[0]) for row in store._conn.execute(
                "SELECT path FROM files WHERE dir_id=? AND scope=? AND kind IN ('image','screenshot') "
                "ORDER BY path LIMIT 12", (dir_id, config.scope),
            ))
            stamps = {
                path: _file_stamp(path, st) for path in sorted(sources)
                if (st := _eligible_stat(item, path)) is not None
            }
            existing = store.get_file(item.dir_path / ".folder_gist")
            readme = None
            head = None
            if stamps:
                try:
                    readme = _readme_source(item)
                except OSError:
                    continue  # Incomplete lookup is not evidence that a README went away.
                if _deadline_reached():
                    return
                if readme is not None:
                    head = _read_summary(Path(readme[0]), readme, item.directory_stamp, 4096)
                    if head is None or not ranking_v2.has_words(head := head[:600]) or "\x00" in head:
                        readme, head = None, None
            gist = media_v2.build_folder_gist(stamps, folder_context=directory.rel_label, readme_head=head or "")
            if gist is None:
                continue  # A partial discovery batch cannot prove that a gist has expired.
            seed: list[Any] = [gist.prompt_text, gist.max_soft_tokens, [stamps[p] for p in gist.image_paths]]
            if readme is not None:
                seed.append(readme)  # Keep the legacy seed byte-for-byte for visual-only gists.
            key = _hash_key("v2|gist", config.model_id, config.dim, json.dumps(seed))
            if existing is None or existing.info.get("watch_gist_key") != key:
                yield item, gist, key, readme

    def _index_gist(
        item: DiscoveredFile, gist: media_v2.CompositeUnit, key: str, readme: _FileStamp | None,
    ) -> None:
        path = item.dir_path / ".folder_gist"
        chunk = _embed(
            ChunkInput(
                0, key, "folder_gist", preview=gist.prompt_text[:200], title=item.dir_path.name,
                rel_path=item.dir_path.name, body=gist.prompt_text,
            ),
            lambda: active_embedder.embed_images(
                [gist.image_paths], texts=[gist.prompt_text], dim=config.dim,
                max_soft_tokens=gist.max_soft_tokens,
            ),
            probe="text_probe",
        )
        with store._conn:
            fid = store.upsert_file(
                dir_id=item.dir_id, path=path, dev=_GIST_DEV, ino=-item.dir_id, mtime=0.0,
                size=len(gist.image_paths), kind="folder", scope=config.scope,
                info={"watch_gist_key": key, "watch_dev": sqlite_int(item.dev), "watch_gist_readme": readme}, _commit=False,
            )
            _watch_reconcile.remember_file_vectors(store, fid)
            store._clear_file_chunks(fid)
            store._insert_file_chunks(fid, [chunk])
        probe_cache.clear()

    def _stale_gist(scan: RootScan, file_id: int, parent: Path, device: int) -> bool:
        """Invalidate derived text/vectors only with authoritative directory coverage."""
        covered = state.coverage(scan, str(parent))
        if _deadline_reached() or covered is None or covered[0] != "complete":
            return False
        policy = policies[scan.root]
        reason, st = policy.check(parent)
        stamp = covered[1].get("stamp")
        if reason or st is None or sqlite_int(st.st_dev) != device or _watch_reconcile.directory_stamp(st) != stamp:
            return False
        existing = store.get_file(file_id)
        readme = existing.info.get("watch_gist_readme") if existing else None
        try:
            with _summary_directory(parent, stamp) as fd, os.scandir(fd) as entries:
                if readme:
                    path = Path(readme[0])
                    if path.parent != parent:
                        return False
                    reason, source = policy.check(path, parent_stat=st)
                    if reason == "unreadable":
                        return False
                    if (reason or source is None or list(_file_stamp(path, source)) != readme
                            or quarantine.is_quarantined(path)):
                        return _watch_reconcile.directory_stamp(_fsio.lstat(parent)) == stamp

                required = 1 if readme else 4
                for index, entry in enumerate(entries):
                    if index >= _GIST_REVIEW_ENTRIES or _deadline_reached():
                        return False
                    path = parent / entry.name
                    if _classify_watch_kind(path) != "image":
                        continue
                    reason, visual = policy.check(path, parent_stat=st)
                    if reason == "unreadable":
                        return False
                    if not reason and visual and stat.S_ISREG(visual.st_mode) and not quarantine.is_quarantined(path):
                        required -= 1
                        if required == 0:
                            return False
                return _watch_reconcile.directory_stamp(_fsio.lstat(parent)) == stamp
        except OSError:
            return False

    parity_checked = False
    window_deadline: float | None = None
    active_phase: Optional[str] = None
    last_logged_phase: Optional[str] = None
    labels_left = _LABELS_PER_SLICE
    gists_left = _GISTS_PER_SLICE

    def _unload_active() -> None:
        nonlocal active_phase
        if active_phase is not None:
            active_embedder.unload()
            active_phase = None

    def _activate_phase(phase: str) -> None:
        nonlocal active_phase
        if active_phase == phase:
            return
        if active_phase is not None:
            active_embedder.unload()
            active_phase = None
        _apply_caps(phase)
        active_phase = phase

    def _close_embedder() -> None:
        nonlocal active_phase
        if embedder is None and callable(getattr(active_embedder, "close", None)):
            active_embedder.close()  # type: ignore[attr-defined]
            active_phase = None
        else:
            _unload_active()

    def _ensure_parity() -> None:
        nonlocal parity_checked
        if parity_checked:
            return
        _activate_phase("text")
        _yield_gpu()
        golden = active_embedder.embed_texts([_GOLDEN_TEXT], dim=config.dim, task="Document")
        runtime, probes = getattr(active_embedder, "parity_versions", lambda: ("injected", {}))()
        store.ensure_golden_parity(
            np.asarray(golden).reshape(config.dim), model_id=config.model_id,
            runtime_version=runtime, probe_versions=probes,
        )
        parity_checked = True

    def _run_batch(items: list[DiscoveredFile], pending: list[_FileProgress], sets_scale: int) -> None:
        nonlocal labels_left, gists_left, phase_deadline, last_logged_phase
        dirs = {}
        if sets_scale:
            for item in items:
                if len(dirs) >= labels_left:
                    break
                directory = store.get_directory(item.dir_id)
                if directory is not None and directory.chunk_key is None:
                    dirs[item.dir_id] = item, directory
        # A folder's picture summary needs the built-in model.
        gists = list(islice(_gist_jobs(items), gists_left)) if sets_scale and not text_only else []

        def file_work(phase: str) -> list[_FileProgress]:
            return [
                work for work in pending
                if phase in _open_phases(work) and work.item.path not in failed
                and work.cursor.get(phase, 0) >= 0
                and (not sets_scale or work.cursor.get(phase, 0) < head_limit)
            ]

        for phase_idx, phase in enumerate(_PHASES):
            phase_items = file_work(phase)
            labels = list(dirs.values()) if phase == "text" else []
            gist_work = gists if phase == "vision" else []
            if not (phase_items or labels or gist_work):
                continue
            if not _ready():
                return
            _ensure_parity()
            _activate_phase(phase)
            if sets_scale and last_logged_phase != phase:
                stats.phase_order.append(phase)
            last_logged_phase = phase
            remaining_phases = sum(bool(file_work(p) or (p == "vision" and gists))
                                   for p in _PHASES[phase_idx + 1:])
            # Split this window's time (or the slice's, with one root) among the towers it needs.
            limit = window_deadline if window_deadline is not None else deadline
            if limit is not None and (remaining_phases or window_deadline is not None):
                now = clock()
                phase_deadline = now + max(0.0, limit - now) / (1 + remaining_phases)
            try:
                for work in phase_items:
                    # Yield the batch (not the slice) between work units to
                    # give vision and audio time even with a text backlog.
                    while not _phase_expired() and _ready():
                        _activate_phase(phase)
                        if _run_file_phase(work, phase, sets_scale):
                            break
                    if _phase_expired():
                        break
                    if stats.held or stats.stopped or stats.timed_out_slice:
                        return
                for item, directory in labels:
                    if _phase_expired():
                        break
                    if not _ready():
                        return
                    if not _eligible_now(item, item.path):
                        continue
                    label = directory.rel_label
                    key = _hash_key("v2|dir", config.model_id, config.dim, label)
                    if not store.has_vector(key):
                        _activate_phase(phase)
                        _yield_gpu()
                        vec = active_embedder.embed_texts([label], dim=config.dim, task="Document")
                        store.upsert_vector(key, np.asarray(vec).reshape(config.dim), dtype="float16")
                        stats.dirs_embedded += 1
                    store.upsert_directory(directory.path, label, scope=directory.scope, chunk_key=key)
                    labels_left -= 1
                for item, gist, key, readme in gist_work:
                    if _phase_expired():
                        break
                    if not _ready():
                        return
                    if readme is not None:
                        path = Path(readme[0])
                        st = _eligible_stat(item, path) if path not in failed else None
                        if st is None or _file_stamp(path, st) != readme:
                            continue
                    if all(path not in failed and _eligible_now(item, path) for path in gist.image_paths):
                        _activate_phase(phase)
                        try:
                            _index_gist(item, gist, key, readme)
                        except ImageDecodeError:
                            continue  # The unreadable photo is set aside on its own pass; retry the gist later.
                        gists_left -= 1
            finally:
                phase_deadline = None

    def _consume(scans: list[RootScan], stage: FileStage) -> bool:
        items = []
        pending = []
        jobs: list[tuple[RootScan, QueuedFile, _FileProgress | None]] = []
        seen = set()
        promoted = False
        for scan in scans:
            for job in state.files(scan, _FILES_PER_WINDOW, stage=stage):
                if _deadline_reached():
                    break
                if job.path in seen:
                    state.finish(scan, job.sequence)
                    continue  # Nested configured roots can discover the same filesystem entry.
                seen.add(job.path)
                item, moved = _discovered_file(
                    store, policies[scan.root], job, quarantine.is_quarantined, helper is not None,
                )
                stats.files_moved += moved
                if item is None:
                    state.finish(scan, job.sequence)
                    continue
                if stage == "tail" and item.needs_embed:
                    state.defer(scan, job.sequence, stage="opening")
                    promoted = True
                    break
                if item.kind == "video" and item.needs_embed and has_video_stream(item.path) is False:
                    # Sound saved without pictures (voice memos and recordings often use .mp4).
                    item = replace(item, kind="audio", sidecars=(), subtitle_stamp=[])
                items.append(item)
                approved[item.path] = item
                approved.update((path, item) for path in item.sidecars)
                if audio_missing and item.kind == "video" and item.needs_embed and not _video_opens(item):
                    # Without ffprobe, a video that won't open may be sound alone; it waits for ffmpeg too.
                    items.pop()
                    _wait_for_audio(item.path)
                    jobs.append((scan, job, None))
                    continue
                work = None
                image = item.kind in {"image", "screenshot"}
                caption = _caption_source(item) if image else None
                existing = store.get_file(item.path) if not item.needs_embed and (image or item.needs_backfill) else None
                replace_caption = bool(existing and image and existing.info.get("watch_caption") != (
                    list(caption) if caption is not None else None
                ))
                if (item.needs_embed or item.needs_backfill or replace_caption) and (phases := _phases_for(item)):
                    cursor = existing.info.get("watch_cursor", {}) if existing else {}
                    if replace_caption and cursor.get("vision") != 0:
                        cursor["vision"] = 1  # Do not reset or re-embed the existing pure image.
                    if existing and existing.sha256:
                        hashes[item.path] = existing.sha256
                    work = _FileProgress(item, phases, cursor, not cursor, caption, replace_caption)
                    pending.append(work)
                    if audio_missing and "audio" in phases and cursor.get("audio", 0) != -1:
                        _wait_for_audio(item.path)
                jobs.append((scan, job, work))
            if promoted:
                break
        nonlocal window_deadline
        try:
            if promoted:
                return True  # Known new openings outrank every prepared tail.
            if deadline is not None and len(policies) > 1:
                # A window holds many files, so give each root a share of what's left of a timed
                # slice; the rest of the window waits for the root's next turn.
                now = clock()
                window_deadline = now + max(0.0, deadline - now) / len(policies)
            _run_batch(items, pending, int(stage == "opening"))
            for scan, job, work in jobs:
                if work is None or work.item.path in failed or all(
                    work.cursor.get(p) == -1 for p in _open_phases(work)
                ):
                    state.finish(scan, job.sequence)
                elif all(work.cursor.get(p, 0) == -1 or work.cursor.get(p, 0) >= head_limit
                         for p in _open_phases(work)):
                    state.defer(scan, job.sequence, stage="tail")
                else:
                    state.defer(scan, job.sequence)
        finally:
            window_deadline = None
            # An exception (including a rolled-back save) never acknowledges jobs.
            approved.clear()
            failed.clear()
            hashes.clear()
        return False

    with ExitStack() as stack:
        try:
            helper = stack.enter_context(helper_client if helper_client is not None else HelperClient())
        except FileNotFoundError:
            if helper_client is not None:
                raise
            helper = None  # Foreground/deep indexing still works without the optional app.
        get_telemetry = telemetry_fn or (
            (lambda: asdict(helper.telemetry())) if helper is not None else _default_telemetry
        )
        if not _ready() or not policies:
            return stats
        # Serialize Watch writers by DB, including callers with different journal paths.
        # Do not unlink the lock file: another process may already have the inode open.
        db_path = config.db_path.expanduser().resolve()
        db_path.parent.mkdir(parents=True, exist_ok=True)
        lock = stack.enter_context(db_path.with_name(db_path.name + ".watch.lock").open("ab"))
        try:
            _fsio.lock_exclusive(lock)
        except BlockingIOError:
            stats.held = True
            stats.hold_reason = "another Watch slice is using this index"
            return stats
        quarantine = fs_guards.ExtractionQuarantine(config.state_dir)
        quarantine.recover_stale_sessions()
        store = stack.enter_context(StoreV2(db_path))
        stack.callback(_close_embedder)
        store.ensure_compatible(config.model_id, config.dim)
        _migrate_gist_identities(store)
        state = WatchState(store)
        scans = [state.begin(root, config.scope) for root in policies]
        if all(state.is_reviewed(scan) for scan in scans):
            scans = [state.restart(scan) for scan in scans]
        # Rotate the starting root across processes, even if a tiny budget permits
        # only one batch. Each round then takes a bounded number of roots/jobs.
        order_key = "watch_rotation:" + hashlib.sha256(
            json.dumps([config.scope, list(policies)]).encode()
        ).hexdigest()[:16]
        offset = int(store.get_meta().get(order_key, "0")) % len(scans)
        store.set_meta(order_key, str((offset + 1) % len(scans)))
        order = scans[offset:] + scans[:offset]
        skips: Counter[str] = Counter()
        last_discovery_seconds = 0.0
        try:
            while _ready():
                for start in range(0, len(order), _ROOTS_PER_ROUND):
                    group = order[start:start + _ROOTS_PER_ROUND]
                    # A small producer:consumer window avoids loading every queued path
                    # or letting discovery bury new work behind an unbounded open queue.
                    for scan in group:
                        # Fill a window of files before indexing so each tower loads once for
                        # all of them, but don't let a slow or sparse crawl hold indexing back.
                        fill_began = clock()
                        while not (state.is_exhausted(scan)
                                   or state.has_files(scan, stage="opening", offset=_FILES_PER_WINDOW - 1)):
                            if clock() - fill_began >= _WINDOW_FILL_SECONDS and state.has_files(
                                    scan, stage="opening"):
                                break
                            if not _ready():
                                return stats
                            if last_discovery_seconds > 1.0:
                                _unload_active()
                            began = clock()
                            batch = _watch_discovery.advance(
                                state, scan, policies[scan.root], _classify_watch_kind,
                                expired=_deadline_reached, quarantined=quarantine.is_quarantined,
                                uncapped=deadline is None,
                            )
                            last_discovery_seconds = clock() - began
                            stats.discovery_seconds += last_discovery_seconds
                            stats.files_scanned += batch.files
                            skips.update(batch.skips)
                            if _deadline_reached():
                                break
                    if not _ready():
                        return stats
                    _consume(group, "opening")
                if stats.held or stats.stopped or stats.timed_out_slice:
                    return stats
                if any(not state.is_exhausted(scan) or state.has_files(scan, stage="opening") for scan in scans):
                    continue
                for start in range(0, len(order), _ROOTS_PER_ROUND):
                    if not _ready():
                        return stats
                    if _consume(order[start:start + _ROOTS_PER_ROUND], "tail"):
                        break
                # A tail observed a newer fingerprint. Give its new opening priority.
                if any(state.has_files(scan) for scan in scans):
                    continue
                _unload_active()
                # Only now are moves in all configured roots reconciled.
                began = clock()
                for scan in scans:
                    if not state.is_reviewed(scan):
                        if not _ready():
                            return stats
                        deleted, pruned = _review_root(
                            store, state, scan, stale_gist=partial(_stale_gist, scan),
                            policy=policies[scan.root], nested=_nested_roots(scan.root, policies),
                        )
                        stats.files_deleted += deleted
                        stats.orphans_pruned += pruned
                with store._conn:
                    pruned, gc_done = _watch_reconcile.collect_vectors(store)
                stats.orphans_pruned += pruned
                stats.discovery_seconds += clock() - began
                if gc_done and all(state.is_reviewed(scan) for scan in scans):
                    break
        finally:
            _finish_discovery_stats(stats, state, scans, skips)
    return stats
