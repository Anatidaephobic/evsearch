"""Weight-free unit tests for watch_v2 three-phase scheduler, InteractiveGPUGate, and CLI."""

from __future__ import annotations

import builtins
import dataclasses
try:
    import fcntl
except ImportError:  # Windows uses LockFileEx; see test_windows_port.py
    fcntl = None
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

from evsearch import _fsio, _iwork, _watch_cpu, chunking_v2, fs_guards, media_v2, watch_settings, watch_v2, windows_platform
from evsearch.macos_helper import PdfPageInfo, SystemTelemetry
from evsearch.cli import build_parser, main
from evsearch.server import create_app
from evsearch.store_v2 import ChunkInput, StoreV2
from evsearch.watch_v2 import (
    InteractiveGPUGate,
    WatchConfig,
    run_watch_slice,
    scan_and_reconcile,
)


@pytest.fixture(autouse=True)
def _no_real_helper(monkeypatch, tmp_path):
    monkeypatch.setenv("EVSEARCH_INTERACTIVE_LOCK", str(tmp_path / "interactive.lock"))

    def not_installed():
        raise FileNotFoundError("EvsearchHelper.app is not installed")

    monkeypatch.setattr(watch_v2, "HelperClient", not_installed)
    monkeypatch.setattr(_watch_cpu, "_read_host_ticks", lambda: None)


class _FakePhaseEmbedder:
    """Deterministic weight-free embedder recording exact phase transitions."""

    def __init__(self, dim: int = 32) -> None:
        self.dim = dim
        self.phases: list[str] = []
        self.text_calls: list[list[str]] = []
        self.image_calls: list[list[Any]] = []
        self.image_prompts: list[list[str] | None] = []
        self.audio_calls: list[int] = []
        self.last_text_probes = []
        self.last_audio_probes = []
        self.unload_count = 0

    def _vec(self, seed_text: str) -> np.ndarray:
        h = abs(hash(seed_text)) % self.dim
        v = np.zeros((self.dim,), dtype=np.float32)
        v[h] = 1.0
        return v

    def embed_texts(self, texts, *, dim: int, task: str = "Document") -> np.ndarray:
        self.phases.append("text")
        self.text_calls.append(list(texts))
        self.last_text_probes = [SimpleNamespace(to_dict=lambda: {"label": "en"}) for _ in texts]
        return np.stack([self._vec(t) for t in texts])

    def embed_images(self, images, *, texts=None, dim: int = 256, max_soft_tokens=None) -> np.ndarray:
        self.phases.append("vision")
        self.image_calls.append(list(images))
        self.image_prompts.append(list(texts) if texts is not None else None)
        for image in images:
            for candidate in image if isinstance(image, (tuple, list)) else (image,):
                if isinstance(candidate, Path):
                    assert candidate.is_file()
        self.last_text_probes = [SimpleNamespace(to_dict=lambda: {"label": "vision-text"})] if texts else []
        return np.stack([self._vec(f"img:{i}") for i in range(len(images))])

    def embed_audio(self, waveforms, *, dim: int = 256) -> np.ndarray:
        self.phases.append("audio")
        self.audio_calls.append(len(waveforms))
        self.last_audio_probes = [SimpleNamespace(to_dict=lambda: {"primary_language": "en"})]
        return np.stack([self._vec(f"aud:{i}") for i in range(len(waveforms))])

    def unload(self) -> None:
        self.unload_count += 1

    def resident_weights_bytes(self, phase: str) -> int:
        return {"text": 275 * 1024**2, "vision": 595 * 1024**2, "audio": 857 * 1024**2}[phase]


def test_interactive_gpu_gate_and_server_integration():
    gate = InteractiveGPUGate(lock_path=None)
    assert not gate.is_busy
    assert gate.yield_if_busy(0.05) is False

    # Bounded timeout when interactive work stays busy
    with gate.interactive():
        assert gate.is_busy
        t0 = time.monotonic()
        assert gate.yield_if_busy(0.05) is True
        elapsed = time.monotonic() - t0
        assert elapsed >= 0.04

    # Early wakeup when interactive work finishes
    started = threading.Event()
    results: list[tuple[bool, float]] = []

    def bg_worker() -> None:
        started.wait(timeout=1.0)
        t_start = time.monotonic()
        yielded = gate.yield_if_busy(0.5)
        results.append((yielded, time.monotonic() - t_start))

    with gate.interactive():
        thread = threading.Thread(target=bg_worker)
        thread.start()
        started.set()
        time.sleep(0.03)
    thread.join(timeout=1.0)
    assert results and results[0][0] is True
    assert results[0][1] < 0.25

    app = create_app(idle_timeout=0, gpu_gate=gate)
    assert app.state.gpu_gate is gate


def test_interactive_gpu_gate_waits_for_separate_process(tmp_path):
    path = tmp_path / "interactive.lock"
    gate = InteractiveGPUGate(path)
    assert gate.yield_if_busy() is False and not path.exists()
    script = (
        "import sys, time\n"
        "from pathlib import Path\n"
        "from evsearch.watch_v2 import InteractiveGPUGate\n"
        "with InteractiveGPUGate(Path(sys.argv[1])).interactive():\n"
        "    print('ready', flush=True)\n"
        "    time.sleep(0.6)\n"
    )
    with subprocess.Popen([sys.executable, "-c", script, str(path)], stdout=subprocess.PIPE, text=True) as child:
        try:
            assert child.stdout.readline().strip() == "ready"
            t0 = time.monotonic()
            assert gate.yield_if_busy(0.25) is True
            assert 0.2 <= time.monotonic() - t0 < 0.6
            assert child.wait(timeout=5) == 0
        finally:
            if child.poll() is None:
                child.kill()
    t0 = time.monotonic()
    assert gate.yield_if_busy(0.25) is False
    assert time.monotonic() - t0 < 0.05
    if sys.platform != "win32":  # Windows mode bits don't show ACLs; the lock sits in a per-user folder.
        assert path.stat().st_mode & 0o777 == 0o600


@pytest.mark.skipif(fcntl is None, reason="checks flock calls")
def test_interactive_gpu_gate_shares_one_lock_for_overlapping_requests(tmp_path):
    path = tmp_path / "interactive.lock"
    gate, watcher = InteractiveGPUGate(path), InteractiveGPUGate(path)
    ready, done = threading.Event(), threading.Event()

    def request() -> None:
        with gate.interactive():
            ready.set()
            done.wait(timeout=5)

    thread = threading.Thread(target=request)
    with patch.object(fcntl, "flock", wraps=fcntl.flock) as flock:
        with gate.interactive():
            thread.start()
            assert ready.wait(timeout=5)
            assert gate.in_flight == 2
        try:
            assert gate.in_flight == 1
            assert watcher.yield_if_busy(0) is True
        finally:
            done.set()
            thread.join(timeout=5)
        assert not thread.is_alive()
        serve_fd = flock.call_args_list[0].args[0]
        assert [call.args[1] for call in flock.call_args_list if call.args[0] == serve_fd] == [
            fcntl.LOCK_SH | fcntl.LOCK_NB, fcntl.LOCK_UN,
        ]
        assert watcher.yield_if_busy(0) is False
        assert gate._fd is None and watcher._fd is None


def test_watch_stays_paused_briefly_after_a_search_in_another_process(tmp_path):
    path = tmp_path / "interactive.lock"
    server, watcher = InteractiveGPUGate(path), InteractiveGPUGate(path)
    with server.interactive():
        pass
    # Without a linger, a finished search leaves nothing to wait for.
    t0 = time.monotonic()
    assert watcher.yield_if_busy(1.0) is False
    assert time.monotonic() - t0 < 0.1
    # With one, Watch keeps out of the way until the searches stop for that long.
    assert watcher.recently_active(0.4)
    t0 = time.monotonic()
    assert watcher.yield_if_busy(5.0, linger=0.4) is True
    assert 0.2 <= time.monotonic() - t0 < 2.0
    assert not watcher.recently_active(0.4)
    # The wait is still bounded by its timeout while searches keep coming.
    with server.interactive():
        pass
    t0 = time.monotonic()
    assert watcher.yield_if_busy(0.1, linger=30.0) is True
    assert time.monotonic() - t0 < 0.5


def test_a_lock_file_left_from_long_ago_doesnt_pause_watch(tmp_path):
    path = tmp_path / "interactive.lock"
    with InteractiveGPUGate(path).interactive():
        pass
    old = time.time() - 3600
    os.utime(path, (old, old))
    assert InteractiveGPUGate(path).yield_if_busy(1.0, linger=5.0) is False
    future = time.time() + 3600
    os.utime(path, (future, future))
    assert InteractiveGPUGate(path).yield_if_busy(1.0, linger=5.0) is False


def test_default_interactive_lock_path_ignores_blank_override(monkeypatch):
    monkeypatch.setenv("EVSEARCH_INTERACTIVE_LOCK", "   ")
    default_path = watch_v2.default_interactive_lock_path()
    assert default_path.name == f"evsearch-interactive-{_fsio.user_tag()}.lock"


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs a FIFO, which Windows has no os.mkfifo for")
def test_interactive_gpu_gate_rejects_non_file(tmp_path):
    fifo = tmp_path / "not-a-file"
    os.mkfifo(fifo)
    with InteractiveGPUGate(fifo).interactive():
        assert not InteractiveGPUGate(fifo).yield_if_busy(0)


def test_interactive_gpu_gate_unwritable_lock_is_best_effort(tmp_path, monkeypatch):
    path = tmp_path / "interactive.lock"
    real_open = os.open

    def denied_lock(file, *args, **kwargs):
        if file == path:
            raise PermissionError("unwritable lock directory")
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(os, "open", denied_lock)
    gate = InteractiveGPUGate(path)
    with gate.interactive():
        assert gate.in_flight == 1
        assert InteractiveGPUGate(path).yield_if_busy() is False
    assert gate.yield_if_busy() is False


def test_scan_and_reconcile_guardrails_moves_and_orphan_gc(tmp_path, monkeypatch):
    root = tmp_path / "docs"
    root.mkdir()
    state_dir = tmp_path / "state"
    db_path = tmp_path / "v2.db"

    # Keep skipped directories & packages
    cached = root / "cache_dir"
    cached.mkdir()
    (cached / "CACHEDIR.TAG").write_bytes(b"Signature: 8a477f597d28d172789f06886806bc55")
    (cached / "skip.txt").write_text("ignored cachedir")

    noindex_suffix = root / "Private.noindex"
    noindex_suffix.mkdir()
    (noindex_suffix / "secret.md").write_text("ignored suffix")

    noindex_marker = root / "Marked"
    noindex_marker.mkdir()
    (noindex_marker / ".noindex").touch()
    (noindex_marker / "secret.md").write_text("ignored marker")

    pkg = root / "MyApp.app"
    pkg.mkdir()
    (pkg / "Info.plist").write_text("<plist/>")

    # Machine-generated dataset subfolder (300 images) must be auto-skipped when not root
    dataset = root / "camera_dump"
    dataset.mkdir()
    for i in range(300):
        (dataset / f"IMG_{i:04d}.jpg").touch()

    # Role skip list
    (root / ".env.local").write_text("SECRET=123")
    (root / "uv.lock").write_text("lock")

    # Dataless file must never be opened
    cloud_ts = root / "cloud.ts"
    cloud_ts.touch()
    real_is_dataless = fs_guards.is_dataless
    monkeypatch.setattr(
        fs_guards,
        "is_dataless",
        lambda p: True if Path(p).name == "cloud.ts" else real_is_dataless(p),
    )

    # .ts MPEG-TS vs TypeScript disambiguation
    video_ts = root / "clip.ts"
    video_ts.write_bytes((b"\x47" + b"\0" * 187) * 3)
    code_ts = root / "app.ts"
    code_ts.write_text("export const x = 1;\n")

    # Quarantined poison file
    poison = root / "poison.md"
    poison.write_text("crash")
    quarantine = fs_guards.ExtractionQuarantine(state_dir, "old")
    quarantine.quarantine_file(poison)

    # Moved file & deleted file
    moved_src = root / "old_name.md"
    moved_src.write_text("This document contains enough real prose words for indexing.")
    deleted_src = root / "gone.md"
    deleted_src.write_text("Soon deleted file.")

    with StoreV2(db_path) as store:
        store.ensure_compatible("mlx-community/embeddinggemma-2-8bit", 32)
        real_open = open
        opened_names: list[str] = []

        def tracked_open(file, *args, **kwargs):
            opened_names.append(str(file))
            return real_open(file, *args, **kwargs)

        with patch("builtins.open", side_effect=tracked_open):
            scan1 = scan_and_reconcile(store, [root], scope="code", quarantine=quarantine)
        assert not any("cloud.ts" in name for name in opened_names)
        found_names = {f.rel_path: f for f in scan1.files}
        assert set(found_names.keys()) == {"app.ts", "clip.ts", "gone.md", "old_name.md"}
        assert found_names["clip.ts"].kind == "video"
        assert found_names["app.ts"].kind == "code"
        assert scan1.skipped_dataless >= 1
        assert scan1.skipped_datasets == 1

        # Explicit scan root bypasses machine-generated media dataset opt-out
        dataset_scan = scan_and_reconcile(store, [dataset], scope="personal")
        assert dataset_scan.files_scanned == 300
        assert dataset_scan.skipped_datasets == 0

        # Persist moved_src & gone.md with vectors so we can test inode move + deletion + orphan GC
        moved_info = found_names["old_name.md"]
        store.upsert_vector("ck_moved", np.ones((32,), dtype=np.float32), dtype="float16")
        fid_m = store.upsert_file(
            dir_id=moved_info.dir_id,
            path=moved_info.path,
            dev=moved_info.dev,
            ino=moved_info.ino,
            mtime=moved_info.mtime,
            size=moved_info.size,
            kind="doc",
            scope="code",
        )
        store.replace_file_chunks(
            fid_m, [ChunkInput(chunk_index=0, chunk_key="ck_moved", centering_bucket="text", body="moved")]
        )

        gone_info = found_names["gone.md"]
        store.upsert_vector("ck_gone", np.ones((32,), dtype=np.float32), dtype="float16")
        fid_g = store.upsert_file(
            dir_id=gone_info.dir_id,
            path=gone_info.path,
            dev=gone_info.dev,
            ino=gone_info.ino,
            mtime=gone_info.mtime,
            size=gone_info.size,
            kind="doc",
            scope="code",
        )
        store.replace_file_chunks(
            fid_g, [ChunkInput(chunk_index=0, chunk_key="ck_gone", centering_bucket="text", body="gone")]
        )

        # Rename old_name.md -> renamed.md (same dev/ino) and unlink gone.md
        moved_dst = root / "renamed.md"
        moved_src.rename(moved_dst)
        deleted_src.unlink()

        scan2 = scan_and_reconcile(store, [root], scope="code", quarantine=quarantine)
        assert scan2.files_moved == 1
        assert scan2.files_deleted == 1
        assert scan2.orphans_pruned >= 1
        assert not store.has_vector("ck_gone")
        assert store.has_vector("ck_moved")
        renamed_rec = next(f for f in scan2.files if f.rel_path == "renamed.md")
        assert renamed_rec.needs_embed is False


def test_run_watch_slice_three_phase_two_pass_dedup_and_caps(tmp_path):
    root = tmp_path / "vault"
    root.mkdir()
    db_path = tmp_path / "index_v2.db"
    state_dir = tmp_path / "state"

    # Multi-section doc (5 sections -> 5 chunks: Pass 1 embeds 2, Pass 2 backfills 3)
    long_doc = "\n\n".join(
        f"# Section {i}\nThis paragraph explains multimodal search topic {i} in clear prose."
        for i in range(5)
    )
    (root / "guide.md").write_text(long_doc)
    # Identical copy -> chunk_keys should deduplicate with zero extra GPU embeds
    (root / "guide_copy.md").write_text(long_doc)
    # Numeric table -> FTS5-only (chunk_key=None)
    (root / "numbers.csv").write_text("100, 200, 300, 400\n500, 600, 700, 800\n")
    # Image + Audio
    (root / "photo.png").write_bytes(b"fake-png-bytes")
    (root / "clip.wav").write_bytes(b"fake-wav-bytes")

    embedder = _FakePhaseEmbedder(dim=32)
    caps_log: list[tuple[int, int]] = []
    sleeps: list[float] = []
    gate = InteractiveGPUGate()

    config = WatchConfig(
        roots=(root,),
        db_path=db_path,
        state_dir=state_dir,
        scope="personal",
        dim=32,
        first_share_chunks=2,
        hid_micro_sleep_seconds=0.01,
    )
    stats = run_watch_slice(
        config,
        embedder=embedder,
        gpu_gate=gate,
        telemetry_fn=lambda: {
            "low_power": False,
            "thermal_state": ".fair",
            "on_battery": False,
            "non_self_cpu_load": 0.2,
            "num_cores": 8,
            "hid_idle_seconds": 1.0,  # triggers micro_sleep
        },
        apply_mlx_caps_fn=lambda mem, cache: caps_log.append((mem, cache)),
        audio_decoder=lambda _p: np.full(16000, 0.2, dtype=np.float32),
        sleep_fn=sleeps.append,
    )

    assert stats.phase_order == ["text", "vision", "audio"]
    assert not stats.held
    assert stats.dirs_embedded == 1
    assert stats.chunks_fts_only == 1
    assert stats.chunks_embedded_pass1 > 0
    assert stats.chunks_backfilled_pass2 == 6  # 3 tail chunks each for guide.md and guide_copy.md
    assert stats.micro_sleeps > 0 and len(sleeps) == stats.micro_sleeps
    assert embedder.unload_count >= 3

    # Editing Section 0 of guide.md reuses unchanged Sections 1..4 via chunk_key dedup!
    edited_doc = long_doc.replace("topic 0", "updated topic 0")
    (root / "guide.md").write_text(edited_doc)
    re_stats = run_watch_slice(
        config,
        embedder=embedder,
        gpu_gate=gate,
        telemetry_fn=lambda: {"low_power": False, "thermal_state": "nominal", "on_battery": False},
        apply_mlx_caps_fn=lambda mem, cache: caps_log.append((mem, cache)),
    )
    assert re_stats.chunks_reused_dedup == 4
    assert re_stats.chunks_embedded_pass1 == 1

    # Verify MLX caps never dropped below resident weights
    for phase, mem_lim, cache_lim in stats.mlx_caps_applied:
        assert mem_lim >= embedder.resident_weights_bytes(phase)
        assert cache_lim >= 256 * 1024 * 1024

    # Verify sets_scale=1 for Pass 1 opening chunks and sets_scale=0 for Pass 2 backfilled chunks
    with StoreV2(db_path) as store:
        guide_rec = store.get_file(root / "guide.md")
        assert guide_rec is not None and guide_rec.backfill_complete == 1
        chunks = store.get_neighbor_chunks(root / "guide.md", 0, window=20)
        assert [c.sets_scale for c in chunks] == [1, 1, 0, 0, 0]
        assert all(c.metadata["text_probe"] == {"label": "en"} for c in chunks)
        csv_chunks = store.get_neighbor_chunks(root / "numbers.csv", 0, window=5)
        assert len(csv_chunks) == 1 and csv_chunks[0].chunk_key is None


def test_run_watch_slice_throttle_hold_budget_and_quarantine(tmp_path):
    root = tmp_path / "vault"
    root.mkdir()
    (root / "a.md").write_text("This is valid prose with more than four words.")
    (root / "bad.md").write_text("This triggers an extraction failure.")
    state_dir = tmp_path / "state"
    db_path = tmp_path / "hold.db"

    # 1. Hold on .serious thermal state without running embedder
    embedder = _FakePhaseEmbedder(dim=32)
    held_stats = run_watch_slice(
        WatchConfig(roots=(root,), db_path=db_path, state_dir=state_dir, dim=32),
        embedder=embedder,
        telemetry_fn=lambda: {"low_power": False, "thermal_state": ".serious", "on_battery": False},
    )
    assert held_stats.held is True
    assert held_stats.phase_order == []

    # 2. Hold on battery unless allow_on_battery=True
    batt_stats = run_watch_slice(
        WatchConfig(roots=(root,), db_path=db_path, state_dir=state_dir, dim=32, allow_on_battery=False),
        embedder=embedder,
        telemetry_fn=lambda: {"low_power": False, "thermal_state": "nominal", "on_battery": True},
    )
    assert batt_stats.held is True

    # 3. Extraction error quarantines bad.md cleanly while a.md succeeds
    def flaky_extract(path: Path) -> str:
        if path.name == "bad.md":
            raise RuntimeError("corrupt file")
        return path.read_text()

    q_stats = run_watch_slice(
        WatchConfig(roots=(root,), db_path=db_path, state_dir=state_dir, dim=32, allow_on_battery=True),
        embedder=embedder,
        telemetry_fn=lambda: {"low_power": False, "thermal_state": "nominal", "on_battery": True},
        text_extractor=flaky_extract,
    )
    assert q_stats.files_quarantined == 1
    assert fs_guards.ExtractionQuarantine(state_dir).is_quarantined(root / "bad.md")

    # 4. Budget timeout stops slice cleanly when pending work exists
    (root / "fresh.md").write_text("Fresh prose document for budget timeout test.")
    ticks = iter([0.0, 700.0])
    timeout_stats = run_watch_slice(
        WatchConfig(roots=(root,), db_path=db_path, state_dir=state_dir, dim=32, max_minutes=10.0),
        embedder=embedder,
        clock_fn=lambda: next(ticks, 700.0),
    )
    assert timeout_stats.timed_out_slice is True


class _FakeHelper:
    def __init__(self):
        self.active = False
        self.hold = False
        self.html_calls = []
        self.rendered = []
        self.ocr_calls = []

    def __enter__(self):
        self.active = True
        return self

    def __exit__(self, *exc):
        self.active = False

    def telemetry(self):
        assert self.active
        return SystemTelemetry(False, "serious" if self.hold else "fair", False, 0.1, 8, None)

    def ocr_image(self, path):
        assert self.active and path.is_file()
        self.ocr_calls.append(path)
        return "screenshotliteral" if path.name.startswith("Screenshot") else "scannedliteral"

    def _render(self, out_dir, name):
        assert self.active
        path = out_dir / name
        path.write_bytes(name.encode())
        self.rendered.append(path)
        return path

    def render_html(self, path, out_dir):
        self.html_calls.append(path.name)
        return {"images": [str(self._render(out_dir, "viewport.png"))], "timed_out": False}

    def pdf_page_count(self, path):
        assert self.active
        return 3

    def extract_pdf_page(self, path, page_number):
        assert self.active
        text = "A report on changing seasonal conditions and measured rainfall across the coastal provinces."
        return PdfPageInfo(page_number, text if page_number != 3 else "", page_number == 2)

    def render_pdf_page(self, path, page_number, out_dir):
        assert page_number != 1
        png = self._render(out_dir, f"page-{page_number}.png")
        # Pages are rendered and cleaned up one at a time.
        assert all(not previous.exists() for previous in self.rendered[:-1])
        return png


def _watch_config(tmp_path, **kwargs):
    root = tmp_path / "vault"
    root.mkdir()
    return WatchConfig((root,), db_path=tmp_path / "index.db", state_dir=tmp_path / "state", dim=32, **kwargs)


def _run(config, embedder=None, **kwargs):
    return run_watch_slice(
        config, embedder=embedder or _FakePhaseEmbedder(), apply_mlx_caps_fn=lambda *_: None, **kwargs
    )


def test_server_and_watch_default_gate_counts_yields(tmp_path, monkeypatch):
    path = tmp_path / "interactive.lock"
    monkeypatch.setenv("EVSEARCH_INTERACTIVE_LOCK", str(path))
    config = _watch_config(tmp_path, gpu_yield_timeout=0)
    (config.roots[0] / "guide.txt").write_text("A document with enough words for a vector.")
    app = create_app(idle_timeout=0)
    with app.state.gpu_gate.interactive():
        assert _run(config).yields_to_interactive > 0
    assert _run(config).yields_to_interactive == 0


class _WatchClock:
    def __init__(self):
        self.now = 0.0
        self.sleeps: list[float] = []

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


def _forbid_file_open(monkeypatch, path):
    def guarded(real_open):
        def check(file, *args, **kwargs):
            if isinstance(file, (str, Path)) and Path(file) == path:
                pytest.fail(f"opened an ineligible file: {path}")
            return real_open(file, *args, **kwargs)
        return check

    monkeypatch.setattr(builtins, "open", guarded(builtins.open))
    monkeypatch.setattr(Path, "open", guarded(Path.open))


def test_watch_gist_uses_readme_head_and_tracks_edits(tmp_path):
    config = _watch_config(tmp_path, max_minutes=0)
    root = config.roots[0].resolve()
    image = root / "photo.jpg"
    image.write_bytes(b"photo")
    (root / "README.txt").write_text("Do not select this lower priority description.")
    readme = root / "ReadMe"
    start = b"  A\tfolder  introduction with\n useful words and a bad byte \xff."
    readme.write_bytes(start.ljust(4096, b" ") + b" Tailfindme remains in the full primary README.")
    embedder = _FakePhaseEmbedder()
    _run(config, embedder)
    gist_path = root / ".folder_gist"
    # A lone non-UTF-8 byte reads as Windows-1252, the usual encoding of such older files.
    prompt = "vault A folder introduction with useful words and a bad byte \u00ff. <|image|>"
    assert embedder.image_prompts == [None, [prompt]]
    assert embedder.image_calls[-1] == [(image,)]
    with StoreV2(config.db_path) as store:
        (old,) = store.get_neighbor_chunks(gist_path, 0)
        assert old.centering_bucket == "folder_gist"
        assert store.search_fts("tailfindme")

    # Change only the tail: identical prompt, different README dependency stamp.
    with readme.open("ab") as file:
        file.write(b" Longer tail.")
    _run(config, embedder)
    assert embedder.image_prompts == [None, [prompt], [prompt]]
    with StoreV2(config.db_path) as store:
        (new,) = store.get_neighbor_chunks(gist_path, 0)
        assert new.chunk_key != old.chunk_key and not store.has_vector(old.chunk_key)

    readme.unlink()
    (root / "README.txt").unlink()
    _run(config, embedder)
    with StoreV2(config.db_path) as store:
        assert store.get_file(gist_path) is None
        assert not store.has_vector(new.chunk_key)


@pytest.mark.parametrize("image_count", [0, 1])
def test_watch_gist_readme_requires_visual_and_caps_head(tmp_path, image_count):
    config = _watch_config(tmp_path, max_minutes=0)
    root = config.roots[0].resolve()
    caption = "A visual project with many words. " * 50
    (root / "readME.Markdown").write_text(caption)
    if image_count:
        (root / "photo.jpg").write_bytes(b"photo")
    embedder = _FakePhaseEmbedder()
    _run(config, embedder)
    assert embedder.image_prompts == (
        [None, [f"vault {caption[:600].strip()} <|image|>"]] if image_count else []
    )


@pytest.mark.parametrize("count", [1, 4])
@pytest.mark.parametrize("unusable_readme", [None, b"", b"\x00binary words"])
def test_watch_gist_without_readme_matches_legacy_key(tmp_path, count, unusable_readme):
    config = _watch_config(tmp_path, max_minutes=0)
    root = config.roots[0].resolve()
    paths = [root / f"photo-{i}.jpg" for i in range(count)]
    if unusable_readme is not None:
        (root / "README.md").write_bytes(unusable_readme)
    for path in paths:
        path.write_bytes(path.name.encode())
    embedder = _FakePhaseEmbedder()
    _run(config, embedder)
    with StoreV2(config.db_path) as store:
        chunks = store.get_neighbor_chunks(root / ".folder_gist", 0)
        if count == 1:
            assert chunks == [] and embedder.image_prompts == [None]
        else:
            stamps = []
            for path in paths:
                st = path.lstat()
                stamps.append([str(path), st.st_mtime_ns, st.st_size, st.st_dev, st.st_ino])
            prompt = "vault <|image|> <|image|> <|image|> <|image|>"
            seed = json.dumps([prompt, 70, stamps])
            legacy = hashlib.sha256(f"v2|gist|{config.model_id}|d{config.dim}|{seed}".encode()).hexdigest()[:32]
            assert [ch.chunk_key for ch in chunks] == [legacy]
            assert embedder.image_prompts == [None] * 4 + [[prompt]]


@pytest.mark.parametrize("with_readme", [True, False])
def test_watch_reconciles_gist_after_losing_visuals(tmp_path, with_readme):
    config = _watch_config(tmp_path, max_minutes=0)
    root = config.roots[0].resolve()
    (root / "notes.md").write_text("This file remains searchable after the gist disappears.")
    count = 1 if with_readme else 4
    for i in range(count):
        (root / f"visual-{i}.jpg").write_bytes(f"photo {i}".encode())
    if with_readme:
        (root / "README.md").write_text("The rationale for this project is quasars.")
    embedder = _FakePhaseEmbedder()
    _run(config, embedder)
    gist = root / ".folder_gist"
    with StoreV2(config.db_path) as store:
        (chunk,) = store.get_neighbor_chunks(gist, 0)
        assert store.has_vector(chunk.chunk_key)

    (root / "visual-0.jpg").unlink()
    if with_readme:
        (root / "README.md").unlink()
    _run(config, embedder)
    with StoreV2(config.db_path) as store:
        assert store.get_file(gist) is None
        assert not store.has_vector(chunk.chunk_key)
        assert not store.search_fts("quasar")
        assert store.get_file(root / "notes.md") is not None


@pytest.mark.parametrize("reason,count", [("dataless", 1), ("symlink", 4), ("quarantined", 1)])
def test_watch_does_not_open_ineligible_readme(tmp_path, monkeypatch, reason, count):
    config = _watch_config(tmp_path, max_minutes=0)
    root = config.roots[0].resolve()
    path = root / "README.md"
    for i in range(count):
        (root / f"photo-{i}.jpg").write_bytes(f"photo {i}".encode())
    if reason == "symlink":
        target = tmp_path / "forbidden.txt"
        target.write_text("Never read these words for the folder gist.")
        path.symlink_to(target)
    else:
        path.write_text("Never read these words for the folder gist.")
        if reason == "dataless":
            monkeypatch.setattr(fs_guards, "is_dataless", lambda p: Path(p) == path)
        else:
            fs_guards.ExtractionQuarantine(config.state_dir).quarantine_file(path)
    _forbid_file_open(monkeypatch, path)
    embedder = _FakePhaseEmbedder()
    _run(config, embedder)
    assert [p for p in embedder.image_prompts if p] == (
        [["vault <|image|> <|image|> <|image|> <|image|>"]] if count == 4 else []
    )


def test_watch_image_caption_edit_replaces_only_composite(tmp_path):
    config = _watch_config(tmp_path, max_minutes=0)
    root = config.roots[0].resolve()
    image = root / "photo.jpg"
    image.write_bytes(b"image bytes")
    embedder = _FakePhaseEmbedder()
    _run(config, embedder)  # An already indexed image gains a caption on a later slice.
    digest = hashlib.sha256(b"image bytes").hexdigest()
    legacy = hashlib.sha256(f"v2|image|{config.model_id}|d{config.dim}|{digest}|".encode()).hexdigest()[:32]
    with StoreV2(config.db_path) as store:
        (pure,) = store.get_neighbor_chunks(image, 0)
        assert (pure.chunk_index, pure.centering_bucket, pure.chunk_key) == (0, "image", legacy)

    sidecar = root / "photo.txt"
    caption = "A  creekside\n view with quiet water."
    sidecar.write_text(caption)
    _run(config, embedder)
    expected = media_v2.build_caption_composite(" ".join(caption.split()), image).prompt_text
    assert embedder.image_prompts == [None, [expected]]
    assert embedder.image_calls == [[image], [(image,)]]
    with StoreV2(config.db_path) as store:
        current, composite = store.get_neighbor_chunks(image, 0)
        assert current == pure
        assert (composite.chunk_index, composite.centering_bucket) == (1, "composite_vision")
        assert store.get_neighbor_chunks(sidecar, 0)[0].centering_bucket == "text"

    sidecar.write_text("A snowy path with freshly fallen snow.")
    _run(config, embedder)
    assert embedder.image_prompts[-1] == ["A snowy path with freshly fallen snow. <|image|>"]
    assert len(embedder.image_calls) == 3
    with StoreV2(config.db_path) as store:
        current, edited = store.get_neighbor_chunks(image, 0)
        assert current == pure and edited.chunk_key != composite.chunk_key
        assert not store.has_vector(composite.chunk_key) and not store.search_fts("creekside")

    sidecar.unlink()
    _run(config, embedder)
    assert len(embedder.image_calls) == 3
    with StoreV2(config.db_path) as store:
        assert store.get_neighbor_chunks(image, 0) == [pure]
        assert not store.has_vector(edited.chunk_key)


@pytest.mark.parametrize("sidecar_name", ["photo.caption", "photo.jpg.description"])
def test_watch_image_caption_names_precedence_and_length(tmp_path, sidecar_name):
    config = _watch_config(tmp_path, max_minutes=0)
    root = config.roots[0].resolve()
    (root / "photo.jpg").write_bytes(b"photo")
    caption = ("Many  words\tfor \nthis image. " * 100).strip()
    (root / sidecar_name).write_text(caption)
    if sidecar_name == "photo.caption":
        (root / "photo.txt").write_text("A lower priority stem caption.")
        (root / "photo.jpg.caption").write_text("A lower priority full filename caption.")
    embedder = _FakePhaseEmbedder()
    _run(config, embedder)
    assert embedder.image_prompts == [None, [" ".join(caption.split())[:1000].strip() + " <|image|>"]]
    with StoreV2(config.db_path) as store:
        assert store.get_file(root / sidecar_name).kind == "doc"


@pytest.mark.parametrize("reason", ["dataless", "symlink", "quarantined", "oversized", "no_words"])
def test_watch_image_ignores_unusable_caption(tmp_path, monkeypatch, reason):
    config = _watch_config(tmp_path, max_minutes=0)
    root = config.roots[0].resolve()
    image = root / "photo.jpg"
    image.write_bytes(b"photo")
    path = root / "photo.caption"
    if reason == "symlink":
        target = tmp_path / "forbidden.txt"
        target.write_text("Forbidden content must not be loaded.")
        path.symlink_to(target)
    elif reason == "dataless":
        path.touch()
        monkeypatch.setattr(fs_guards, "is_dataless", lambda p: Path(p) == path)
    elif reason == "quarantined":
        path.touch()
        fs_guards.ExtractionQuarantine(config.state_dir).quarantine_file(path)
    elif reason == "oversized":
        path.write_text("This is primary document content. " * 500 + " Oversizedtail")
    else:
        path.write_text("1234 $$$%")
    if reason == "oversized":
        def no_summary(*args, **kwargs):
            pytest.fail("opened an oversized caption for a composite")
        monkeypatch.setattr(watch_v2, "_read_summary", no_summary)
    elif reason != "no_words":
        _forbid_file_open(monkeypatch, path)
    embedder = _FakePhaseEmbedder()
    _run(config, embedder)
    assert embedder.image_prompts == [None]
    with StoreV2(config.db_path) as store:
        assert [c.centering_bucket for c in store.get_neighbor_chunks(image, 0)] == ["image"]
        if reason == "oversized":
            assert store.search_fts("oversizedtail")  # No cap on ordinary text indexing.


def test_watch_rejects_quarantined_caption_alias(tmp_path):
    config = _watch_config(tmp_path, max_minutes=0)
    root = config.roots[0].resolve()
    (root / "photo.jpg").write_bytes(b"photo")
    sidecar = root / "photo.TXT"
    sidecar.write_text("Quarantined caption must not enter the image prompt.")
    fs_guards.ExtractionQuarantine(config.state_dir).quarantine_file(sidecar)
    embedder = _FakePhaseEmbedder()
    _run(config, embedder)
    assert embedder.image_prompts == [None]


def test_watch_image_caption_resumes_after_pure_image(tmp_path, monkeypatch):
    config = _watch_config(tmp_path, max_minutes=0.05, first_share_chunks=2)
    root = config.roots[0].resolve()
    image = root / "photo.jpg"
    image.write_bytes(b"photo")
    (root / "photo.txt").write_text("The caption describes the main visual.")
    clock = _WatchClock()
    embedder = _FakePhaseEmbedder()
    embed_images = embedder.embed_images

    def interrupt(images, **kwargs):
        if kwargs.get("texts") is None:
            clock.now += 4
        return embed_images(images, **kwargs)

    monkeypatch.setattr(embedder, "embed_images", interrupt)
    assert _run(config, embedder, clock_fn=clock.monotonic, telemetry_fn=dict).timed_out_slice
    assert embedder.image_prompts == [None]
    with StoreV2(config.db_path) as store:
        assert store.get_file(image).info["watch_cursor"] == {"vision": 1}
        (pure,) = store.get_neighbor_chunks(image, 0)

    _run(config, embedder, clock_fn=clock.monotonic, telemetry_fn=dict)
    assert embedder.image_prompts == [None, ["The caption describes the main visual. <|image|>"]]
    with StoreV2(config.db_path) as store:
        assert store.get_file(image).info["watch_cursor"] == {"vision": -1}
        current, composite = store.get_neighbor_chunks(image, 0)
        assert current == pure and composite.chunk_index == 1


def test_watch_waits_for_quiet_cpu_before_opening_index(tmp_path):
    config = _watch_config(tmp_path)
    (config.roots[0] / "guide.md").write_text("This document contains a full sentence for indexing.")
    embedder = _FakePhaseEmbedder()
    clock = _WatchClock()
    notices = []

    def before_sleep(seconds):
        assert not config.db_path.exists()
        assert not embedder.phases
        clock.sleep(seconds)

    stats = _run(
        config, embedder, clock_fn=clock.monotonic, sleep_fn=before_sleep,
        telemetry_fn=lambda: {"non_self_cpu_load": 0.95 if clock.now == 0.0 else 0.1},
        on_cpu_wait=lambda: notices.append(clock.now),
    )
    assert clock.sleeps == [3.0] and notices == [0.0]
    assert stats.cpu_wait_seconds == 3.0
    assert not (stats.held or stats.timed_out_slice or stats.cpu_wait_timed_out)
    assert stats.chunks_embedded_pass1 == 1


def test_watch_cpu_wait_times_out_at_slice_deadline(tmp_path):
    config = _watch_config(tmp_path, max_minutes=0.125)
    embedder = _FakePhaseEmbedder()
    clock = _WatchClock()
    samples = []

    def telemetry():
        samples.append(clock.now)
        return {"non_self_cpu_load": 0.95 if clock.now < 7.5 else 0.1}

    stats = _run(
        config, embedder, clock_fn=clock.monotonic, sleep_fn=clock.sleep, telemetry_fn=telemetry,
    )
    assert clock.sleeps == [3.0, 3.0, 1.5] and samples == [0.0, 3.0, 6.0]
    assert stats.timed_out_slice and stats.cpu_wait_timed_out and not stats.held
    assert stats.cpu_wait_seconds == 7.5
    assert not config.db_path.exists() and not embedder.phases


@pytest.mark.parametrize("hold_at", [0.0, 3.0])
def test_watch_safety_hold_wins_over_cpu_wait(tmp_path, hold_at):
    config = _watch_config(tmp_path)
    clock = _WatchClock()
    stats = _run(
        config, clock_fn=clock.monotonic, sleep_fn=clock.sleep,
        telemetry_fn=lambda: {"non_self_cpu_load": 0.95, "low_power": clock.now >= hold_at},
    )
    assert clock.now == hold_at
    assert stats.held and not (stats.timed_out_slice or stats.cpu_wait_timed_out)
    assert stats.cpu_wait_seconds == hold_at
    assert not config.db_path.exists()


def test_watch_uncapped_slice_waits_out_busy_cpu(tmp_path):
    """max_minutes 0 means run until done, so a busy CPU is waited out, however long (Kata mcbb)."""
    config = _watch_config(tmp_path, max_minutes=0)
    (config.roots[0] / "guide.md").write_text("This document contains a full sentence for indexing.")
    embedder = _FakePhaseEmbedder()
    clock = _WatchClock()
    notices = []
    stats = _run(
        config, embedder, clock_fn=clock.monotonic, sleep_fn=clock.sleep,
        telemetry_fn=lambda: {"non_self_cpu_load": 0.95 if clock.now < 3600.0 else 0.1},
        on_cpu_wait=lambda: notices.append(clock.now),
    )
    assert not (stats.held or stats.timed_out_slice or stats.cpu_wait_timed_out)
    assert stats.cpu_wait_seconds == 3600.0 and set(clock.sleeps) == {3.0} and notices == [0.0]
    assert stats.chunks_embedded_pass1 == 1 and set(embedder.phases) == {"text"}


@pytest.mark.parametrize("reading", [{"low_power": True}, {"on_battery": True}, {"thermal_state": "serious"}])
def test_watch_uncapped_slice_still_stops_at_once_for_safety(tmp_path, reading):
    config = _watch_config(tmp_path, max_minutes=0)
    clock = _WatchClock()
    stats = _run(
        config, clock_fn=clock.monotonic, sleep_fn=clock.sleep,
        telemetry_fn=lambda: {"non_self_cpu_load": 0.95, **(reading if clock.now >= 30.0 else {})},
    )
    assert stats.held and not stats.timed_out_slice and clock.now == 30.0
    assert stats.cpu_wait_seconds == 30.0 and not config.db_path.exists()


def test_watch_at_low_priority_keeps_going_while_the_cpu_is_busy(tmp_path):
    """Kata kndz: at low priority the OS makes Watch wait for other apps, so busy CPU alone doesn't pause it."""
    config = dataclasses.replace(_watch_config(tmp_path, max_minutes=0), pause_when_busy=False, priority="low priority (test)")
    (config.roots[0] / "guide.md").write_text("This document contains a full sentence for indexing.")
    clock = _WatchClock()
    notices = []
    stats = _run(config, _FakePhaseEmbedder(), clock_fn=clock.monotonic, sleep_fn=clock.sleep,
                 telemetry_fn=lambda: {"non_self_cpu_load": 0.99}, on_cpu_wait=lambda: notices.append(clock.now))
    assert not stats.held and stats.cpu_wait_seconds == 0.0 and notices == [] and clock.sleeps == []
    assert stats.chunks_embedded_pass1 == 1 and stats.priority == "low priority (test)"


@pytest.mark.parametrize("reading", [{"low_power": True}, {"on_battery": True}, {"thermal_state": "critical"}])
def test_watch_at_low_priority_still_stops_for_safety(tmp_path, reading):
    config = dataclasses.replace(_watch_config(tmp_path, max_minutes=0), pause_when_busy=False)
    stats = _run(config, telemetry_fn=lambda: {"non_self_cpu_load": 0.2, **reading})
    assert stats.held and not config.db_path.exists()


@pytest.mark.parametrize("max_minutes", [-1, float("inf"), float("nan")])
def test_watch_rejects_invalid_slice_budget(tmp_path, max_minutes):
    config = _watch_config(tmp_path, max_minutes=max_minutes)
    with pytest.raises(ValueError, match="max_minutes must be finite and non-negative"):
        _run(config)
    assert not config.db_path.exists()


@pytest.mark.parametrize("times_out", [False, True])
def test_watch_saves_audio_cursor_and_closes_decoder_before_cpu_retry(tmp_path, monkeypatch, times_out):
    config = _watch_config(tmp_path, max_minutes=0.125)
    audio_path = config.roots[0] / "clip.wav"
    audio_path.write_bytes(b"synthetic fixture")
    embedder = _FakePhaseEmbedder()
    embed_audio = embedder.embed_audio
    clock = _WatchClock()
    decode_events = []
    embedding_unloads = []

    def decode(path, *, start_sample=0):
        assert path == audio_path
        decode_events.append("opened")
        try:
            block = np.full(16000, 0.2, dtype=np.float32)
            for _ in range(start_sample // 16000, 55):
                yield block
        finally:
            decode_events.append("closed")

    def count_unloads(*args, **kwargs):
        embedding_unloads.append(embedder.unload_count)
        return embed_audio(*args, **kwargs)

    def before_sleep(seconds):
        assert decode_events == ["opened", "closed"]
        assert embedder.unload_count > embedding_unloads[0]
        with StoreV2(config.db_path) as store:
            assert store.get_file(audio_path).info["watch_cursor"] == {"audio": 1, "audio_sample": 25 * 16000}
            chunks = store.get_neighbor_chunks(audio_path, 0)
            assert [(c.loc_start, c.loc_end) for c in chunks] == [(0.0, 30.0)]
        clock.sleep(seconds)

    def telemetry():
        busy = embedder.audio_calls and (times_out or clock.now == 0.0)
        return {"non_self_cpu_load": 0.95 if busy else 0.1}

    monkeypatch.setattr(media_v2, "decode_audio_pcm16k", decode)
    monkeypatch.setattr(embedder, "embed_audio", count_unloads)
    stats = _run(config, embedder, clock_fn=clock.monotonic, sleep_fn=before_sleep, telemetry_fn=telemetry)
    assert stats.files_quarantined == 0 and not stats.held
    assert stats.phase_order == ["text", "audio"]
    assert stats.cpu_wait_timed_out is stats.timed_out_slice is times_out
    assert stats.cpu_wait_seconds == (7.5 if times_out else 3.0)
    if times_out:
        assert decode_events == ["opened", "closed"] and embedder.audio_calls == [1]
        resumed = _run(config, embedder, clock_fn=clock.monotonic, telemetry_fn=dict)
        assert resumed.phase_order == ["audio"] and not (resumed.held or resumed.timed_out_slice)

    assert decode_events == ["opened", "closed", "opened", "closed"]
    assert embedder.audio_calls == [1, 1]
    with StoreV2(config.db_path) as store:
        assert store.get_file(audio_path).backfill_complete == 1
        chunks = store.get_neighbor_chunks(audio_path, 0)
        assert [(c.loc_start, c.loc_end) for c in chunks] == [(0.0, 30.0), (25.0, 55.0)]


def test_watch_streaming_audio_progress_across_silence_and_sound(tmp_path, monkeypatch):
    sr = 16000
    pcm = np.repeat(np.r_[np.zeros(80), np.linspace(0.1, 0.5, 50)].astype(np.float32), sr)

    def index_fixture(config, *, bounded):
        path = config.roots[0] / "clip.wav"
        path.write_bytes(b"same synthetic clip in both indexes")
        embedder = _FakePhaseEmbedder()
        clock = _WatchClock()
        opens = []
        waveforms = []

        def decode(source, *, start_sample=0):
            assert source == path
            decoded = [start_sample, 0]
            opens.append(decoded)
            for offset in range(start_sample, len(pcm), sr):
                block = pcm[offset:offset + sr]
                decoded[1] += len(block)
                clock.now += 1
                yield block

        def embed_audio(windows, **kwargs):
            waveforms.extend(window.copy() for window in windows)
            if bounded:
                clock.now += 33  # End the slice immediately after each audible forward.
            return _FakePhaseEmbedder.embed_audio(embedder, windows, **kwargs)

        monkeypatch.setattr(media_v2, "decode_audio_pcm16k", decode)
        monkeypatch.setattr(embedder, "embed_audio", embed_audio)
        paused_after_audio = False
        for step in range(8 if bounded else 1):
            stats = _run(config, embedder, clock_fn=clock.monotonic, telemetry_fn=dict)
            assert stats.files_quarantined == 0 and not stats.held
            with StoreV2(config.db_path) as store:
                file = store.get_file(path)
                if bounded and step == 0:
                    assert stats.timed_out_slice and not embedder.audio_calls
                if bounded and step == 1:
                    assert opens[1][0] > 0, "the second slice replayed the silent prefix from sample zero"
                if bounded and len(waveforms) == 1:
                    assert stats.timed_out_slice and file is not None and not file.backfill_complete
                    rows = store.get_neighbor_chunks(path, 0)
                    assert [(r.loc_start, r.loc_end) for r in rows] == [(75.0, 105.0)]
                    paused_after_audio = True
                if file is not None and file.backfill_complete:
                    rows = store._conn.execute(
                        "SELECT chunk_index, loc_start, loc_end, sets_scale, chunks.chunk_key, embedding "
                        "FROM chunks JOIN vectors USING (chunk_key) WHERE file_id = ? ORDER BY chunk_index",
                        (file.id,),
                    ).fetchall()
                    assert store._conn.execute("SELECT count(*) FROM vectors").fetchone()[0] == 3
                    break
        else:
            pytest.fail("the streaming audio did not finish in bounded slices")
        if bounded:
            assert paused_after_audio
            assert all(start % (25 * sr) == 0 and samples <= 56 * sr for start, samples in opens)
            assert [start for start, _ in opens] == sorted({start for start, _ in opens})
        assert embedder.audio_calls == [1, 1]  # The three silent windows made no forwards.
        return [tuple(row) for row in rows], waveforms

    bounded_dir = tmp_path / "bounded"
    bounded_dir.mkdir()
    full_dir = tmp_path / "full"
    full_dir.mkdir()
    sliced_rows, sliced_waveforms = index_fixture(
        _watch_config(bounded_dir, first_share_chunks=1, max_minutes=0.55), bounded=True,
    )
    full_rows, full_waveforms = index_fixture(
        _watch_config(full_dir, first_share_chunks=1, max_minutes=0), bounded=False,
    )
    assert sliced_rows == full_rows
    assert [row[:4] for row in sliced_rows] == [(0, 75.0, 105.0, 1), (1, 100.0, 130.0, 0)]
    for sliced, full, window in zip(sliced_waveforms, full_waveforms, media_v2.slice_audio_windows(pcm), strict=True):
        np.testing.assert_array_equal(sliced, full)
        np.testing.assert_array_equal(sliced, window.waveform)
    np.testing.assert_array_equal(sliced_waveforms[0][-5 * sr:], sliced_waveforms[1][:5 * sr])


@pytest.mark.parametrize("at_eof", [False, True])
def test_watch_streaming_audio_resumes_legacy_audible_cursor(tmp_path, monkeypatch, at_eof):
    config = _watch_config(tmp_path, max_minutes=0 if at_eof else 0.05, first_share_chunks=1)
    path = config.roots[0] / "legacy.wav"
    path.write_bytes(b"synthetic fixture")
    sr = 16000
    pcm = np.r_[np.zeros(55 * sr, dtype=np.float32), np.full((25 if at_eof else 26) * sr, 0.2, dtype=np.float32)]
    clock = _WatchClock()
    embedder = _FakePhaseEmbedder()
    starts = []

    def decode(source, *, start_sample=0):
        assert source == path
        starts.append(start_sample)
        for offset in range(start_sample, len(pcm), sr):
            yield pcm[offset:offset + sr]

    def embed_audio(windows, **kwargs):
        if not embedder.audio_calls:
            clock.now += 4
        return _FakePhaseEmbedder.embed_audio(embedder, windows, **kwargs)

    monkeypatch.setattr(media_v2, "decode_audio_pcm16k", decode)
    monkeypatch.setattr(embedder, "embed_audio", embed_audio)
    initial = _run(config, embedder, clock_fn=clock.monotonic, telemetry_fn=dict)
    assert initial.timed_out_slice is not at_eof
    with StoreV2(config.db_path) as store, store._conn:
        file = store.get_file(path)
        assert file.backfill_complete == int(at_eof)
        file.info["watch_cursor"] = {"audio": 1}  # Simulate an old pause before checking EOF.
        store._conn.execute(
            "UPDATE files SET info_json = ?, backfill_complete = 0 WHERE id = ?", (json.dumps(file.info), file.id),
        )

    stats = _run(config, embedder, clock_fn=clock.monotonic, telemetry_fn=dict)
    assert not (stats.held or stats.timed_out_slice or stats.files_quarantined)
    assert starts == [0, 50 * sr] and embedder.audio_calls == ([1] if at_eof else [1, 1])
    with StoreV2(config.db_path) as store:
        assert store.get_file(path).backfill_complete
        expected = [(50.0, 80.0, 1)]
        if not at_eof:
            expected.append((75.0, 81.0, 0))
        assert [(c.loc_start, c.loc_end, c.sets_scale) for c in store.get_neighbor_chunks(path, 0)] == expected


def test_watch_streaming_audio_edit_invalidates_sample_cursor(tmp_path, monkeypatch):
    config = _watch_config(tmp_path, max_minutes=0.05)
    path = config.roots[0] / "edited.wav"
    path.write_bytes(b"original")
    clock = _WatchClock()
    embedder = _FakePhaseEmbedder()
    starts = []

    def decode(source, *, start_sample=0):
        starts.append(start_sample)
        edited = source.read_bytes() != b"original"
        block = np.full(16000, 0.4 if edited else 0.2, dtype=np.float32)
        for _ in range(start_sample // 16000, 4 if edited else 55):
            yield block

    def embed_audio(windows, **kwargs):
        if not embedder.audio_calls:
            clock.now += 4
        return _FakePhaseEmbedder.embed_audio(embedder, windows, **kwargs)

    monkeypatch.setattr(media_v2, "decode_audio_pcm16k", decode)
    monkeypatch.setattr(embedder, "embed_audio", embed_audio)
    assert _run(config, embedder, clock_fn=clock.monotonic, telemetry_fn=dict).timed_out_slice
    with StoreV2(config.db_path) as store:
        file = store.get_file(path)
        assert file.info["watch_cursor"] == {"audio": 1, "audio_sample": 25 * 16000}
        (original,) = store.get_neighbor_chunks(path, 0)
        assert (original.loc_start, original.loc_end) == (0.0, 30.0)

    path.write_bytes(b"edited clip with a new size")
    os.utime(path, (file.mtime + 1, file.mtime + 1))
    stats = _run(config, embedder, clock_fn=clock.monotonic, telemetry_fn=dict)
    assert not (stats.held or stats.timed_out_slice or stats.files_quarantined)
    assert starts == [0, 0] and embedder.audio_calls == [1, 1]
    with StoreV2(config.db_path) as store:
        assert store.get_file(path).backfill_complete
        (edited,) = store.get_neighbor_chunks(path, 0)
        assert (edited.loc_start, edited.loc_end, edited.sets_scale) == (0.0, 4.0, 1)
        assert edited.chunk_key != original.chunk_key and not store.has_vector(original.chunk_key)


@pytest.mark.parametrize("legacy_load,busy_first", [(2.4, False), (0.95, False), (0.95, True)])
def test_watch_uses_real_sample_instead_of_legacy_helper_load_average(tmp_path, monkeypatch, legacy_load, busy_first):
    config = _watch_config(tmp_path)
    (config.roots[0] / "note.md").write_text("This document contains a full sentence for indexing.")
    clock = _WatchClock()
    helper = _FakeHelper()
    ticks = [(0, 0, 0, 0)]
    if busy_first:
        ticks.append((50, 45, 5, 0))
    user, system, idle, nice = ticks[-1]
    samples = iter([*ticks, (user + 10, system + 10, idle + 80, nice)])
    monkeypatch.setattr(_watch_cpu, "_read_host_ticks", lambda: next(samples))
    monkeypatch.setattr(helper, "telemetry", lambda: SystemTelemetry(False, "fair", helper.hold, legacy_load, 8, None))
    helper.hold = True
    stop = _run(config, helper_client=helper, clock_fn=clock.monotonic, sleep_fn=clock.sleep)
    assert stop.held and stop.cpu_busy_fraction is None
    assert not clock.sleeps and not config.db_path.exists()

    helper.hold = False
    stats = _run(config, helper_client=helper, clock_fn=clock.monotonic, sleep_fn=clock.sleep)
    assert not (stats.held or stats.timed_out_slice)
    assert stats.cpu_wait_seconds == (3.0 if busy_first else 0.0)
    assert stats.cpu_busy_fraction == pytest.approx(0.20, abs=0.01)
    assert clock.sleeps == ([0.5, 3.0] if busy_first else [0.5])
    assert stats.chunks_embedded_pass1 == 1


def test_native_telemetry_ocr_and_pdf_html_routes(tmp_path, monkeypatch):
    config = _watch_config(tmp_path, first_share_chunks=2)
    root = config.roots[0].resolve()
    (root / "Screenshot 1.png").write_bytes(b"screenshot")
    (root / "photo.png").write_bytes(b"ordinary photo")
    (root / "report.pdf").write_bytes(b"pdf")
    (root / "dashboard.html").write_text("<h1>Regional weather</h1><p>Mapping the local wind patterns across coastal regions.</p><svg/> <script>ignoredliteral</script>")
    (root / "article.html").write_text("<p>This article contains plain prose without visual elements.</p>")
    helper = _FakeHelper()
    monkeypatch.setattr(watch_v2, "HelperClient", lambda: helper)
    helper.hold = True
    embedder = _FakePhaseEmbedder()
    assert _run(config, embedder).held
    assert not embedder.text_calls and not helper.active

    helper.hold = False
    stats = _run(config, embedder)
    assert not stats.held and stats.files_quarantined == 0
    assert not helper.active
    assert helper.html_calls == ["dashboard.html"]
    assert [p.name for p in helper.ocr_calls] == ["Screenshot 1.png", "page-3.png"]
    assert helper.rendered and all(not p.exists() and not p.parent.exists() for p in helper.rendered)
    with StoreV2(config.db_path) as store:
        chunks = sorted(store.get_neighbor_chunks(root / "report.pdf", 0, window=10), key=lambda c: c.loc_start)
        assert [(c.loc_start, c.loc_end, c.centering_bucket, c.sets_scale) for c in chunks] == [
            (1, 1, "text", 1), (2, 2, "composite_vision", 1), (3, 3, "image", 0),
        ]
        assert [c.metadata.get("text_probe") for c in chunks] == [
            {"label": "en"}, {"label": "vision-text"}, None,
        ]
        assert store.search_fts("scannedliteral")[0][0] == chunks[2].id
        assert store.search_fts("screenshotliteral")
        assert not store.search_fts("ignoredliteral")
        html = store.get_neighbor_chunks(root / "dashboard.html", 0, window=10)
        assert any(c.metadata.get("text_probe") == {"label": "vision-text"} for c in html)


@pytest.mark.parametrize("visual", [False, True])
def test_watch_long_pdf_resumes_within_page_and_keeps_all_text(tmp_path, monkeypatch, visual):
    config = _watch_config(tmp_path, max_minutes=0.05, first_share_chunks=1)
    path = config.roots[0].resolve() / "report.pdf"
    path.write_bytes(b"pdf")
    long = " ".join(f"Survey entry {i} describes rainfall across the coastal provinces." for i in range(300))
    short = "A brief comparison reports rainfall across the coastal provinces over several seasons."

    class Helper(_FakeHelper):
        def pdf_page_count(self, path):
            return 2

        def extract_pdf_page(self, path, page_number):
            return PdfPageInfo(page_number, long if page_number == 1 else short, visual and page_number == 1)

        def render_pdf_page(self, path, page_number, out_dir):
            assert visual and page_number == 1
            return self._render(out_dir, "page-1.png")

    helper = Helper()
    monkeypatch.setattr(watch_v2, "HelperClient", lambda: helper)
    clock = _WatchClock()
    embedder = _FakePhaseEmbedder()
    embed_texts = embedder.embed_texts

    interrupted = False

    def interrupt(texts, **kwargs):
        nonlocal interrupted
        if " > page 1 | text: " in texts[0] and not interrupted:
            interrupted = True
            clock.now += 4
        return embed_texts(texts, **kwargs)

    monkeypatch.setattr(embedder, "embed_texts", interrupt)
    assert _run(config, embedder, clock_fn=clock.monotonic, telemetry_fn=dict).timed_out_slice
    with StoreV2(config.db_path) as store:
        cursor = store.get_file(path).info["watch_cursor"]
        assert (cursor["text"], cursor["pdf_text_page"], cursor["pdf_text_part"]) == (1, 0, 1)
        (first,) = store.get_neighbor_chunks(path, 0)
        assert first.sets_scale == 1

    _run(config, embedder, clock_fn=clock.monotonic, telemetry_fn=dict)
    with StoreV2(config.db_path) as store:
        file = store.get_file(path)
        assert file.backfill_complete == 1 and file.info["watch_cursor"] == {"text": -1, "vision": -1}
        result = store.get_neighbor_chunks(path, 0, window=100)
        assert result[0] == first
        bodies = dict(store._conn.execute("SELECT rowid, body FROM fts"))
        assert all(c.loc_start == c.loc_end and len(bodies[c.id]) <= chunking_v2.MAX_CHARS for c in result)
        page = [c for c in result if c.loc_start == 1]
        composites = [c for c in page if c.centering_bucket == "composite_vision"]
        assert len(composites) == len(helper.rendered) == int(visual)
        ordered = composites + [c for c in page if c.centering_bucket == "text"]
        assert "".join(bodies[c.id] for c in ordered) == long
        following = [c for c in result if c.loc_start == 2]
        assert len(following) == 1 and bodies[following[0].id] == short and following[0].sets_scale == 0
        assert sum(c.sets_scale for c in page) == 1 + int(visual)
    inputs = [prompt for batch in embedder.text_calls for prompt in batch if " > page " in prompt]
    assert len(inputs) == len(set(inputs)) == len(result) - int(visual)


@pytest.mark.parametrize("suffix", ["pdf", "jsonl"])
def test_watch_repairs_legacy_oversized_rows_without_reembedding_small_chunks(tmp_path, monkeypatch, suffix):
    config = _watch_config(tmp_path, max_minutes=0, first_share_chunks=1)
    path = config.roots[0].resolve() / f"report.{suffix}"
    long = " ".join(f"Survey entry {i} describes local rainfall." for i in range(260))
    short = "A brief comparison reports rainfall across the coastal provinces over several seasons."
    if suffix == "pdf":
        path.write_bytes(b"pdf")

        class Helper(_FakeHelper):
            def pdf_page_count(self, path):
                return 2

            def extract_pdf_page(self, path, page_number):
                return PdfPageInfo(page_number, long if page_number == 1 else short, False)

        monkeypatch.setattr(watch_v2, "HelperClient", Helper)
    else:
        path.write_text(json.dumps({"text": long}) + "\n" + json.dumps({"text": short}))

    embedder = _FakePhaseEmbedder()
    with monkeypatch.context() as patch:
        patch.setattr(chunking_v2, "MAX_CHARS", len(long) * 2)
        _run(config, embedder, telemetry_fn=dict)
    with StoreV2(config.db_path) as store:
        before = store.get_neighbor_chunks(path, 0, window=100)
        large, small = before
        size = store._conn.execute("SELECT length(body) FROM fts WHERE rowid=?", (large.id,)).fetchone()[0]
        assert size > chunking_v2.MAX_CHARS and small.chunk_key
        file_id = store.get_file(path).id
    calls_before = len(embedder.text_calls)
    clock = _WatchClock()
    embed_texts = embedder.embed_texts

    def interrupt(texts, **kwargs):
        if "Survey entry" in texts[0]:
            clock.now += 4
        return embed_texts(texts, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(embedder, "embed_texts", interrupt)
        assert _run(dataclasses.replace(config, max_minutes=0.05), embedder,
                    clock_fn=clock.monotonic, telemetry_fn=dict).timed_out_slice
    with StoreV2(config.db_path) as store:
        assert store.get_file(file_id).backfill_complete == 0
        assert store._conn.execute(
            "SELECT 1 FROM watch_replaced_probes WHERE file_id=? AND chunk_key=?", (file_id, small.chunk_key),
        ).fetchone()

    _run(config, embedder, telemetry_fn=dict)
    assert len(embedder.text_calls) > calls_before
    assert all(short not in text for call in embedder.text_calls[calls_before:] for text in call)
    with StoreV2(config.db_path) as store:
        after = store.get_neighbor_chunks(path, 0, window=100)
        assert store.get_file(path).id == file_id
        assert store._conn.execute("SELECT max(length(body)) FROM fts").fetchone()[0] <= chunking_v2.MAX_CHARS
        assert all(c.chunk_key != large.chunk_key for c in after)
        assert after[-1].chunk_key == small.chunk_key and after[-1].metadata == small.metadata
        assert store._conn.execute("SELECT 1 FROM watch_replaced_probes").fetchone() is None
    calls_after = len(embedder.text_calls)
    _run(config, embedder, telemetry_fn=dict)
    assert len(embedder.text_calls) == calls_after


def test_watch_legacy_pdf_text_cursor_revisits_skipped_layout_page(tmp_path, monkeypatch):
    config = _watch_config(tmp_path, max_minutes=0)
    path = config.roots[0].resolve() / "report.pdf"
    path.write_bytes(b"pdf")
    long = " ".join(f"Survey entry {i} describes rainfall across the coastal provinces." for i in range(140))
    short = "A brief comparison reports rainfall across the coastal provinces over several seasons."

    class Helper(_FakeHelper):
        def pdf_page_count(self, path):
            return 2

        def extract_pdf_page(self, path, page_number):
            return PdfPageInfo(page_number, long if page_number == 2 else short, page_number == 2)

    monkeypatch.setattr(watch_v2, "HelperClient", Helper)
    with StoreV2(config.db_path) as store:
        store.ensure_compatible(config.model_id, config.dim)
        st = path.stat()
        directory = store.upsert_directory(path.parent, path.parent.name, scope=config.scope)
        # Old Watch finished the text pass (skipping the layout page) but was
        # stopped before the vision pass; no oversized body exists to detect.
        fid = store.upsert_file(
            dir_id=directory, path=path, dev=st.st_dev, ino=st.st_ino, mtime=st.st_mtime,
            size=st.st_size, kind="pdf", scope=config.scope, backfill_complete=0,
            info={"watch_cursor": {"text": -1}, "watch_helper": True},
        )
        store.replace_file_chunks(fid, [ChunkInput(0, None, "text", loc_start=1, loc_end=1, body=short)])

    _run(config, telemetry_fn=dict)
    with StoreV2(config.db_path) as store:
        assert store.get_file(fid).backfill_complete
        rows = store._conn.execute(
            "SELECT c.centering_bucket, f.body FROM chunks c JOIN fts f ON f.rowid=c.id "
            "WHERE c.file_id=? AND c.loc_start=2 ORDER BY c.chunk_index", (fid,),
        ).fetchall()
        assert all(len(body) <= chunking_v2.MAX_CHARS for _, body in rows)
        assert "".join(body for bucket, body in rows if bucket == "composite_vision") + "".join(
            body for bucket, body in rows if bucket == "text"
        ) == long


def test_video_sidecars_soundtrack_and_resume(tmp_path, monkeypatch):
    config = _watch_config(tmp_path)
    root = config.roots[0].resolve()
    video = root / "clip.mp4"
    video.write_bytes(b"video")
    srt = root / "clip.srt"
    srt.write_text("1\n00:00:00,500 --> 00:00:02,000\nThe subtitle contains important discussion points.\n")
    (root / "clip.vtt").write_text("WEBVTT\n\n00:02.000 --> 00:03.000\nThe timestamp marks the outro.\n")
    silent_video = root / "silent.mp4"
    silent_video.write_bytes(b"silent video")
    (root / "silent.srt").write_text("1\n00:00:00,000 --> 00:00:02,000\nCloud subtitle must stay unindexed.\n")
    monkeypatch.setattr(fs_guards, "is_dataless", lambda p: Path(p).name == "silent.srt")
    # Embed the sampled frame, then hold before soundtrack processing.
    helper = _FakeHelper()
    embedder = _FakePhaseEmbedder()
    original_images = embedder.embed_images

    def finish_frame(*args, **kwargs):
        helper.hold = True
        return original_images(*args, **kwargs)

    monkeypatch.setattr(embedder, "embed_images", finish_frame)
    monkeypatch.setattr(media_v2, "sample_video_frames", lambda p: [
        media_v2.VideoShotSegment(np.zeros((8, 8), dtype=np.uint8), 0.0, 3.0, 0),
    ])
    decoded = []

    def decode(path, *, start_sample=0):
        assert start_sample == 0
        decoded.append(path)
        yield np.full(3 * 16000, 0.2, dtype=np.float32)

    monkeypatch.setattr(media_v2, "decode_audio_pcm16k", decode)
    monkeypatch.setattr(watch_v2, "has_audio_stream", lambda p: p == video)
    assert _run(config, embedder, helper_client=helper).held
    assert not decoded
    with StoreV2(config.db_path) as store:
        assert store.get_file(video).backfill_complete == 0
        assert store.search_fts("discussion")

    monkeypatch.setattr(embedder, "embed_images", original_images)
    helper.hold = False
    stats = _run(config, embedder, helper_client=helper)
    assert stats.files_quarantined == 0
    assert decoded == [video] and len(embedder.image_calls) == 2
    with StoreV2(config.db_path) as store:
        assert store.get_file(video).kind == "video" and store.get_file(video).backfill_complete == 1
        assert store.get_file(silent_video).backfill_complete == 1
        assert not store.search_fts("unindexed")
        chunks = store.get_neighbor_chunks(video, 0, window=10)
        assert {(c.centering_bucket, c.loc_start, c.loc_end) for c in chunks} == {
            ("text", 0.5, 2.0), ("text", 2.0, 3.0), ("video", 0.0, 3.0), ("audio", 0.0, 3.0),
        }
        assert next(c for c in chunks if c.centering_bucket == "audio").metadata == {
            "audio_probe": {"primary_language": "en"},
        }
    srt.unlink()
    _run(config, embedder, helper_client=helper)
    with StoreV2(config.db_path) as store:
        assert not store.search_fts("discussion")
        assert store.search_fts("outro") and len(embedder.image_calls) == 2
        chunks = store.get_neighbor_chunks(video, 0, window=10)
        assert next(c for c in chunks if c.centering_bucket == "audio").metadata["audio_probe"] == {
            "primary_language": "en",
        }


@pytest.mark.parametrize("seconds", [30, 55, 60])
def test_streamed_audio_windows_match_media_slicer(seconds):
    sr = 16000
    pcm = np.full(seconds * sr, 0.2, dtype=np.float32)
    if seconds > 30:
        pcm[:30 * sr] = 0  # A silent first window must not shift the later timestamps.
    blocks = (pcm[offset:offset + sr] for offset in range(0, len(pcm), sr))
    observed = [window for _, window in watch_v2._iter_audio_windows(blocks) if window is not None]
    expected = media_v2.slice_audio_windows(pcm)
    assert [(w.loc_start, w.loc_end) for w in observed] == [(w.loc_start, w.loc_end) for w in expected]
    for actual, reference in zip(observed, expected, strict=True):
        np.testing.assert_array_equal(actual.waveform, reference.waveform)


def test_pdf_artifacts_cleaned_and_source_quarantined_on_ocr_error(tmp_path, monkeypatch):
    config = _watch_config(tmp_path)
    path = config.roots[0].resolve() / "report.pdf"
    path.write_bytes(b"pdf")
    helper = _FakeHelper()

    def failed_ocr(png):
        assert png.is_file()
        raise RuntimeError("Vision could not read the raster")

    monkeypatch.setattr(helper, "ocr_image", failed_ocr)
    assert _run(config, helper_client=helper).files_quarantined == 1
    assert helper.rendered and all(not p.exists() and not p.parent.exists() for p in helper.rendered)
    assert not helper.active
    assert fs_guards.ExtractionQuarantine(config.state_dir).is_quarantined(path)


def test_helper_added_later_updates_screenshot_fts_without_reembedding(tmp_path):
    config = _watch_config(tmp_path)
    screenshot = config.roots[0].resolve() / "Screenshot.png"
    screenshot.write_bytes(b"screenshot")
    embedder = _FakePhaseEmbedder()
    _run(config, embedder)
    with StoreV2(config.db_path) as store:
        assert store.get_file(screenshot).backfill_complete == 1
        assert not store.search_fts("screenshotliteral")
    _run(config, embedder, helper_client=_FakeHelper())
    assert len(embedder.image_calls) == 1
    with StoreV2(config.db_path) as store:
        assert store.search_fts("screenshotliteral")


def test_watch_checks_parity_before_embedding_not_discovery(tmp_path, monkeypatch):
    config = _watch_config(tmp_path)
    empty = _FakePhaseEmbedder()
    assert _run(config, empty, telemetry_fn=dict).roots_complete == 1
    assert not empty.phases
    with StoreV2(config.db_path) as store:
        assert "golden_parity" not in store.get_meta()

    note = config.roots[0] / "note.md"
    note.write_text("A sufficient number of words for a meaningful searchable chunk.")
    _run(config, telemetry_fn=dict)
    with StoreV2(config.db_path) as store:
        golden = json.loads(store.get_meta()["golden_parity"])
        assert golden["model_id"] == config.model_id
        chunks_before = store.get_neighbor_chunks(note, 0)
    note.write_text("A greatly changed note that should never be embedded with a mismatched model.")
    embedder = _FakePhaseEmbedder()
    original_vec = embedder._vec
    monkeypatch.setattr(embedder, "_vec", lambda text: -original_vec(text))
    with pytest.raises(ValueError, match="Reindex required"):
        _run(config, embedder, telemetry_fn=dict)
    assert embedder.text_calls == [[watch_v2._GOLDEN_TEXT]] and embedder.unload_count >= 1
    with StoreV2(config.db_path) as store:
        assert store.get_neighbor_chunks(note, 0) == chunks_before


def test_folder_gist_identities_are_reserved_and_unique(tmp_path):
    config = _watch_config(tmp_path)
    root = config.roots[0].resolve()
    dirs = [root / "one", root / "two"]
    for directory in dirs:
        directory.mkdir()
        for i in range(4):
            (directory / f"photo-{i}.png").write_bytes(f"{directory.name}:{i}".encode())
    _run(config, telemetry_fn=dict)
    with StoreV2(config.db_path) as store:
        gists = [store.get_file(d / ".folder_gist") for d in dirs]
        assert all(g.kind == "folder" and g.ino < 0 for g in gists)
        assert len({(g.dev, g.ino) for g in gists}) == 2
        assert store.reconcile_move(0, 0, root / "not-a-gist.png", gists[0].dir_id) is None
        # Existing synthetic rows get migrated before normal inode reconciliation.
        store._conn.execute("UPDATE files SET dev=0, ino=0 WHERE kind='folder'")
        store._conn.commit()
        (dirs[0] / "photo-0.png").rename(dirs[0] / "new-name.png")
        scan = scan_and_reconcile(store, [root])
        assert scan.files_moved == 1
        assert [store.get_file(g.id).ino for g in gists] == [g.ino for g in gists]


def test_cli_watch_parser_and_dry_run(tmp_path, capsys):
    parser = build_parser()
    args = parser.parse_args(
        [
            "watch",
            str(tmp_path),
            "--scope",
            "code",
            "--max-minutes",
            "5",
            "--on-battery",
            "--dry-run",
            "--json",
        ]
    )
    assert args.command == "watch"
    assert args.scope == "code"
    assert args.max_minutes == 5.0
    assert args.on_battery is True
    assert args.dry_run is True

    (tmp_path / "note.md").write_text("Hello world from dry run test.")
    db_path = tmp_path / "never_created.db"
    rc = main(["watch", str(tmp_path), "--db", str(db_path), "--dry-run", "--json"])
    assert rc == 0
    assert not db_path.exists()
    out = json.loads(capsys.readouterr().out)
    assert out["dry_run"] is True
    assert out["files_discovered"] == 1


def test_timed_discovery_resumes_and_gives_other_roots_a_turn(tmp_path, monkeypatch, capsys):
    from evsearch import cli
    from evsearch.mcp_server import EvsearchMCPServer

    a, b = tmp_path / "busy", tmp_path / "out-of-documents"
    a.mkdir()
    b.mkdir()
    for i in range(40):
        (a / f"note-{i}.txt").write_text(f"First root catalogue number {i} explains a local history.")
    note = b / "atlas.md"
    note.write_text("\n\n".join(
        f"# Route {i}\nThe cartographer surveyed the foreshore along a remote volcanic island {i}."
        for i in range(5)
    ))
    photo = b / "hill.png"
    photo.write_bytes(b"image fixture")
    audio = b / "field.wav"
    audio.write_bytes(b"audio fixture")
    config = WatchConfig(
        (a, b), db_path=tmp_path / "index.db", state_dir=tmp_path / "state",
        max_minutes=0.05, first_share_chunks=1, dim=32,
    )
    document_calls = []
    clock = _WatchClock()

    class TimedEmbedder(_FakePhaseEmbedder):
        def embed_texts(self, texts, **kwargs):
            if texts[0].startswith("title:"):
                clock.now += 0.6
                document_calls.extend(texts)
            return super().embed_texts(texts, **kwargs)

        def embed_images(self, images, **kwargs):
            clock.now += 0.4
            return super().embed_images(images, **kwargs)

        def embed_audio(self, waveforms, **kwargs):
            clock.now += 0.4
            return super().embed_audio(waveforms, **kwargs)

    def run():
        return _run(config, TimedEmbedder(), clock_fn=clock.monotonic, telemetry_fn=dict,
                    audio_decoder=lambda _: np.full(16000, 0.2, dtype=np.float32))

    first = run()
    # Each root fills a whole window of files (both are small enough to discover at once), and a
    # timed slice gives each root a share, so the second root gets its turn in the first slice.
    assert first.timed_out_slice and first.roots_partial == 0
    with StoreV2(config.db_path) as store:
        assert 0 < sum(store.get_file(a / f"note-{i}.txt") is not None for i in range(40)) < 40
        assert store.get_file(note) is not None
    second = run()
    assert second.timed_out_slice
    with StoreV2(config.db_path) as store:
        assert store.search_fts("foreshore")
        assert store.get_file(photo) and store.get_file(audio)
        assert len(store.get_neighbor_chunks(note, 0)) == 1  # opening share before tails
    monkeypatch.setattr(cli, "EmbeddingEngine", lambda **_: _FakePhaseEmbedder())
    assert main(["search", "--v2", "--db", str(config.db_path), "foreshore", "--top-k", "25", "--json"]) == 0
    hits = json.loads(capsys.readouterr().out)["hits"]
    assert any(hit["file_path"] == str(note) and hit["scope"] == "personal" for hit in hits)
    server = EvsearchMCPServer(db_path=config.db_path, embed_fn=lambda s: TimedEmbedder()._vec(s))
    try:
        hits = server._run_search({"query": "foreshore", "top_k": 25})["hits"]
        assert any(hit["file_path"] == str(note) and hit["scope"] == "personal" for hit in hits)
    finally:
        server.close()

    for _ in range(30):
        stats = run()
        if not stats.roots_partial and not stats.discovery_queue_depth:
            break
    else:
        pytest.fail("never drained the discovery and embedding queues")
    with StoreV2(config.db_path) as store:
        assert store.stats()["files"] == 43
        assert [row.sets_scale for row in store.get_neighbor_chunks(note, 0, window=10)] == [1, 0, 0, 0, 0]
    assert len(document_calls) == len(set(document_calls))


def test_interrupted_generation_never_prunes_unseen_or_unreadable_paths(tmp_path, monkeypatch):
    from dataclasses import replace
    from evsearch import _watch_discovery

    cfg = _watch_config(tmp_path, max_minutes=0)
    root = cfg.roots[0]
    inaccessible = root / "inaccessible"
    inaccessible.mkdir()
    original, deleted, denied = root / "before.txt", root / "erase.txt", inaccessible / "keep.txt"
    for i, path in enumerate((original, deleted, denied)):
        path.write_text(f"Searchable field notes cover the measurements from the baseline study {i}.")
    _run(cfg, telemetry_fn=dict)
    with StoreV2(cfg.db_path) as store:
        original_id = store.get_file(original).id
        [moved_chunk] = store.get_neighbor_chunks(original, 0)
    moved = root / "renamed.txt"
    original.rename(moved)
    deleted.unlink()
    denied.unlink()  # Watch cannot know whether this is gone while the directory is denied.
    for i in range(12):
        (root / f"ignored-{i}.blob").touch()
    clock = _WatchClock()
    read_page = _watch_discovery.read_page

    def paced_page(path, *args):
        if path == inaccessible:
            raise PermissionError("fixture")
        clock.now += 1
        return read_page(path, *args)

    monkeypatch.setattr(_watch_discovery, "_ENTRIES_PER_STEP", 1)
    monkeypatch.setattr(_watch_discovery, "read_page", paced_page)
    partial = _run(replace(cfg, max_minutes=0.05), telemetry_fn=dict, clock_fn=clock.monotonic)
    assert partial.timed_out_slice and partial.roots_partial == 1 and partial.files_deleted == 0
    with StoreV2(cfg.db_path) as store:
        assert store.get_file(deleted) and store.get_file(denied)
    finished = _run(cfg, telemetry_fn=dict)
    # Directory order decides which run meets the denied folder first (APFS sorts names;
    # ext4 hashes them), and Watch counts it once and keeps it unavailable afterwards.
    unreadable = partial.discovery_skips.get("unreadable", 0) + finished.discovery_skips.get("unreadable", 0)
    assert finished.roots_partial == 1 and unreadable == 1
    assert finished.files_deleted == 1 and finished.chunks_embedded_pass1 == 0
    with StoreV2(cfg.db_path) as store:
        assert store.get_file(denied) and not store.get_file(deleted)
        assert store.get_file(moved).id == original_id
        assert store.get_neighbor_chunks(moved, 0)[0].id == moved_chunk.id


def test_preview_matches_watch_eligibility_without_writing_user_db_or_state(tmp_path, monkeypatch, capsys):
    root = tmp_path / "root"
    root.mkdir()
    db = root / "active.md"
    state = root / "state"
    state.mkdir()
    (state / "private.md").write_text("State journal words do not enter search.")
    (root / "public.md").write_text("Visible notes describe a cartographic field survey.")
    (root / ".env.local").write_text("private env information")
    (root / "cloud.ts").write_text("private cloud information")
    (root / "link.md").symlink_to(root / "public.md")
    private = root / "do-not-read"
    private.mkdir()
    (private / ".noindex").touch()
    (private / "hidden.md").write_text("private marked content")
    db.write_bytes(b"configured database is not even opened by preview")
    state_snapshot = tuple(state.iterdir())
    real_dataless = fs_guards.is_dataless
    monkeypatch.setattr(fs_guards, "is_dataless", lambda p: Path(p).name == "cloud.ts" or real_dataless(p))
    opened = []
    real_open = Path.open

    def guarded_open(path, *args, **kwargs):
        opened.append(path)
        assert path.name not in {"private.md", ".env.local", "cloud.ts", "link.md", "hidden.md"}
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)
    with monkeypatch.context() as preview:
        preview.setattr(watch_v2, "_MLXPhaseEmbedder", lambda *args: pytest.fail("preview instantiated an embedder"))
        assert main(["watch", str(root), "--db", str(db), "--state-dir", str(state), "--dry-run", "--json"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert db not in opened
    assert db.read_bytes() == b"configured database is not even opened by preview"
    assert tuple(state.iterdir()) == state_snapshot
    assert summary["files_discovered"] == summary["discovery_queue_depth"] == 1
    db.unlink()
    cfg = WatchConfig((root,), db_path=db, state_dir=state, dim=32)
    stats = _run(cfg, telemetry_fn=dict)
    assert stats.files_scanned == 1
    assert stats.discovery_skips["dataless"] == summary["discovery_skips"]["dataless"] == 1
    for reason in ("noindex", "path_rule", "symlink"):
        assert stats.discovery_skips[reason] == summary["discovery_skips"][reason]
    with StoreV2(db) as store:
        assert store._conn.execute("SELECT path FROM files").fetchall() == [(str(root / "public.md"),)]
        assert not store.search_fts("private")


def test_failed_checkpoint_remains_queued_and_does_not_repeat_inference(tmp_path, monkeypatch):
    from evsearch._watch_state import WatchState

    config = _watch_config(tmp_path)
    path = config.roots[0] / "note.md"
    path.write_text("The seasonal ice melted when the ground temperature reached freezing.")
    embedder = _FakePhaseEmbedder()

    def fail(*args):
        raise RuntimeError("fixture: transaction failed before occurrence insert")

    with monkeypatch.context() as fault:
        fault.setattr(StoreV2, "_insert_file_chunks", fail)
        with pytest.raises(RuntimeError, match="transaction failed"):
            _run(config, embedder, telemetry_fn=dict)

    with StoreV2(config.db_path) as store:
        assert store.get_file(path) is None
        state = WatchState(store)
        assert state.file_count(state.begin(str(path.parent), "personal")) == 1
    stats = _run(config, embedder, telemetry_fn=dict)
    assert stats.chunks_embedded_pass1 == 0 and stats.chunks_reused_dedup == 1
    with StoreV2(config.db_path) as store:
        assert store.get_file(path).backfill_complete
        assert len(store.get_neighbor_chunks(path, 0)) == 1


def test_default_personal_walk_does_not_publish_file_from_code_scope(tmp_path):
    from dataclasses import replace

    config = _watch_config(tmp_path, scope="code")
    before = config.roots[0] / "note.md"
    before.write_text("Implementation details document the expected method calling convention.")
    _run(config, telemetry_fn=dict)
    after = before.with_stem("moved")
    before.rename(after)
    stats = _run(replace(config, scope="personal"), telemetry_fn=dict)
    assert not stats.chunks_embedded_pass1
    with StoreV2(config.db_path) as store:
        assert store.get_file(after) is None and store.get_file(before).scope == "code"
    _run(config, telemetry_fn=dict)
    with StoreV2(config.db_path) as store:
        assert store.get_file(before) is None and store.get_file(after).scope == "code"


def test_native_backend_unavailable_defers_timed_walk_but_uncapped_can_enumerate(tmp_path, monkeypatch):
    import errno
    from dataclasses import replace
    from evsearch import _watch_discovery

    config = _watch_config(tmp_path)
    (config.roots[0] / "plain.txt").write_text("A document on an explicitly selected local filesystem.")

    def unsupported(*args):
        raise OSError(errno.ENOTSUP, "fixture")

    monkeypatch.setattr(_watch_discovery, "read_page", unsupported)
    timed = watch_v2.preview_watch(config)
    assert timed.roots_partial == 1 and timed.discovery_skips == {"unsupported_filesystem": 1}
    assert timed.files_scanned == 0
    uncapped = _run(replace(config, max_minutes=0), telemetry_fn=dict)
    assert uncapped.roots_complete == 1 and uncapped.chunks_embedded_pass1 == 1


def test_preview_reports_partial_skipped_and_no_argument_root_without_setup(tmp_path, monkeypatch, capsys):
    from evsearch import _watch_discovery

    home = tmp_path / "home"
    home.mkdir()
    docs = home / "Documents"
    docs.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    # On Windows the default root is the Documents known folder, not ~/Documents.
    monkeypatch.setattr(windows_platform, "documents_dir", lambda: docs)
    for i in range(40):
        (docs / f"unsupported-{i}.bin").touch()
    cfg_db = tmp_path / "not-written.db"
    cfg_state = tmp_path / "not-created"
    args = ["watch", "--db", str(cfg_db), "--state-dir", str(cfg_state), "--dry-run", "--json"]
    assert main(args) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["roots"] == [str(docs)] and summary["roots_complete"] == 1
    clock = _WatchClock()
    read_page = _watch_discovery.read_page
    preview = watch_v2.preview_watch

    def slow_page(*args):
        clock.now += 1
        return read_page(*args)

    with monkeypatch.context() as slow:
        slow.setattr(_watch_discovery, "read_page", slow_page)
        slow.setattr(watch_v2, "preview_watch", lambda cfg: preview(cfg, clock_fn=clock.monotonic))
        assert main(args + ["--max-minutes", "0.01"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["roots_partial"] == 1 and summary["timed_out_slice"]
    assert summary["roots_complete"] == summary["files_discovered"] == 0

    (docs / ".noindex").touch()
    assert main(args) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["roots_skipped"] == 1 and summary["discovery_skips"] == {"noindex": 1}
    assert not cfg_db.exists() and not cfg_state.exists()


@pytest.mark.parametrize("as_json", [False, True])
def test_cli_watch_reports_cpu_deferral(tmp_path, monkeypatch, capsys, as_json):
    def fake_slice(config, *, on_cpu_wait=None, should_stop=None):
        if on_cpu_wait is not None:
            on_cpu_wait()
        return watch_v2.WatchStats(timed_out_slice=True, cpu_wait_timed_out=True, cpu_wait_seconds=4.5)

    monkeypatch.setattr(watch_v2, "run_watch_slice", fake_slice)
    argv = ["watch", str(tmp_path), "--db", str(tmp_path / "index.db")]
    assert main(argv + (["--json"] if as_json else [])) == 0
    captured = capsys.readouterr()
    if as_json:
        result = json.loads(captured.out)
        assert result["timed_out_slice"] and result["cpu_wait_timed_out"]
        assert result["cpu_wait_seconds"] == 4.5
        assert not captured.err
    else:
        assert "computer is busy" in captured.err
        assert "deferred: the computer stayed busy" in captured.out


def test_watch_reuses_active_phase_across_consecutive_same_phase_batches(tmp_path):
    root_a, root_b = tmp_path / "root_a", tmp_path / "root_b"
    root_a.mkdir()
    root_b.mkdir()
    for root in (root_a, root_b):
        for i in range(12):
            (root / f"note-{i:02d}.md").write_text(
                f"Document {root.name} item {i} records reproducible observations across batches."
            )

    embedder = _FakePhaseEmbedder(dim=32)
    stats = run_watch_slice(
        WatchConfig(
            roots=(root_a, root_b),
            db_path=tmp_path / "reuse.db",
            state_dir=tmp_path / "state",
            dim=32,
        ),
        embedder=embedder,
        telemetry_fn=dict,
    )
    assert stats.roots_complete == 2
    assert stats.chunks_embedded_pass1 == 24
    assert stats.phase_order == ["text"]
    assert [phase for phase, _, _ in stats.mlx_caps_applied] == ["text"]
    assert embedder.unload_count == 1


def test_embedding_engine_caches_fast_tokenizer_and_processor_across_internal_reloads(monkeypatch, tmp_path):
    pytest.importorskip("mlx_vlm", reason="MLX backend test")
    from types import SimpleNamespace
    import mlx.core as mx
    from mlx_vlm import embedding_loader, utils as mlx_utils
    from evsearch import engine as engine_mod

    snap = tmp_path / "snapshot"
    snap.mkdir()
    tok_calls = 0
    proc_calls = 0
    fake_tok = SimpleNamespace(name="tok")

    class _FakeProc:
        def __init__(self, tok):
            self.tokenizer = tok

    def fake_load_tok(path):
        nonlocal tok_calls
        tok_calls += 1
        return fake_tok

    def fake_load_proc(path, tok):
        nonlocal proc_calls
        proc_calls += 1
        return _FakeProc(tok)

    monkeypatch.setattr(engine_mod, "resolve_local_model_path", lambda _id: snap)
    monkeypatch.setattr(engine_mod, "_patch_embedding_gemma2_processor", lambda: None)
    monkeypatch.setattr(engine_mod, "_load_fast_tokenizer", fake_load_tok)
    monkeypatch.setattr(engine_mod, "_load_fast_processor", fake_load_proc)
    monkeypatch.setattr(mlx_utils, "load_config", lambda _p: {"vision_config": {}, "audio_config": {}})
    monkeypatch.setattr(
        embedding_loader,
        "load_embedding_model",
        lambda _p, config=None, lazy=False: SimpleNamespace(),
    )
    monkeypatch.setattr(engine_mod.EmbeddingEngine, "_install_audio_probe_tap", lambda self, m: None)
    monkeypatch.setattr(engine_mod.EmbeddingEngine, "_install_text_probe_tap", lambda self, m: None)
    monkeypatch.setattr(mx, "clear_cache", lambda: None)

    eng = engine_mod.EmbeddingEngine(mode=None, auto_upgrade=False)
    eng.load("text")
    eng.load("vision", force_reload=True)
    eng.load("text", force_reload=True)
    eng.load("audio", force_reload=True)
    assert tok_calls == 1
    assert proc_calls == 1
    assert eng._tokenizer is fake_tok
    assert eng._processor is not None

    eng.unload()
    assert eng._tokenizer is None
    assert eng._processor is None
    assert eng._model_path is None


def test_watch_unloads_active_tower_on_phase_switch_and_before_review(tmp_path, monkeypatch):
    from evsearch import _watch_reconcile

    cfg = _watch_config(tmp_path, max_minutes=0)
    root = cfg.roots[0]
    (root / "note.md").write_text("Observation log records field notes across multiple stations.")
    (root / "pic.png").write_bytes(b"png fixture")

    events: list[tuple[str, str]] = []

    class _TrackingEmbedder(_FakePhaseEmbedder):
        def embed_texts(self, texts, *, dim: int, task: str = "Document"):
            events.append(("text", str(len(texts))))
            return super().embed_texts(texts, dim=dim, task=task)

        def embed_images(self, images, *, texts=None, dim: int = 256, max_soft_tokens=None):
            events.append(("vision", str(len(images))))
            return super().embed_images(images, texts=texts, dim=dim, max_soft_tokens=max_soft_tokens)

        def unload(self) -> None:
            events.append(("unload", "phase"))
            super().unload()

    real_review = _watch_reconcile.review_files

    def spy_review(*args, **kwargs):
        events.append(("review", "root"))
        return real_review(*args, **kwargs)

    monkeypatch.setattr(_watch_reconcile, "review_files", spy_review)
    embedder = _TrackingEmbedder(dim=32)
    stats = _run(cfg, embedder=embedder, telemetry_fn=dict)
    assert stats.roots_complete == 1
    assert ("unload", "phase") in events
    first_vision = events.index(("vision", "1"))
    review_idx = events.index(("review", "root"))
    assert ("unload", "phase") in events[:first_vision]
    assert ("unload", "phase") in events[first_vision:review_idx]


def test_watch_phase_order_records_text_after_pass2_vision(tmp_path, monkeypatch):
    from dataclasses import replace

    cfg = _watch_config(tmp_path, max_minutes=0.05, first_share_chunks=1)
    root = cfg.roots[0]
    root3 = tmp_path / "root3"
    extra = tmp_path / "extra"
    root3.mkdir()
    extra.mkdir()
    (extra / "fresh.md").write_text("Fresh pass-one opening note in third root.")
    (root / "a.png").write_bytes(b"img-a")
    (root / "b.png").write_bytes(b"img-b")
    (root3 / "c.png").write_bytes(b"img-c")
    (root3 / "d.png").write_bytes(b"img-d")
    doc_a = root / "a.md"
    doc_a.write_text("# S1\n" + ("alpha " * 30) + "\n\n![a](a.png)\n\n![b](b.png)")
    doc_b = root3 / "b.md"
    doc_b.write_text("# S2\n" + ("beta " * 30) + "\n\n![c](c.png)\n\n![d](d.png)")
    cfg = WatchConfig(
        roots=(root, root3, extra), db_path=cfg.db_path, state_dir=cfg.state_dir,
        max_minutes=0.05, first_share_chunks=1, dim=32,
    )

    clock = _WatchClock()
    embedder = _FakePhaseEmbedder(dim=32)
    orig_embed_images = embedder.embed_images
    vision_calls = 0

    def timeout_before_third_root(images, **kwargs):
        nonlocal vision_calls
        vision_calls += 1
        # root has 3 vision opening items (a.png, b.png, doc_a[0]); root3 has 3 (c.png, d.png, doc_b[0]).
        if vision_calls == 6:
            clock.now += 4.0
        return orig_embed_images(images, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(embedder, "embed_images", timeout_before_third_root)
        first = _run(cfg, embedder=embedder, clock_fn=clock.monotonic, telemetry_fn=dict)
    assert first.timed_out_slice and first.phase_order == ["text", "vision", "text", "vision"]

    # Slice 2 starts rotated to root3 or extra, finishes extra (pass-1 text), then runs
    # pass-2 vision tail on one root while editing the other root's doc_b in-place so doc_b
    # promotes back to opening for pass-1 text.
    bumped = False

    def bump_other_doc(images, **kwargs):
        nonlocal bumped
        if not bumped:
            bumped = True
            doc_b.write_text("Updated plain text enters pass-one text after pass-two vision.")
            doc_a.write_text("Updated plain text enters pass-one text after pass-two vision.")
        return orig_embed_images(images, **kwargs)

    monkeypatch.setattr(embedder, "embed_images", bump_other_doc)
    second = _run(replace(cfg, max_minutes=0), embedder=embedder, telemetry_fn=dict)
    assert bumped and second.roots_complete == 3
    assert second.phase_order == ["text", "text"]


def test_text_probe_tap_evaluates_long_sequences_early_when_checkpointing(monkeypatch):
    pytest.importorskip("mlx_vlm", reason="MLX backend test")
    import mlx.core as mx
    from evsearch import engine as engine_mod
    from evsearch.text_probe import TEXT_TAP_LAYER

    class _DummyLayer:
        def __call__(self, x, mask, position_ids, per_layer_input=None):
            return x

    hidden = mx.ones((1, 520, 512), dtype=mx.float32) * 0.05
    body_mask = np.zeros((1, 520), dtype=bool)
    body_mask[0, 10:110] = True

    eval_calls: list[int] = []
    real_eval = mx.eval

    def spy_eval(*args):
        eval_calls.append(len(args))
        return real_eval(*args)

    results = {}
    for checkpoint in (False, True):
        layers = [_DummyLayer() for _ in range(TEXT_TAP_LAYER + 1)]
        model = SimpleNamespace(language_model=SimpleNamespace(layers=layers))
        eng = engine_mod.EmbeddingEngine(mode=None, auto_upgrade=False, checkpoint_text_layers=checkpoint)
        eng._text_probe_capture_buffer = []
        eng._pending_text_body_masks = [body_mask[0]]
        eng._pending_text_empty_flags = [False]
        eng._install_text_probe_tap(model)
        eval_calls.clear()
        with monkeypatch.context() as mp:
            mp.setattr(mx, "eval", spy_eval)
            model.language_model.layers[TEXT_TAP_LAYER](hidden, None, None)
        assert len(eng._text_probe_capture_buffer) == 1
        _lid, _role, lp, rp, tok_cnt = eng._text_probe_capture_buffer[0]
        assert tok_cnt == 100 and lp is not None
        expected_evals = int(lp is not None) + int(rp is not None)
        if checkpoint:
            assert eval_calls == [expected_evals]
        else:
            assert eval_calls == []
        results[checkpoint] = (np.asarray(lp), np.asarray(rp) if rp is not None else None)

    assert np.array_equal(results[True][0], results[False][0])
    if results[True][1] is not None:
        assert np.array_equal(results[True][1], results[False][1])


@pytest.mark.skipif(sys.platform != "darwin", reason="Watch iWork support uses macOS")
def test_watch_preview_and_index_accept_verified_keynote_but_not_keys(tmp_path, monkeypatch):
    import zipfile

    config = _watch_config(tmp_path, max_minutes=0)
    root = config.roots[0].resolve()
    presentation = root / "March Slides.KEY"
    with zipfile.ZipFile(presentation, "w") as archive:
        archive.writestr("index.apxl", '<key:presentation xmlns:key="http://developer.apple.com/namespaces/keynote2"/>')
    secret = root / "private.key"
    secret.write_text("-----BEGIN PRIVATE KEY-----\nsecretmarker\n-----END PRIVATE KEY-----")
    package = root / "Backup.key"
    package.mkdir()
    (package / "inside.txt").write_text("Package content must stay excluded from Watch.")
    alias = root / "Alias.key"
    alias.symlink_to(presentation)

    imported = []

    def extract(path, *, timeout):
        imported.append((path, timeout))
        return "The presentation examines the distribution of coastal sediment in spring."

    monkeypatch.setattr(_iwork, "extract_text", extract)
    preview = watch_v2.preview_watch(config)
    assert preview.files_scanned == 1 and not imported and not config.db_path.exists()
    assert preview.discovery_skips["path_rule"] == preview.discovery_skips["symlink"] == 1
    embedder = _FakePhaseEmbedder()
    stats = _run(config, embedder, telemetry_fn=dict)
    assert stats.files_scanned == 1 and stats.files_quarantined == 0
    assert imported == [(presentation, 10.0)]
    assert any("March Slides.KEY | text:" in text for batch in embedder.text_calls for text in batch)
    assert not embedder.image_calls and not embedder.audio_calls
    with StoreV2(config.db_path) as store:
        assert store.get_file(presentation).kind == "doc"
        assert store.get_file(secret) is None and store.get_file(alias) is None
        assert store.get_file(package / "inside.txt") is None
        assert store.search_fts("coastal sediment") and not store.search_fts("secretmarker")


def test_watch_include_apps_indexes_bundles_and_opt_out_removes_them(tmp_path):
    config = _watch_config(tmp_path, max_minutes=0, include=("apps",))
    root = config.roots[0]
    (root / "Tool.app" / "Contents").mkdir(parents=True)
    help_md = root / "Tool.app" / "Contents" / "help.md"
    help_md.write_text("Bundled application help explains printer setup steps.")
    note = root / "note.md"
    note.write_text("A personal note about the garden and seasonal planting.")

    def paths():
        with StoreV2(config.db_path) as store:
            return {Path(p) for (p,) in store._conn.execute("SELECT path FROM files WHERE kind != 'folder'")}

    stats = _run(config)
    assert stats.discovery_skips.get("system_package", 0) == 0
    assert {help_md, note} <= paths()

    stats = _run(dataclasses.replace(config, include=()))
    assert stats.discovery_skips.get("system_package") == 1
    # Once discovery has covered the folder above it, a newly excluded file leaves the index.
    assert stats.files_deleted == 1
    assert note in paths() and help_md not in paths()
    with StoreV2(config.db_path) as store:
        assert not store.search_fts("printer setup") and store.search_fts("seasonal planting")
    (root / "Tool.app" / "Contents" / "new.md").write_text("A newly installed help page about scanner setup.")
    _run(dataclasses.replace(config, include=()))
    assert root / "Tool.app" / "Contents" / "new.md" not in paths()
    assert help_md not in paths()
    _run(config)  # Turning apps back on indexes the bundle again.
    assert {help_md, note, root / "Tool.app" / "Contents" / "new.md"} <= paths()


def test_watch_removes_files_once_a_marker_or_deny_rule_excludes_them(tmp_path):
    config = _watch_config(tmp_path, max_minutes=0)
    root = config.roots[0].resolve()
    old, keep = root / "Old", root / "Keep"
    old.mkdir()
    keep.mkdir()
    same = "Identical notes about the river survey and its water samples."
    (old / "same.md").write_text(same)
    (keep / "same.md").write_text(same)
    (old / "only.md").write_text("A unique report on the orchard harvest and cider pressing.")
    (keep / "plan.md").write_text("A garden plan with raised beds and a compost corner.")

    def indexed():
        with StoreV2(config.db_path) as store:
            files = {Path(p) for (p,) in store._conn.execute("SELECT path FROM files WHERE kind != 'folder'")}
            keys = {k for (k,) in store._conn.execute(
                "SELECT c.chunk_key FROM chunks c JOIN files f ON f.id=c.file_id WHERE f.path=?",
                (str(keep / "same.md"),))}
            return files, keys and all(store.has_vector(k) for k in keys), bool(store.search_fts("orchard"))

    _run(config)
    files, shared_ok, orchard = indexed()
    assert {old / "same.md", old / "only.md", keep / "same.md", keep / "plan.md"} <= files and orchard

    (old / ".noindex").touch()
    stats = _run(config)
    files, shared_ok, orchard = indexed()
    assert stats.files_deleted == 2 and not orchard and shared_ok  # The shared vector stays for Keep.
    assert not files & {old / "same.md", old / "only.md"} and keep / "same.md" in files

    (old / ".noindex").unlink()
    stats = _run(dataclasses.replace(config, deny=(keep / "plan.md",)))
    files, shared_ok, orchard = indexed()
    assert stats.files_deleted == 1 and orchard and shared_ok
    assert keep / "plan.md" not in files and old / "only.md" in files


def test_watch_keeps_excluded_files_until_discovery_finishes(tmp_path):
    config = _watch_config(tmp_path, max_minutes=0)
    root = config.roots[0].resolve()
    marked = root / "zz-marked"
    marked.mkdir()
    note = marked / "note.md"
    note.write_text("Field notes about migrating geese along the northern coast.")
    for index in range(40):
        (root / f"dir{index:02}").mkdir()
    _run(config)
    (marked / ".noindex").touch()

    class Ticking(_WatchClock):
        def monotonic(self):
            self.now += 1.0
            return self.now

    # A slice that runs out of time mid-walk has no complete coverage to act on.
    clock = Ticking()
    stats = _run(dataclasses.replace(config, max_minutes=0.1), clock_fn=clock.monotonic,
                 sleep_fn=clock.sleep, telemetry_fn=dict)
    assert stats.timed_out_slice and stats.files_deleted == 0
    with StoreV2(config.db_path) as store:
        assert store.get_file(note) is not None
    assert _run(config).files_deleted == 1
    with StoreV2(config.db_path) as store:
        assert store.get_file(note) is None


class _DecodingEmbedder(_FakePhaseEmbedder):
    """Decodes each image file like the real engines do, so unreadable photos fail the same way."""

    def embed_images(self, images, *, texts=None, dim: int = 256, max_soft_tokens=None) -> np.ndarray:
        from evsearch.engine_common import load_image_input

        for image in images:
            for candidate in image if isinstance(image, (tuple, list)) else (image,):
                load_image_input(candidate)
        return super().embed_images(images, texts=texts, dim=dim, max_soft_tokens=max_soft_tokens)


def test_watch_sets_aside_an_unreadable_photo_and_indexes_the_rest(tmp_path):
    from _heic_sample import HEIC_BYTES
    from PIL import Image

    config = _watch_config(tmp_path, max_minutes=0)
    root = config.roots[0].resolve()
    # Sorted ahead of the good files, like the Mac test folder where the run stopped after 4 files.
    broken = root / "a-broken.heic"
    broken.write_bytes(b"not a real HEIC photo")
    (root / "b-photo.heic").write_bytes(HEIC_BYTES)
    Image.new("RGB", (40, 30), (10, 200, 10)).save(root / "c-photo.jpg")
    (root / "d-notes.md").write_text("Notes about the fox photos with enough words for a vector.")

    stats = _run(config, _DecodingEmbedder())
    assert stats.files_quarantined == 1
    assert stats.quarantined_files == [str(broken)]
    assert fs_guards.ExtractionQuarantine(config.state_dir).is_quarantined(broken)
    with StoreV2(config.db_path) as store:
        for name in ("b-photo.heic", "c-photo.jpg", "d-notes.md"):
            record = store.get_file(root / name)
            assert record is not None, name
            assert store.get_neighbor_chunks(root / name, 0), name
        assert store.get_file(broken) is None or not store.get_neighbor_chunks(broken, 0)

    # The next run doesn't trip over it again, and the set-aside photo is retried once it changes.
    again = _run(config, _DecodingEmbedder())
    assert again.files_quarantined == 0 and not again.held
    broken.write_bytes(HEIC_BYTES)
    os.utime(broken, ns=(time.time_ns(), time.time_ns() + 5_000_000_000))
    fixed = _run(config, _DecodingEmbedder())
    assert fixed.files_quarantined == 0
    with StoreV2(config.db_path) as store:
        assert store.get_neighbor_chunks(broken, 0)


def test_set_aside_files_show_in_the_run_report(tmp_path):
    from evsearch import watch_settings

    report = {"state": "finished", "stats": {"files_quarantined": 4, "quarantined_files": [
        "/p/a.heic", "/p/b.heic", "/p/c.jpg", "/p/d.png"]}}
    (problem,) = watch_settings.report_problems(report)
    assert problem.startswith("4 files couldn't be read and were set aside: a.heic, b.heic, c.jpg, …")
    single = {"state": "finished", "stats": {"files_quarantined": 1, "quarantined_files": ["/p/a.heic"]}}
    assert watch_settings.report_problems(single)[0].startswith("1 file couldn't be read and was set aside: a.heic.")


def _fake_media(monkeypatch, decoded):
    monkeypatch.setattr(media_v2, "sample_video_frames", lambda p: [
        media_v2.VideoShotSegment(np.zeros((8, 8), dtype=np.uint8), 0.0, 3.0, 0),
    ])

    def decode(path, *, start_sample=0):
        decoded.append(path.name)
        yield np.full(3 * 16000, 0.2, dtype=np.float32)

    monkeypatch.setattr(media_v2, "decode_audio_pcm16k", decode)
    monkeypatch.setattr(watch_v2, "has_audio_stream", lambda p: True)


def test_sound_waits_for_ffmpeg_instead_of_being_set_aside(tmp_path, monkeypatch):
    config = _watch_config(tmp_path, max_minutes=0)
    root = config.roots[0].resolve()
    for name in ("memo.m4a", "trip.mp4", "voice.mp4"):
        (root / name).write_bytes(f"synthetic {name}".encode())
    decoded: list[str] = []
    _fake_media(monkeypatch, decoded)
    # No ffmpeg or ffprobe: OpenCV still reads the video's pictures, but can't open voice.mp4 (sound only).
    monkeypatch.setattr(watch_v2, "missing_audio_tools", lambda: ["ffmpeg", "ffprobe"])
    monkeypatch.setattr(watch_v2, "has_video_stream", lambda p: None)
    monkeypatch.setattr(media_v2, "video_opens", lambda p: Path(p).name == "trip.mp4")

    for _ in range(2):  # A second run without ffmpeg changes nothing.
        stats = _run(config)
        assert stats.files_quarantined == 0 and not decoded
        assert stats.audio_waiting_files == 3 and stats.missing_audio_tools == ["ffmpeg", "ffprobe"]
        with StoreV2(config.db_path) as store:
            trip = store.get_file(root / "trip.mp4")
            assert trip.kind == "video" and trip.backfill_complete == 0
            assert [c.centering_bucket for c in store.get_neighbor_chunks(root / "trip.mp4", 0)] == ["video"]
            assert store.get_file(root / "memo.m4a") is None and store.get_file(root / "voice.mp4") is None
    assert not fs_guards.ExtractionQuarantine(config.state_dir).is_quarantined(root / "voice.mp4")
    problems = watch_settings.report_problems({"stats": dataclasses.asdict(stats)})
    assert any(p.startswith("The sound in 3 audio or video files is waiting for ffmpeg") for p in problems)

    # Once ffmpeg is installed, the next run picks the sound up.
    monkeypatch.setattr(watch_v2, "missing_audio_tools", lambda: [])
    monkeypatch.setattr(watch_v2, "has_video_stream", lambda p: Path(p).name != "voice.mp4")
    stats = _run(config)
    assert stats.files_quarantined == 0 and stats.audio_waiting_files == 0
    assert sorted(decoded) == ["memo.m4a", "trip.mp4", "voice.mp4"]
    with StoreV2(config.db_path) as store:
        for name, kind, buckets in (
            ("memo.m4a", "audio", ["audio"]), ("trip.mp4", "video", ["audio", "video"]),
            ("voice.mp4", "audio", ["audio"]),
        ):
            record = store.get_file(root / name)
            assert (record.kind, record.backfill_complete) == (kind, 1), name
            assert sorted(c.centering_bucket for c in store.get_neighbor_chunks(root / name, 0)) == buckets
    assert not watch_settings.report_problems({"stats": dataclasses.asdict(stats)})


def test_sound_only_mp4_is_indexed_as_audio(tmp_path, monkeypatch):
    config = _watch_config(tmp_path, max_minutes=0)
    root = config.roots[0].resolve()
    (root / "interview.mp4").write_bytes(b"synthetic sound-only mp4")
    decoded: list[str] = []
    _fake_media(monkeypatch, decoded)
    monkeypatch.setattr(media_v2, "sample_video_frames", lambda p: pytest.fail("no pictures to sample"))
    monkeypatch.setattr(watch_v2, "has_video_stream", lambda p: False)
    stats = _run(config)
    assert stats.files_quarantined == 0 and decoded == ["interview.mp4"]
    with StoreV2(config.db_path) as store:
        record = store.get_file(root / "interview.mp4")
        assert (record.kind, record.backfill_complete) == ("audio", 1)
    # It stays audio on later runs without being indexed again.
    monkeypatch.setattr(watch_v2, "has_video_stream", lambda p: pytest.fail("checked again"))
    assert _run(config).chunks_embedded_pass1 == 0
    assert decoded == ["interview.mp4"]


class _TowerCountingEmbedder(_FakePhaseEmbedder):
    """Counts tower loads and unloads the way the real phase embedder makes them.

    The real embedder loads a tower lazily on the first call that needs it and drops the
    loaded one first, so each change of tower is one unload and one load.
    """

    def __init__(self, dim: int = 32) -> None:
        super().__init__(dim)
        self.loaded: str | None = None
        self.loads: dict[str, int] = {"text": 0, "vision": 0, "audio": 0}
        self.unloads = 0

    def _use(self, phase: str) -> None:
        if self.loaded != phase:
            if self.loaded is not None:
                self.unloads += 1
            self.loads[phase] += 1
            self.loaded = phase

    @property
    def switches(self) -> int:
        return sum(self.loads.values())

    def embed_texts(self, texts, **kwargs):
        self._use("text")
        return super().embed_texts(texts, **kwargs)

    def embed_images(self, images, **kwargs):
        self._use("vision")
        return super().embed_images(images, **kwargs)

    def embed_audio(self, waveforms, **kwargs):
        self._use("audio")
        return super().embed_audio(waveforms, **kwargs)

    def unload(self) -> None:
        if self.loaded is not None:
            self.unloads += 1
            self.loaded = None
        super().unload()


def _mixed_folder(root: Path, count: int) -> None:
    """A folder that interleaves notes, photos and recordings, like a real home folder."""
    from PIL import Image

    for i in range(count):
        kind = i % 3
        if kind == 0:
            (root / f"f{i:03d}.md").write_text(f"Meeting note number {i} with a few full sentences in it.")
        elif kind == 1:
            Image.new("RGB", (16, 16), (i * 7 % 255, 40, 90)).save(root / f"f{i:03d}.png")
        else:
            (root / f"f{i:03d}.wav").write_bytes(f"synthetic fixture {i}".encode())


def _index_mixed(
    tmp_path: Path, count: int, *, config: dict[str, Any] | None = None, **kwargs: Any,
) -> tuple[_TowerCountingEmbedder, Any]:
    cfg = _watch_config(tmp_path, **({"max_minutes": 0} | (config or {})))
    _mixed_folder(cfg.roots[0], count)
    embedder = _TowerCountingEmbedder()
    stats = _run(cfg, embedder, telemetry_fn=dict, **kwargs,
                 audio_decoder=lambda p: np.full(16000, 0.1 + int(p.stem[1:]) / 1000, dtype=np.float32))
    return embedder, stats


def test_mixed_folder_loads_each_tower_once_per_window(tmp_path, monkeypatch):
    """Kata ctm3: a mixed folder used to swap towers about three times per 8 files."""
    (tmp_path / "window").mkdir()
    embedder, stats = _index_mixed(tmp_path / "window", 144)
    assert stats.chunks_embedded_pass1 >= 144 and not stats.held
    windows = -(-144 // watch_v2._FILES_PER_WINDOW)
    assert all(0 < loads <= windows for loads in embedder.loads.values()), embedder.loads
    assert embedder.switches <= 3 * windows == 9
    # Caps are still set before every tower load.
    assert len(stats.mlx_caps_applied) == embedder.switches

    monkeypatch.setattr(watch_v2, "_FILES_PER_WINDOW", 8)  # The old 8-file batches, for comparison.
    (tmp_path / "old").mkdir()
    old, _ = _index_mixed(tmp_path / "old", 144)
    assert old.switches >= 5 * embedder.switches, (old.loads, embedder.loads)


def test_interrupted_window_resumes_without_embedding_twice(tmp_path):
    cfg = _watch_config(tmp_path, max_minutes=0.05)
    _mixed_folder(cfg.roots[0], 48)
    clock = _WatchClock()
    embedder = _TowerCountingEmbedder()
    for method in ("embed_texts", "embed_images", "embed_audio"):
        def slow(*args, _real=getattr(embedder, method), **kwargs):
            clock.now += 0.25
            return _real(*args, **kwargs)
        setattr(embedder, method, slow)

    def decode(path):
        return np.full(16000, 0.1 + int(path.stem[1:]) / 1000, dtype=np.float32)

    runs = []
    for _ in range(20):
        runs.append(_run(cfg, embedder, clock_fn=clock.monotonic, telemetry_fn=dict, audio_decoder=decode))
        if not runs[-1].timed_out_slice:
            break
    assert len(runs) > 1 and runs[0].timed_out_slice, "the window should not fit in one 3-second slice"
    with StoreV2(cfg.db_path) as store:
        assert all(store.get_file(path) for path in cfg.roots[0].iterdir())
    texts = [text for call in embedder.text_calls for text in call if text.startswith("title:")]
    assert len(texts) == len(set(texts)) == 16
    photos = [image for call in embedder.image_calls for image in call if isinstance(image, Path)]
    assert len(photos) == len(set(photos)) == 16
    assert sum(embedder.audio_calls) == 16


def test_a_stop_saves_its_place_and_the_next_run_does_only_the_rest(tmp_path):
    cfg = _watch_config(tmp_path)
    _mixed_folder(cfg.roots[0], 24)
    embedder = _TowerCountingEmbedder()
    decode = lambda path: np.full(16000, 0.1 + int(path.stem[1:]) / 1000, dtype=np.float32)  # noqa: E731
    first = _run(cfg, embedder, telemetry_fn=dict, audio_decoder=decode,
                 should_stop=lambda: bool(embedder.text_calls))
    assert first.stopped and not first.timed_out_slice and not first.held
    second = _run(cfg, embedder, telemetry_fn=dict, audio_decoder=decode)
    assert not second.stopped
    with StoreV2(cfg.db_path) as store:
        assert all(store.get_file(path) for path in cfg.roots[0].iterdir())
    texts = [text for call in embedder.text_calls for text in call if text.startswith("title:")]
    assert len(texts) == len(set(texts))
