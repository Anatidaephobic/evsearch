"""Serial Apple Silicon test of watch's real 8-bit MLX index and MCP retrieval.

The index design separates resident weights from working memory. The
856.96 MiB active audio model nearly fills the 857 MiB loaded-model budget
before inference, leaving no room for transient audio/vision activations.
Keep the 857 MiB ceiling at each load boundary and for the standard fixture's
vision peak. The full three-phase watch slice allows 1,150 MiB peak MLX and
1,350 MiB peak process RSS for inference and runtime overhead.

Run this file first in a fresh pytest process for the watch RSS measurement:
Darwin's process RSS high-water mark cannot be reset, unlike MLX's peak.
"""

from __future__ import annotations

import io
import json
import os
import platform
import shutil
import sys
import wave
from functools import partial
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

pytestmark = [
    pytest.mark.weights,
    pytest.mark.skipif(sys.platform != "darwin" or platform.machine() != "arm64", reason="requires Apple Silicon MLX"),
]

MODEL_ID = "mlx-community/embeddinggemma-2-8bit"
DIM = 256
MIB = 1024**2
LOADED_ACTIVE_LIMIT_MIB = 857
VISION_PEAK_LIMIT_MIB = 857
WATCH_MLX_PEAK_LIMIT_MIB = 1_150
WATCH_RSS_LIMIT_MIB = 1_350


def _format_memory(size: int) -> str:
    return f"{size:,} B ({size / MIB:,.2f} MiB)"


def _make_corpus(root: Path) -> dict[str, Path]:
    root.mkdir()
    paths = {name: root / name for name in ("field.md", "day.png", "night.png", "tone.wav")}
    paths["field.md"].write_text(
        "# Field observations\n"
        "The volcano produces dark basalt when the flowing lava cools. "
        "Thin sections show crystals embedded in the volcanic rock.\n\n"
        "![Daytime field station](day.png)\n",
        encoding="utf-8",
    )

    day = Image.new("RGB", (320, 320), "skyblue")
    draw = ImageDraw.Draw(day)
    draw.rectangle((0, 210, 319, 319), fill="forestgreen")
    draw.ellipse((210, 30, 290, 110), fill="yellow")
    draw.rectangle((50, 150, 150, 230), fill="firebrick")
    draw.polygon([(40, 150), (100, 95), (160, 150)], fill="saddlebrown")
    day.save(paths["day.png"])

    night = Image.new("RGB", (320, 320), (10, 14, 35))
    draw = ImageDraw.Draw(night)
    draw.ellipse((210, 35, 280, 105), fill="ivory")
    draw.ellipse((230, 30, 295, 95), fill=(10, 14, 35))
    for x, y in [(40, 40), (90, 70), (140, 30), (60, 140), (170, 120), (260, 180)]:
        draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill="white")
    night.save(paths["night.png"])

    rate = 16_000
    pcm = (9000 * np.sin(2 * np.pi * 440 * np.arange(2 * rate) / rate)).astype("<i2")
    with wave.open(str(paths["tone.wav"]), "wb") as out:
        out.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        out.writeframes(pcm.tobytes())
    return paths


def _mcp_call(request_id: int, name: str, **arguments: object) -> str:
    return json.dumps({
        "jsonrpc": "2.0", "id": request_id, "method": "tools/call",
        "params": {"name": name, "arguments": arguments},
    })


def test_watch_store_ranking_and_mcp_on_mlx(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
):
    import resource

    import mlx.core as mx

    from evsearch import EmbeddingEngine, watch_v2
    from evsearch.engine import ModalityMode, resolve_local_model_path
    from evsearch.macos_helper import HelperClient
    from evsearch.mcp_server import EvsearchMCPServer
    from evsearch.ranking_v2 import search_v2
    from evsearch.store_v2 import StoreV2

    assert mx.metal.is_available(), "the hardware test requires MLX Metal"
    assert shutil.which("ffmpeg"), "watch's real audio decoder requires ffmpeg"
    model_config = json.loads((resolve_local_model_path(MODEL_ID) / "config.json").read_text())
    assert model_config["quantization"]["bits"] == 8

    root = tmp_path.resolve() / "corpus"
    paths = _make_corpus(root)
    db_path = tmp_path / "index.db"
    config = watch_v2.WatchConfig(
        (root,), db_path=db_path, state_dir=tmp_path / "state", model_id=MODEL_ID, dim=DIM,
    )
    # Use the normal no-helper fallback, independent of installed Swift/TCC state.
    monkeypatch.setattr(watch_v2, "HelperClient", partial(HelperClient, tmp_path / "absent-helper"))

    loaded_active: dict[ModalityMode, int] = {}
    phase_peaks: dict[ModalityMode, int] = {}
    phase: ModalityMode | None = None
    watch_peak = 0
    load = EmbeddingEngine.load

    def sample_peak() -> None:
        nonlocal watch_peak
        peak = mx.get_peak_memory()
        watch_peak = max(watch_peak, peak)
        if phase is not None:
            phase_peaks[phase] = max(phase_peaks.get(phase, 0), peak)

    def measure_load(engine: EmbeddingEngine, mode: ModalityMode = "all", *, force_reload: bool = False) -> None:
        nonlocal phase
        # Preserve the prior phase's peak, then isolate the new phase (including the load).
        sample_peak()
        mx.reset_peak_memory()
        phase = mode
        load(engine, mode, force_reload=force_reload)
        loaded_active[mode] = max(loaded_active.get(mode, 0), mx.get_active_memory())

    rss_before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # MLX can retain small runtime buffers after unload; a resident tower is hundreds of MiB.
    post_unload_limit = mx.get_active_memory() + 8 * MIB
    memory_limit = mx.get_memory_limit()
    cache_limit = mx.set_cache_limit(memory_limit)  # MLX has no get_cache_limit().
    mx.reset_peak_memory()
    try:
        with monkeypatch.context() as watch_patch:
            watch_patch.setattr(EmbeddingEngine, "load", measure_load)
            # Keep OS throttle state deterministic, not inference, extraction or memory caps.
            stats = watch_v2.run_watch_slice(config, telemetry_fn=lambda: {})
    finally:
        watch_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        sample_peak()
        mx.set_memory_limit(memory_limit)
        mx.set_cache_limit(cache_limit)
        with capsys.disabled():
            print(
                f"\nwatch MLX peak: {_format_memory(watch_peak)}; "
                f"process peak RSS: {_format_memory(watch_rss)} "
                f"(before watch: {_format_memory(rss_before)})"
            )
            for mode, active in loaded_active.items():
                print(f"  {mode}: loaded active {_format_memory(active)}; MLX peak {_format_memory(phase_peaks[mode])}")

    assert not (stats.held or stats.timed_out_slice or stats.files_quarantined), stats
    assert stats.phase_order == ["text", "vision", "audio"]
    assert [phase for phase, _, _ in stats.mlx_caps_applied] == stats.phase_order
    assert stats.files_scanned == len(paths)
    assert mx.get_active_memory() <= post_unload_limit, "watch must unload its final tower before retrieval"

    # Reopen the on-disk index; no vectors are carried across from the watch embedder.
    with StoreV2(db_path) as store:
        meta = store.get_meta()
        assert (meta["model_id"], int(meta["dim"])) == (MODEL_ID, DIM)
        assert json.loads(meta["golden_parity"])["runtime_version"] != "injected"
        assert not store.uses_one_bit_prefilter()
        assert store._conn.execute("SELECT DISTINCT dtype, dim FROM vectors").fetchall() == [("float16", DIM)]
        expected_buckets = {
            "field.md": {"text", "composite_vision"},
            "day.png": {"image"}, "night.png": {"image"}, "tone.wav": {"audio"},
        }
        vec_keys = set()
        for name, path in paths.items():
            file = store.get_file(path)
            assert file is not None and file.backfill_complete
            chunks = store.get_neighbor_chunks(path, 0)
            assert {chunk.centering_bucket for chunk in chunks} == expected_buckets[name]
            assert all(chunk.chunk_key and chunk.sets_scale == 1 for chunk in chunks)
            vec_keys.update(chunk.chunk_key for chunk in chunks)
        assert len(vec_keys) == sum(map(len, expected_buckets.values()))
        store.set_context(root, "Volcanic field survey")

        engine = EmbeddingEngine(model_id=MODEL_ID)
        try:
            query = engine.embed_texts(
                ["white stars and a crescent moon in a dark night sky"], task="SearchQuery", dim=DIM,
            )[0]
            assert engine.active_mode == "text"
        finally:
            engine.unload()
        # Disable only the result cutoff: two images are not a calibrated corpus.
        # media_only excludes FTS and directory boosts, so this checks semantic accuracy.
        hits = search_v2(store, query_embedding=query, query_mode="media_only", modalities=["image"], z_gate=None)
        assert [hit.file_path for hit in hits] == [str(paths["night.png"]), str(paths["day.png"])]
        assert hits[0].score > hits[1].score

    # Exercise the real stdio loop to EOF without starting a server process or idle timer.
    # Remove the source to show search and neighboring context are read from SQLite.
    field = paths["field.md"]
    field.unlink()
    inputs = io.StringIO("\n".join([
        _mcp_call(1, "search", query="basalt lava", modalities=["text"], top_k=1),
        _mcp_call(2, "get_context", path=str(field), chunk_index=0, window=2),
    ]))
    outputs = io.StringIO()
    assert EvsearchMCPServer(db_path=db_path, idle_timeout=0).serve_stdio(stdin=inputs, stdout=outputs) == 0
    replies = [json.loads(line) for line in outputs.getvalue().splitlines()]
    assert [reply["id"] for reply in replies] == [1, 2]
    assert all("result" in reply and not reply["result"]["isError"] for reply in replies), replies
    search, context = (json.loads(reply["result"]["content"][0]["text"]) for reply in replies)
    (hit,) = search["hits"]
    assert hit["file_path"] == str(field)
    assert set(hit["matched_terms"]) == {"basalt", "lava"}
    assert hit["cov"] == 1 and hit["z"] > 0
    assert hit["loc_start"] < hit["loc_end"]
    assert hit["contexts"] == context["contexts"] == [{"path_prefix": str(root), "description": "Volcanic field survey"}]
    assert context["found"] is True
    assert [chunk["centering_bucket"] for chunk in context["chunks"]] == ["text", "composite_vision"]
    assert "basalt" in context["chunks"][0]["preview"]
    assert mx.get_active_memory() <= post_unload_limit, "MCP must unload the query model on EOF"

    # Gate the watch samples, not the later query and legacy all-tower peaks.
    assert list(loaded_active) == stats.phase_order
    for mode, active in loaded_active.items():
        assert 0 < active <= LOADED_ACTIVE_LIMIT_MIB * MIB, (
            f"{mode} loaded active {_format_memory(active)}; limit {LOADED_ACTIVE_LIMIT_MIB} MiB"
        )
    vision_peak = phase_peaks["vision"]
    assert 0 < vision_peak <= VISION_PEAK_LIMIT_MIB * MIB, (
        f"vision MLX peak {_format_memory(vision_peak)}; limit {VISION_PEAK_LIMIT_MIB} MiB"
    )
    assert 0 < watch_peak <= WATCH_MLX_PEAK_LIMIT_MIB * MIB, (
        f"watch MLX peak {_format_memory(watch_peak)}; limit {WATCH_MLX_PEAK_LIMIT_MIB:,} MiB"
    )
    # An unchanged high-water mark above the limit cannot be attributed to watch.
    if rss_before <= WATCH_RSS_LIMIT_MIB * MIB or watch_rss > rss_before:
        assert 0 < watch_rss <= WATCH_RSS_LIMIT_MIB * MIB, (
            f"watch process peak RSS {_format_memory(watch_rss)}; limit {WATCH_RSS_LIMIT_MIB:,} MiB"
        )

def test_long_watch_text_materialization_preserves_embeddings():
    """A long code-like input must not retain all 24 blocks' lazy intermediates."""
    import mlx.core as mx

    from evsearch.engine import EmbeddingEngine, _install_text_memory_optimizations

    text = "\n".join(f"record_{i:03d} = ((value + 13) // 8) & mask  # bounded arithmetic" for i in range(96))
    engine = EmbeddingEngine(model_id=MODEL_ID, mode="text")
    try:
        mx.reset_peak_memory()
        reference = engine.embed_texts([text], task="Document", dim=DIM)
        probes = [p.to_dict() for p in engine.last_text_probes]
        unbounded_peak = mx.get_peak_memory()

        _install_text_memory_optimizations(engine._model)
        mx.reset_peak_memory()
        actual = engine.embed_texts([text], task="Document", dim=DIM)
        bounded_peak = mx.get_peak_memory()
        np.testing.assert_array_equal(actual, reference)
        assert [p.to_dict() for p in engine.last_text_probes] == probes
        assert bounded_peak < unbounded_peak, (bounded_peak, unbounded_peak)
        assert bounded_peak <= WATCH_MLX_PEAK_LIMIT_MIB * MIB
    finally:
        engine.unload()


def test_audio_checkpointing_bounds_30s_window_and_preserves_embeddings():
    """A full 30 s audio window must stay bounded and preserve exact embeddings and probes."""
    import mlx.core as mx

    from evsearch.engine import EmbeddingEngine

    t = np.arange(30 * 16_000, dtype=np.float32) / 16_000
    wav30 = (0.2 * np.sin(2.0 * np.pi * 440.0 * t) + 0.05 * np.sin(2.0 * np.pi * 880.0 * t)).astype(np.float32)
    engine = EmbeddingEngine(model_id=MODEL_ID, mode="audio", checkpoint_text_layers=True)
    try:
        mx.reset_peak_memory()
        actual = engine.embed_audio([wav30], dim=DIM)
        bounded_peak = mx.get_peak_memory()
        probes = [p.to_dict() for p in engine.last_audio_probes]

        at = engine._model.audio_tower
        sscp = at.subsample_conv_projection
        for attr in ("layer0", "layer1", "input_proj_linear"):
            setattr(sscp, attr, getattr(sscp, attr).inner)
        at.layers = [block.inner for block in at.layers]
        lm = engine._model.language_model
        lm.layers = [layer.inner for layer in lm.layers]
        engine.clear_cache_after_call = False
        mx.clear_cache()
        mx.reset_peak_memory()
        reference = engine.embed_audio([wav30], dim=DIM)
        unbounded_peak = mx.get_peak_memory()

        np.testing.assert_array_equal(actual, reference)
        assert [p.to_dict() for p in engine.last_audio_probes] == probes
        assert bounded_peak <= WATCH_MLX_PEAK_LIMIT_MIB * MIB
        assert bounded_peak < unbounded_peak, (bounded_peak, unbounded_peak)
    finally:
        engine.unload()


def test_multi_cycle_phase_switches_bound_rss_and_phys_footprint(tmp_path: Path):
    """Repeated text/vision phase switches must keep RSS and phys_footprint flat."""
    import ctypes
    import resource

    import mlx.core as mx

    from evsearch.watch_v2 import _MLXPhaseEmbedder

    class _RusageInfoV4(ctypes.Structure):
        _fields_ = [
            ("ri_uuid", ctypes.c_uint8 * 16), ("ri_user_time", ctypes.c_uint64), ("ri_system_time", ctypes.c_uint64),
            ("ri_pkg_idle_wkups", ctypes.c_uint64), ("ri_interrupt_wkups", ctypes.c_uint64), ("ri_pageins", ctypes.c_uint64),
            ("ri_wired_size", ctypes.c_uint64), ("ri_resident_size", ctypes.c_uint64), ("ri_phys_footprint", ctypes.c_uint64),
            ("ri_proc_start_abstime", ctypes.c_uint64), ("ri_proc_exit_abstime", ctypes.c_uint64), ("ri_child_user_time", ctypes.c_uint64),
            ("ri_child_system_time", ctypes.c_uint64), ("ri_child_pkg_idle_wkups", ctypes.c_uint64), ("ri_child_interrupt_wkups", ctypes.c_uint64),
            ("ri_child_pageins", ctypes.c_uint64), ("ri_child_elapsed_abstime", ctypes.c_uint64), ("ri_diskio_bytesread", ctypes.c_uint64),
            ("ri_diskio_byteswritten", ctypes.c_uint64), ("ri_cpu_time_qos_default", ctypes.c_uint64), ("ri_cpu_time_qos_maintenance", ctypes.c_uint64),
            ("ri_cpu_time_qos_background", ctypes.c_uint64), ("ri_cpu_time_qos_utility", ctypes.c_uint64), ("ri_cpu_time_qos_legacy", ctypes.c_uint64),
            ("ri_cpu_time_qos_user_initiated", ctypes.c_uint64), ("ri_cpu_time_qos_user_interactive", ctypes.c_uint64),
            ("ri_billed_system_time", ctypes.c_uint64), ("ri_serviced_system_time", ctypes.c_uint64), ("ri_logical_writes", ctypes.c_uint64),
            ("ri_lifetime_max_phys_footprint", ctypes.c_uint64), ("ri_instructions", ctypes.c_uint64), ("ri_cycles", ctypes.c_uint64),
            ("ri_billed_energy", ctypes.c_uint64), ("ri_serviced_energy", ctypes.c_uint64), ("ri_interval_max_phys_footprint", ctypes.c_uint64),
            ("ri_runnable_time", ctypes.c_uint64),
        ]

    libproc = ctypes.CDLL("/usr/lib/libproc.dylib")
    libproc.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    libproc.proc_pid_rusage.restype = ctypes.c_int

    def sample_memory() -> tuple[int, int]:
        ru = _RusageInfoV4()
        assert libproc.proc_pid_rusage(os.getpid(), 4, ctypes.byref(ru)) == 0
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, int(ru.ri_phys_footprint)

    img_path = tmp_path / "cycle.png"
    Image.new("RGB", (320, 320), "navy").save(img_path)

    post_unload_limit = mx.get_active_memory() + 8 * MIB
    rss_before, _ = sample_memory()
    rss_cycle1 = phys_cycle1 = rss_cycle5 = phys_cycle5 = 0
    embedder = _MLXPhaseEmbedder(MODEL_ID)
    try:
        for cycle in range(1, 6):
            embedder.embed_texts([f"Cycle {cycle} opening note about coastal geology."], dim=DIM)
            embedder.embed_images([img_path], dim=DIM)
            embedder.embed_texts([f"Cycle {cycle} closing note about tidal currents."], dim=DIM)
            embedder.unload()
            rss_now, phys_now = sample_memory()
            if cycle == 1:
                rss_cycle1, phys_cycle1 = rss_now, phys_now
            elif cycle == 5:
                rss_cycle5, phys_cycle5 = rss_now, phys_now
    finally:
        embedder.close()

    assert rss_cycle5 - rss_cycle1 <= 64 * MIB, (rss_cycle1, rss_cycle5)
    assert phys_cycle5 - phys_cycle1 <= 64 * MIB, (phys_cycle1, phys_cycle5)
    assert rss_cycle5 <= max(rss_before, WATCH_RSS_LIMIT_MIB * MIB), (rss_before, rss_cycle5)
    assert mx.get_active_memory() <= post_unload_limit


@pytest.mark.skipif(
    os.environ.get("EVSEARCH_VERIFY_WATCH_CHECKPOINT") != "1",
    reason="opt-in native Watch checkpoint; run separately on AC with the installed helper",
)
def test_watch_discovery_checkpoint_on_ac(tmp_path, monkeypatch, capsys):
    """Exercise actual MLX and the native helper; inject only the interruption."""
    import resource
    import sqlite3
    import time

    import mlx.core as mx

    from evsearch import cli, watch_v2
    from evsearch._watch_state import WatchState
    from evsearch.macos_helper import HelperClient
    from evsearch.mcp_server import EvsearchMCPServer
    from evsearch.store_v2 import StoreV2

    assert os.environ.get("HF_HUB_OFFLINE") == os.environ.get("TRANSFORMERS_OFFLINE") == "1"
    with HelperClient() as helper:
        reading = helper.telemetry()
        assert not reading.on_battery, "Connect AC power; do not bypass battery protection."
        assert not reading.low_power and reading.thermal_state in {"nominal", "fair"}, reading

    wide, notes = tmp_path / "wide", tmp_path / "personal-outside-documents"
    wide.mkdir()
    notes.mkdir()
    for i in range(600):
        (wide / f"unindexed-fixture-{i:05d}.dat").touch()
    before, deleted = notes / "field.md", notes / "old.md"
    before.write_text("The meteorologist measured strong mistral winds along the coastline during winter.")
    deleted.write_text("The ornithologist surveyed waterfowl nesting along the southern marshlands.")
    db = tmp_path / "checkpoint.db"
    config = watch_v2.WatchConfig(
        (wide, notes), db_path=db, state_dir=tmp_path / "state", model_id=MODEL_ID, max_minutes=2,
    )
    originals = []
    real_embed = watch_v2._MLXPhaseEmbedder.embed_texts

    def embed(self, texts, **kwargs):
        result = real_embed(self, texts, **kwargs)
        originals.extend(text for text in texts if text.startswith("title:"))
        return result

    def interrupted_clock():
        return time.monotonic() + (120 if len(originals) >= 2 else 0)

    mx.reset_peak_memory()
    monkeypatch.setattr(watch_v2._MLXPhaseEmbedder, "embed_texts", embed)
    began = time.monotonic()
    first = watch_v2.run_watch_slice(config, clock_fn=interrupted_clock)
    first_index_s = time.monotonic() - began
    assert first.timed_out_slice and not first.cpu_wait_timed_out and not first.held, first
    assert first.roots_partial == 1 and first.chunks_embedded_pass1 == 2, first
    peak_mlx = mx.get_peak_memory()
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    first_bytes = db.stat().st_size
    with StoreV2(db) as store:
        rec = store.get_file(before)
        [chunk] = store.get_neighbor_chunks(before, 0)
        state = WatchState(store)
        root = state.begin(str(wide), "personal")
        pending = state.next_directory(root)
        assert pending and pending.checkpoint.get("proof")

    with capsys.disabled():
        print(f"native Watch: first indexing {first_index_s:.2f}s, "
              f"peak MLX {_format_memory(peak_mlx)}, peak RSS {_format_memory(peak_rss)}")
    assert peak_mlx <= WATCH_MLX_PEAK_LIMIT_MIB * MIB
    assert peak_rss <= WATCH_RSS_LIMIT_MIB * MIB

    assert cli.main(["search", "--v2", "--db", str(db), "--json", "mistral winds"]) == 0
    assert json.loads(capsys.readouterr().out)["hits"][0]["file_path"] == str(before)
    first_query_s = time.monotonic() - began

    # Finish the same generation first, then mutate the fixture and check that
    # the next authoritative generation moves/deletes without inference.
    resumed = watch_v2.run_watch_slice(config)
    assert resumed.roots_complete == 2 and not resumed.discovery_queue_depth, resumed
    assert resumed.chunks_embedded_pass1 == 0 and not resumed.held
    moved = notes / "renamed.md"
    before.rename(moved)
    deleted.unlink()
    reconciled = watch_v2.run_watch_slice(config)
    assert reconciled.files_moved == reconciled.files_deleted == 1, reconciled
    assert len(originals) == 2 and reconciled.chunks_embedded_pass1 == 0
    conn = sqlite3.connect(db.as_uri() + "?mode=ro&immutable=1", uri=True)
    with conn:
        assert conn.execute("SELECT id, path FROM files").fetchall() == [(rec.id, str(moved))]
        assert conn.execute("SELECT id, chunk_key FROM chunks").fetchall() == [(chunk.id, chunk.chunk_key)]
    conn.close()

    inputs = io.StringIO(_mcp_call(1, "search", query="mistral winds"))
    outputs = io.StringIO()
    assert EvsearchMCPServer(db_path=db, idle_timeout=0).serve_stdio(stdin=inputs, stdout=outputs) == 0
    answer = json.loads(json.loads(outputs.getvalue())["result"]["content"][0]["text"])
    assert answer["hits"][0]["file_path"] == str(moved)
    with capsys.disabled():
        print(f"first CLI hit {first_query_s:.2f}s; total {time.monotonic() - began:.2f}s; "
              f"index {first_bytes} → {db.stat().st_size} bytes; reopened generation {root.generation}; "
              "2 first shares, no repeated document embeddings, 1 move, 1 confirmed delete")

