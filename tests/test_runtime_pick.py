"""Weight-free checks for the runtime auto-picker and the llama.cpp runtime helpers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from evsearch import llama_runtime as lr
from evsearch import runtime_pick as rp


@pytest.fixture()
def data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("EVSEARCH_DATA_DIR", str(tmp_path))
    return tmp_path


def _unit(rng: np.random.Generator, n: int, d: int = 32) -> np.ndarray:
    v = rng.normal(size=(n, d)).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def test_choice_round_trip_and_description(data_dir: Path) -> None:
    assert rp.load_choice() is None
    assert "not checked" in rp.describe_choice()
    choice = {"version": rp.CHOICE_VERSION, "runtime": "llama",
              "llama": {"flavor": "vulkan", "device": "AMD Radeon RX 5500 XT", "files": {"model": "Q8_0"},
                        "speeds": {"text": 5.1, "image": 1.0}}}
    path = rp.save_choice(choice)
    assert path == data_dir / "runtime.json"
    assert rp.load_choice() == choice
    line = rp.describe_choice()
    assert "Vulkan" in line and "RX 5500 XT" in line and "text 5.1/s" in line
    path.write_text(json.dumps({"version": 999}), encoding="utf-8")
    assert rp.load_choice() is None  # an unknown version is ignored, not trusted


def test_text_set_and_synthetic_media_are_deterministic() -> None:
    docs, queries = rp.text_set()
    assert len(docs) == 48 and len(queries) == 12
    a, b = rp.make_images(), rp.make_images()
    assert len(a) == 8 and all(x.size == (256, 256) for x in a)
    assert all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(a, b))
    clips = rp.make_audio()
    assert len(clips) == 8
    assert all(c.dtype == np.float32 and np.abs(c).max() <= 1.0 and len(c) > 8000 for c in clips)
    assert all(np.array_equal(x, y) for x, y in zip(clips, rp.make_audio()))


def test_gate_passes_identical_and_fails_shuffled() -> None:
    rng = np.random.default_rng(0)
    ref = {"text_docs": _unit(rng, 48), "text_queries": _unit(rng, 12), "image": _unit(rng, 8), "audio": _unit(rng, 8)}
    same = {k: v.copy() for k, v in ref.items()}
    for kind in rp.KINDS:
        assert rp.gate(kind, ref, same)["passed"]
    wrong = dict(same, text_docs=same["text_docs"][::-1].copy())
    result = rp.gate("text", ref, wrong)
    assert not result["passed"] and result["similarity_min"] < rp.FLOOR["text"]


def test_audio_floor_only_warns() -> None:
    rng = np.random.default_rng(1)
    ref = {"audio": _unit(rng, 8)}
    noisy = ref["audio"] + 0.25 * _unit(rng, 8)
    noisy /= np.linalg.norm(noisy, axis=1, keepdims=True)
    result = rp.gate("audio", ref, {"audio": noisy})
    assert result["similarity_min"] < rp.FLOOR["audio"]
    assert "warning" in result
    assert result["passed"] == (result["top5_overlap"] >= rp.MIN_OVERLAP and result["top1_changes"] == 0)


def test_index_time_and_card_estimate() -> None:
    mix = {"counts": {"text": 900, "image": 100, "audio": 0}}
    llama = {"text": 5.0, "image": 1.0, "audio": 4.0}
    assert rp.index_seconds(llama, mix) == pytest.approx(1000 * (0.9 / 5 + 0.1 / 1))
    assert rp.index_seconds({"text": 5.0}, mix) is None  # a kind the library has but wasn't timed
    devices = [lr.Device("Vulkan0", "AMD Radeon RX 5500 XT", 8176, 7900)]
    est = rp.card_estimate(devices, llama)
    assert est and est["torch"] == "rocm" and est["speeds"]["text"] > llama["text"]
    assert rp.card_estimate([lr.Device("Vulkan0", "Intel Arc A770", 16000, 15000)], llama) is None


def test_mix_shift() -> None:
    a = {"counts": {"text": 100}}
    assert not rp._mix_shifted(a, {"counts": {"text": 90, "image": 10}})
    assert rp._mix_shifted(a, {"counts": {"text": 50, "image": 50}})


def test_list_devices_parses_server_output(monkeypatch: pytest.MonkeyPatch) -> None:
    out = ("ggml_vulkan: Found 1 Vulkan devices:\nAvailable devices:\n"
           "  Vulkan0: AMD Radeon RX 5500 XT (8176 MiB, 7912 MiB free)\n")

    class Proc:
        stdout = out
        stderr = ""
        returncode = 0

    monkeypatch.setattr(lr.subprocess, "run", lambda *a, **k: Proc())
    devices = lr.list_devices(Path("llama-server"))
    assert [(d.name, d.description, d.total_mib, d.free_mib) for d in devices] == [
        ("Vulkan0", "AMD Radeon RX 5500 XT", 8176, 7912)]


def test_wav_bytes_header() -> None:
    data = lr.wav_bytes(np.zeros(1600, dtype=np.float32))
    assert data[:4] == b"RIFF" and data[8:12] == b"WAVE" and len(data) == 44 + 3200


def test_pinned_assets_have_hashes() -> None:
    for key, (name, sha) in lr._ASSETS.items():
        assert lr.LLAMA_BUILD in name, key
        assert len(sha) == 64, key


def test_a_dead_llama_server_is_started_again(monkeypatch: pytest.MonkeyPatch) -> None:
    from evsearch import engine_llama

    class ExitedServer:
        running = False
        stopped = False

        def stop(self) -> None:
            self.stopped = True

    engine = engine_llama.EmbeddingEngine()
    dead = ExitedServer()
    engine._server = engine._model = dead
    engine._active_mode = "all"
    loads: list = []
    monkeypatch.setattr(engine, "load", lambda mode="all", **kw: loads.append(mode))
    engine.ensure_mode("text")
    assert dead.stopped and loads == ["text"]


def test_reference_quantization_round_trip(tmp_path: Path) -> None:
    rng = np.random.default_rng(3)
    vecs = {"text_docs": _unit(rng, 48, 768), "image": _unit(rng, 8, 768)}
    q = rp._quantize(vecs)
    assert q["image"].dtype == np.int8 and q["image"].shape == (8, rp.CHECK_DIM)
    back = {k: rp._trim(q[k].astype(np.float32) * q[k + "__scale"][:, None]) for k in vecs}
    for k, v in vecs.items():
        assert float(((rp._trim(v)) * back[k]).sum(1).min()) > 0.9999


def test_llama_server_gets_a_private_key(data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    srv = lr.LlamaServer(Path("llama-server"), Path("model.gguf"))
    seen: dict = {}

    def fake_start(args: list[str], timeout: float) -> None:
        key_file = Path(args[args.index("--api-key-file") + 1])
        seen["key"] = key_file.read_text(encoding="ascii")
        seen["file"] = key_file
        seen["args"] = args

    sent: list = []

    class FakeResponse:
        def __enter__(self): return self
        def __exit__(self, *exc): return False
        def read(self): return b"{}"

    def fake_urlopen(req, timeout=None):
        sent.append(req.get_header("Authorization"))
        return FakeResponse()

    monkeypatch.setattr(srv, "_start_process", fake_start)
    monkeypatch.setattr(lr.urllib.request, "urlopen", fake_urlopen)
    srv.start()
    srv._post("/embedding", {"content": []})
    srv.stop()
    assert seen["key"] == srv._key and len(srv._key) >= 32
    assert srv._key not in " ".join(seen["args"])  # never on the command line
    assert not seen["file"].exists()  # gone once the server has read it
    assert sent and all(h == f"Bearer {srv._key}" for h in sent)
