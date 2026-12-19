"""PyTorch backend tests on a tiny random-weight checkpoint (no downloads, CPU is enough).

These check plumbing, not quality: every modality runs end to end, vectors are
unit length and MRL-consistent, batching does not change results, and the probe
taps that ride along with embedding agree with the dedicated early-exit passes.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "EmbeddingGemma2Model"):
    pytest.skip("transformers too old for EmbeddingGemma2Model", allow_module_level=True)

from _tiny_torch_model import build_tiny_checkpoint  # noqa: E402

from evsearch import engine_torch  # noqa: E402

SR = 16000


@pytest.fixture(scope="module")
def tiny_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return build_tiny_checkpoint(tmp_path_factory.mktemp("tiny-evsearch"))


@pytest.fixture()
def engine(tiny_path: Path) -> engine_torch.EmbeddingEngine:
    eng = engine_torch.EmbeddingEngine(model_id=str(tiny_path), device="cpu", dtype="fp32")
    yield eng
    eng.unload()


def _tone(seconds: float = 3.0, hz: float = 440.0) -> np.ndarray:
    t = np.arange(int(SR * seconds)) / SR
    return (0.2 * np.sin(2 * np.pi * hz * t)).astype(np.float32)


def _noise_image(h: int = 300, w: int = 500, seed: int = 0):
    from PIL import Image

    return Image.fromarray((np.random.RandomState(seed).rand(h, w, 3) * 255).astype("uint8"))


def test_device_and_dtype_choice(monkeypatch: pytest.MonkeyPatch) -> None:
    assert engine_torch.pick_device("cpu") == "cpu"
    assert engine_torch.pick_dtype("cpu", "") == torch.float32
    assert engine_torch.pick_dtype("cuda", "bf16") == torch.bfloat16
    with pytest.raises(ValueError, match="fp16"):
        engine_torch.pick_dtype("cpu", "fp16")
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="CUDA"):
            engine_torch.pick_device("cuda")


def test_accelerator_name_tells_rocm_from_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    assert engine_torch.accelerator_name("cpu") == "cpu"
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index=0: "Radeon RX 5500 XT")
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda index=0: SimpleNamespace(gcnArchName="gfx1012:xnack-")
    )
    monkeypatch.setattr(torch.version, "hip", "7.14.60850", raising=False)
    assert engine_torch.accelerator_name("cuda") == "Radeon RX 5500 XT, ROCm 7.14, gfx1012"
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index=0: "NVIDIA GeForce RTX 2060 SUPER")
    assert engine_torch.accelerator_name("cuda:0") == "NVIDIA GeForce RTX 2060 SUPER"


def test_mode_in_constructor_loads_with_device_and_dtype(tiny_path: Path) -> None:
    eng = engine_torch.EmbeddingEngine(model_id=str(tiny_path), mode="text", device="cpu", dtype="fp32")
    try:
        assert eng.is_loaded and eng.device == "cpu" and eng.dtype == torch.float32
        assert eng.embed_texts(["hello"]).shape[0] == 1
    finally:
        eng.unload()


def test_text_embeddings_are_unit_mrl_and_batch_invariant(engine) -> None:
    texts = ["hello world", "the cat is a dog", "bom dia gato"]
    batch = engine.embed_texts(texts, task="query")
    assert batch.shape == (3, 768)
    np.testing.assert_allclose(np.linalg.norm(batch, axis=1), 1.0, atol=1e-5)
    singles = np.vstack([engine.embed_texts([t], task="query") for t in texts])
    np.testing.assert_allclose(batch, singles, atol=2e-5)
    assert engine.active_mode == "text"
    assert engine.memory_stats()["backend"] == "torch"

    short = engine.embed_texts(texts[:1], task="query", dim=256)
    full = batch[0, :256] / np.linalg.norm(batch[0, :256])
    np.testing.assert_allclose(short[0], full, atol=1e-5)
    assert not np.allclose(batch[0], batch[1])


def test_text_probe_tap_matches_early_exit(engine) -> None:
    texts = ["the cat is a dog and the dog is a cat", "hola gracias el perro"]
    engine.embed_texts(texts, task="document")
    tapped = engine.last_text_probes
    # Same token context: the embed path masks the task prefix out of the probe windows.
    exited = engine.classify_text([engine_torch.format_text_with_task(t, task="document") for t in texts])
    assert len(tapped) == len(exited) == 2
    for a, b in zip(tapped, exited, strict=True):
        assert a.label == b.label
        assert a.token_count == b.token_count
        assert a.p_en == pytest.approx(b.p_en, abs=1e-4)


def test_image_embedding_and_preresize(engine) -> None:
    vec = engine.embed_images([_noise_image()], max_soft_tokens=70)
    assert vec.shape == (1, 768)
    assert engine.active_mode == "vision"
    images, owned, pre = engine._prepare_images_for_processor([_noise_image(2000, 3000)], max_soft_tokens=70)
    assert pre and images[0].width * images[0].height <= 70 * 9 * 16 * 16
    for im in owned:
        im.close()


def test_audio_embedding_tap_matches_audio_only_probe(engine) -> None:
    wav = _tone()
    vec = engine.embed_audio([wav])
    assert vec.shape == (1, 768)
    tapped = engine.last_audio_probes[0]
    engine.unload()
    probed = engine.classify_audio([wav])[0]
    assert engine.active_mode == "audio_only"
    assert tapped.label == probed.label
    assert tapped.p_non_speech == pytest.approx(probed.p_non_speech, abs=1e-4)


def test_silence_skips_the_model(engine) -> None:
    result = engine.classify_audio([np.zeros(SR, dtype=np.float32)])[0]
    assert result.is_silence
    assert not engine.is_loaded


def test_mixed_item_text_and_image(engine) -> None:
    item = engine_torch.MultimodalItem(text="a photo of a cat", images=[_noise_image()])
    vec = engine.embed_items([item], max_soft_tokens=70)
    assert vec.shape == (1, 768)
    np.testing.assert_allclose(np.linalg.norm(vec), 1.0, atol=1e-5)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_video_embedding(engine, tmp_path: Path) -> None:
    clip = tmp_path / "clip.mp4"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=160x120:rate=4",
         "-t", "2", "-pix_fmt", "yuv420p", str(clip)],
        check=True,
    )
    try:
        vec = engine.embed_videos([clip], max_soft_tokens=70, max_frames=2)
    except (ImportError, RuntimeError) as exc:
        if "torchcodec" in str(exc) or "decord" in str(exc) or "backend" in str(exc).lower():
            pytest.skip(f"no video decoder for transformers here: {exc}")
        raise
    assert vec.shape == (1, 768)
