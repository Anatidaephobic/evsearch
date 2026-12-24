"""The GPU probe layers against the NumPy ones, on random weights.

Needs llama.cpp's libraries, so it only runs when ``EVSEARCH_TEST_GGML_DIR`` names a folder that
holds them (the unpacked llama.cpp release). It runs on ggml's CPU device: the graphs are the
ones the GPU computes, and CI machines have no GPU.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from _tiny_gguf import write_gguf

from evsearch import llama_ggml, llama_probes

_LIBS = os.environ.get("EVSEARCH_TEST_GGML_DIR")
pytestmark = pytest.mark.skipif(not _LIBS, reason="set EVSEARCH_TEST_GGML_DIR to a llama.cpp folder")

_H, _HEAD, _PL, _V, _W = 64, 64, 32, 100, 64
_TEXT_MATRICES = {
    "attn_q": (4 * _HEAD, _H), "attn_k": (2 * _HEAD, _H), "attn_v": (2 * _HEAD, _H),
    "attn_output": (_H, 4 * _HEAD), "ffn_gate": (96, _H), "ffn_up": (96, _H), "ffn_down": (_H, 96),
    "inp_gate": (_PL, _H), "proj": (_H, _PL),
}
_AUDIO_MATRICES = {
    "ffn_up": (128, _W), "ffn_down": (_W, 128), "ffn_up_1": (128, _W), "ffn_down_1": (_W, 128),
    "attn_q": (_W, _W), "attn_k": (_W, _W), "attn_v": (_W, _W), "attn_out": (_W, _W),
    "conv_pw1": (2 * _W, _W), "conv_pw2": (_W, _W),
}


@pytest.fixture(scope="module")
def files(tmp_path_factory) -> tuple[Path, Path]:
    rng = np.random.default_rng(0)

    def rand(*shape, scale=None):
        scale = scale if scale is not None else 1.0 / np.sqrt(shape[-1])
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    def norm(n):
        return rng.uniform(0.5, 1.5, n).astype(np.float32)

    tmp = tmp_path_factory.mktemp("ggml")
    text = {
        "token_embd.weight": (rand(_V, _H), 0),
        "per_layer_model_proj.weight": (rand(3 * _PL, _H), 30),
        "per_layer_proj_norm.weight": (norm(_PL), 0),
    }
    for il in range(3):
        for name in llama_probes.TextTap._NAMES:
            if name in _TEXT_MATRICES:
                value = rand(*_TEXT_MATRICES[name])
            else:
                value = norm(_HEAD if name in ("attn_q_norm", "attn_k_norm") else _H)
            text[f"blk.{il}.{name}.weight"] = (value, 0)
    meta = {
        "general.architecture": "gemma-embedding2",
        "gemma-embedding2.attention.sliding_window": 16,
        "gemma-embedding2.rope.freq_base_swa": 10000.0,
    }
    write_gguf(tmp / "text.gguf", meta, text)

    audio = {
        "a.conv1d.0.weight": (rand(32, 1, 3, 3, scale=0.3), 0), "a.conv1d.0.norm.weight": (norm(32), 0),
        "a.conv1d.1.weight": (rand(4, 32, 3, 3, scale=0.1), 0), "a.conv1d.1.norm.weight": (norm(4), 0),
        "a.input_projection.weight": (rand(_W, 128), 0), "a.pre_encode.out.weight": (rand(96, _W), 0),
        "a.pre_encode.out.bias": (rand(96, scale=0.1), 0),
    }
    for il in range(2):
        blk = f"a.blk.{il}."
        for name, shape in _AUDIO_MATRICES.items():
            audio[f"{blk}{name}.weight"] = (rand(*shape), 0)
        for name in llama_ggml._AUDIO_NORMS:
            audio[f"{blk}{name}.weight"] = (norm(_W), 0)
        audio[blk + "per_dim_scale.weight"] = (norm(16), 0)
        audio[blk + "attn_k_rel.weight"] = (rand(_W, _W), 0)
        audio[blk + "conv_dw.weight"] = (rand(_W, 5), 0)
        for name, value in (("input_min", -0.8), ("input_max", 0.8), ("output_min", -0.3), ("output_max", 0.3)):
            audio[f"{blk}ffn_up.{name}"] = (np.array([value], np.float32), 0)
    write_gguf(tmp / "audio.gguf", {"general.architecture": "clip"}, audio)
    return tmp / "text.gguf", tmp / "audio.gguf"


@pytest.fixture(scope="module")
def device() -> llama_ggml.Device:
    return llama_ggml.Device(_LIBS, kinds=(llama_ggml._CPU,))


def test_text_layers_match_numpy(files, device) -> None:
    gguf = llama_probes.Gguf(files[0])
    reference, ours = llama_probes.TextTap(gguf, 2), llama_ggml.TextTap(device, gguf, 2)
    rng = np.random.default_rng(1)
    for length in (1, 7, 8, 9, 40, 300):  # around and past the sliding window of 8
        ids = rng.integers(0, _V, length)
        # ggml's CPU backend looks GELU up in a 16-bit table, hence the looser tolerance.
        np.testing.assert_allclose(ours(ids), reference(ids), rtol=5e-3, atol=0.1)
    ours.close()


def test_audio_tower_matches_numpy(files, device) -> None:
    gguf = llama_probes.Gguf(files[1])
    reference, ours = llama_probes.AudioTower(gguf), llama_ggml.AudioTower(device, gguf)
    rng = np.random.default_rng(2)
    for length in (1, 5, 47, 48, 49, 731):  # around the attention blocks of 12 frames (48 inputs)
        mel = rng.standard_normal((length + 3, 128)).astype(np.float32)
        mask = np.arange(length + 3) < length
        expected, got = reference(mel, mask), ours(mel, mask)
        assert got.shape == expected.shape
        np.testing.assert_allclose(got, expected, rtol=1e-3, atol=1e-4)
    ours.close()


def test_a_failing_gpu_falls_back_to_numpy(files, device, monkeypatch) -> None:
    gguf = llama_probes.Gguf(files[1])
    probe = llama_ggml.OnGpu(device, llama_ggml.AudioTower, llama_probes.AudioTower, gguf)
    monkeypatch.setattr(llama_ggml.AudioTower, "_build", lambda *_: (_ for _ in ()).throw(RuntimeError("boom")))
    mel = np.random.default_rng(3).standard_normal((97, 128)).astype(np.float32)
    mask = np.ones(97, bool)
    np.testing.assert_array_equal(probe(mel, mask), llama_probes.AudioTower(gguf)(mel, mask))
