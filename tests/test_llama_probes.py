"""The probes on the llama.cpp backend: GGUF reading, and the same layers and tags as PyTorch."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from _tiny_gguf import write_gguf

from evsearch import llama_probes


def test_gguf_reader(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    values = rng.standard_normal((5, 64)).astype(np.float32)
    path = write_gguf(
        tmp_path / "a.gguf",
        {"general.architecture": "x", "x.count": 7, "x.theta": 1.5, "x.words": ["a", "bb"], "x.after": 3},
        {name: (values, kind) for name, kind in (("f32", 0), ("f16", 1), ("q8", 8), ("bf16", 30))},
    )
    gguf = llama_probes.Gguf(path)
    assert gguf.meta["x.count"] == 7 and gguf.meta["x.theta"] == 1.5 and gguf.meta["x.after"] == 3
    for name, tolerance in (("f32", 0), ("f16", 1e-2), ("q8", 3e-2), ("bf16", 3e-2)):
        assert gguf.shape(name) == (5, 64)
        np.testing.assert_allclose(gguf.get(name), values, atol=tolerance)
        np.testing.assert_array_equal(gguf.rows(name, np.array([3, 0])), gguf.get(name)[[3, 0]])


# --- against PyTorch ---------------------------------------------------------------------------

_TEXT_NAMES = {
    "input_layernorm": "attn_norm", "self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k",
    "self_attn.v_proj": "attn_v", "self_attn.o_proj": "attn_output", "self_attn.q_norm": "attn_q_norm",
    "self_attn.k_norm": "attn_k_norm", "post_attention_layernorm": "post_attention_norm",
    "pre_feedforward_layernorm": "ffn_norm", "mlp.gate_proj": "ffn_gate", "mlp.up_proj": "ffn_up",
    "mlp.down_proj": "ffn_down", "post_feedforward_layernorm": "post_ffw_norm",
    "ple_block.per_layer_input_gate": "inp_gate", "ple_block.per_layer_projection": "proj",
    "ple_block.post_per_layer_input_norm": "post_norm",
}
_AUDIO_NAMES = {
    "feed_forward1.pre_layer_norm": "ffn_norm", "feed_forward1.ffw_layer_1": "ffn_up",
    "feed_forward1.ffw_layer_2": "ffn_down", "feed_forward1.post_layer_norm": "ffn_post_norm",
    "feed_forward2.pre_layer_norm": "ffn_norm_1", "feed_forward2.ffw_layer_1": "ffn_up_1",
    "feed_forward2.ffw_layer_2": "ffn_down_1", "feed_forward2.post_layer_norm": "ffn_post_norm_1",
    "norm_pre_attn": "attn_pre_norm", "self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k",
    "self_attn.v_proj": "attn_v", "self_attn.post": "attn_out", "self_attn.relative_k_proj": "attn_k_rel",
    "norm_post_attn": "attn_post_norm", "lconv1d.pre_layer_norm": "conv_norm",  # crossed, as the converter does
    "lconv1d.linear_start": "conv_pw1", "lconv1d.depthwise_conv1d": "conv_dw",
    "lconv1d.conv_norm": "norm_conv", "lconv1d.linear_end": "conv_pw2", "norm_out": "ln2",
}
_WORDS = "the cat and the dog is in that photo of a song hello world bom dia obrigado gato".split()


def _export(model, tmp: Path) -> tuple[Path, Path]:
    """The two GGUF files llama.cpp's converter would make from ``model`` (probe tensors only)."""
    import torch.nn.functional as F

    state = {k: v.detach().float().numpy() for k, v in model.state_dict().items()}
    text_config = model.config.text_config
    meta = {
        "general.architecture": "gemma-embedding2",
        "gemma-embedding2.attention.sliding_window": 2 * text_config.sliding_window,
        "gemma-embedding2.rope.freq_base_swa": float(
            text_config.rope_parameters["sliding_attention"]["rope_theta"]
        ),
    }
    text = {
        "token_embd.weight": (state["language_model.embed_tokens.weight"], 0),
        "per_layer_model_proj.weight": (state["language_model.ple.per_layer_model_projection.weight"], 0),
        "per_layer_proj_norm.weight": (state["language_model.ple.per_layer_projection_norm.weight"], 0),
    }
    for il, layer in enumerate(model.language_model.layers):
        prefix = f"language_model.layers.{il}"
        for hf, name in _TEXT_NAMES.items():
            text[f"blk.{il}.{name}.weight"] = (state[f"{prefix}.{hf}.weight"], 0)
        text[f"blk.{il}.layer_output_scale.weight"] = (layer.layer_scalar.detach().float().numpy(), 0)

    tower = model.audio_tower
    audio = {
        "a.input_projection.weight": (state["audio_tower.subsample_conv_projection.input_proj_linear.weight"], 0),
        "a.pre_encode.out.weight": (state["audio_tower.output_proj.weight"], 0),
        "a.pre_encode.out.bias": (state["audio_tower.output_proj.bias"], 0),
    }
    for i in range(2):
        prefix = f"audio_tower.subsample_conv_projection.layer{i}"
        audio[f"a.conv1d.{i}.weight"] = (state[f"{prefix}.conv.weight"], 0)
        audio[f"a.conv1d.{i}.norm.weight"] = (state[f"{prefix}.norm.weight"], 0)
    for il, layer in enumerate(tower.layers):
        blk = f"a.blk.{il}"
        modules = dict(layer.named_modules())
        for hf, name in _AUDIO_NAMES.items():
            module = modules[hf]
            linear = getattr(module, "linear", module)
            weight = linear.weight.detach().float().numpy()
            if name == "conv_dw":
                weight = weight.reshape(weight.shape[0], weight.shape[2])
            audio[f"{blk}.{name}.weight"] = (weight, 0)
            for clamp in ("input_min", "input_max", "output_min", "output_max"):
                if hasattr(module, clamp):
                    value = float(getattr(module, clamp))
                    audio[f"{blk}.{name}.{clamp}"] = (np.array([value], dtype=np.float32), 0)
        scale = F.softplus(layer.self_attn.per_dim_scale).detach().float().numpy()
        audio[f"{blk}.per_dim_scale.weight"] = (scale, 0)
    return write_gguf(tmp / "model.gguf", meta, text), write_gguf(tmp / "mmproj.gguf", meta, audio)


@pytest.fixture(scope="module")
def tiny(tmp_path_factory: pytest.TempPathFactory):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from _tiny_torch_model import build_tiny_checkpoint
    from transformers import EmbeddingGemma2Model

    tmp = tmp_path_factory.mktemp("tiny")
    checkpoint = build_tiny_checkpoint(tmp / "model")
    model = EmbeddingGemma2Model.from_pretrained(checkpoint, dtype=torch.float32).eval()
    # A fresh model's norm weights are all ones, which would hide two swapped by name.
    for name, weight in model.named_parameters():
        if "norm" in name and weight.ndim == 1:
            torch.nn.init.uniform_(weight, 0.5, 1.5)
    # Random weights are small, so give the clamps something to do where the model has them.
    for layer in model.audio_tower.layers:
        linear = layer.feed_forward1.ffw_layer_1
        if hasattr(linear, "output_max"):
            linear.input_min.fill_(-0.8)
            linear.input_max.fill_(0.8)
            linear.output_min.fill_(-0.1)
            linear.output_max.fill_(0.1)
    checkpoint = tmp / "clamped"
    model.save_pretrained(checkpoint)
    for extra in (tmp / "model").iterdir():
        if not (checkpoint / extra.name).exists():
            (checkpoint / extra.name).write_bytes(extra.read_bytes())
    text_gguf, audio_gguf = _export(model, tmp)
    return model, checkpoint, text_gguf, audio_gguf


def test_text_layers_match_pytorch(tiny) -> None:
    import torch

    model, _checkpoint, text_gguf, _ = tiny
    tap = llama_probes.TextTap(llama_probes.Gguf(text_gguf), 2)
    seen: list[np.ndarray] = []
    hook = model.language_model.layers[2].register_forward_hook(
        lambda _m, _i, out: seen.append((out[0] if isinstance(out, tuple) else out).numpy().copy())
    )
    rng = np.random.default_rng(1)
    try:
        for length in (1, 7, 40):  # past the sliding window of 8
            ids = rng.integers(0, model.config.text_config.vocab_size, length)
            seen.clear()
            with torch.inference_mode():
                model.language_model(input_ids=torch.as_tensor(ids[None]))
            np.testing.assert_allclose(tap(ids), seen[0][0], rtol=1e-3, atol=1e-4)
    finally:
        hook.remove()


@pytest.mark.parametrize("seconds", [0.5, 2.0, 7.3])
def test_audio_tower_matches_pytorch(tiny, seconds: float) -> None:
    import torch

    model, _checkpoint, _, audio_gguf = tiny
    rng = np.random.default_rng(2)
    wave = (0.2 * rng.standard_normal(int(16000 * seconds))).astype(np.float32)
    mel, mask = llama_probes.audio_features(wave)
    with torch.inference_mode():
        out = model.audio_tower(torch.as_tensor(mel[None]), torch.as_tensor(mask[None]), return_dict=True)
    n = int(out.attention_mask.sum())
    frames = llama_probes.AudioTower(llama_probes.Gguf(audio_gguf))(mel, mask)
    assert frames.shape == (n, 1536)
    np.testing.assert_allclose(frames, out.last_hidden_state[0, :n].numpy(), rtol=1e-3, atol=1e-4)


class _FakeServer:
    """Stands in for llama-server: only the embedding numbers are made up."""

    media_marker = "<__media__>"
    running = True

    def embed_token_ids(self, sequences):
        return np.ones((len(sequences), 768), dtype=np.float32)

    def embed_media(self, _prompt, _media):
        return np.ones((1, 768), dtype=np.float32)

    def stop(self) -> None:
        pass


def _without_runtime(probes):
    return [p.to_dict() for p in probes]


def _assert_same_tags(ours: list[dict], theirs: list[dict]) -> None:
    assert len(ours) == len(theirs)
    for a, b in zip(ours, theirs):
        assert a.keys() == b.keys()
        for key, value in a.items():
            if isinstance(value, float):
                assert value == pytest.approx(b[key], abs=2e-3), key
            elif isinstance(value, dict):
                assert value == pytest.approx(b[key], abs=2e-3), key
            else:
                assert value == b[key], key


def test_engine_tags_match_pytorch(tiny) -> None:
    from transformers import AutoTokenizer

    from evsearch import engine_llama, engine_torch
    from evsearch.engine_common import MultimodalItem

    _model, checkpoint, text_gguf, audio_gguf = tiny
    torch_engine = engine_torch.EmbeddingEngine(str(checkpoint), device="cpu", dtype="fp32")
    llama = engine_llama.EmbeddingEngine(str(checkpoint))
    llama._server = llama._model = _FakeServer()
    llama._tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    llama._gguf = {"model": text_gguf, "mmproj": audio_gguf}
    llama._active_mode = "all"

    rng = np.random.default_rng(3)
    texts = [" ".join(rng.choice(_WORDS, size=n)) for n in (3, 30, 200)]
    wave = (0.2 * rng.standard_normal(16000 * 3)).astype(np.float32)
    silence = np.zeros(16000, dtype=np.float32)

    for engine in (torch_engine, llama):
        engine.embed_texts(texts, task="Document")
    _assert_same_tags(_without_runtime(llama.last_text_probes), _without_runtime(torch_engine.last_text_probes))

    items = [MultimodalItem(audio=[wave]), MultimodalItem(audio=[silence])]
    for engine in (torch_engine, llama):
        engine.embed_items(items)
    _assert_same_tags(_without_runtime(llama.last_audio_probes), _without_runtime(torch_engine.last_audio_probes))

    _assert_same_tags(
        _without_runtime(llama.classify_text(texts)), _without_runtime(torch_engine.classify_text(texts))
    )
    _assert_same_tags(
        _without_runtime(llama.classify_audio([wave])), _without_runtime(torch_engine.classify_audio([wave]))
    )

    llama.embed_texts(["where is the cat"], task="SearchQuery")
    assert llama.last_text_probes == []  # searches don't pay for tags nothing reads
