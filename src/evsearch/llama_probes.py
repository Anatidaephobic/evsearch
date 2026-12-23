"""The inner layers the probes read, for the llama.cpp backend.

The language, speech and music probes read the output of text layer 2 and of the audio
tower, and ``llama-server`` returns neither. This module runs just those parts again in
NumPy, from the GGUF files llama.cpp already uses: nothing extra to download and no
PyTorch. It follows the PyTorch model (``transformers`` EmbeddingGemma 2). With a GPU,
:mod:`evsearch.llama_ggml` runs the same steps there; this is its reference and fallback.

Cost when this runs (no GPU): the three text layers are small (a few tens of MB of weights,
kept in memory once used). The audio tower is not: its weights are turned into floats one at
a time on every run instead of being kept (about 1 GB), so audio takes noticeably longer to
index than the embedding alone.
"""

from __future__ import annotations

import mmap
import struct
from pathlib import Path
from typing import Any, Optional

import numpy as np

_F32, _F16, _Q8_0, _BF16 = 0, 1, 8, 30
_Q8_BLOCK = np.dtype([("d", "<f2"), ("q", "i1", 32)])
# GGUF metadata value types with a fixed size: id -> struct format.
_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?",
            10: "<Q", 11: "<q", 12: "<d"}
_STRING, _ARRAY = 8, 9
_EPS = 1e-6


class Gguf:
    """Read-only, memory-mapped access to the tensors of one GGUF file."""

    def __init__(self, path: Path | str) -> None:
        with open(path, "rb") as fh:
            self._map = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
        buf = self._map
        if buf[:4] != b"GGUF":
            raise ValueError(f"Not a GGUF file: {path}")
        pos = 4
        _version, n_tensors, n_kv = struct.unpack_from("<IQQ", buf, pos)
        pos += 20

        def string(at: int) -> tuple[str, int]:
            (n,) = struct.unpack_from("<Q", buf, at)
            return buf[at + 8 : at + 8 + n].decode("utf-8", "replace"), at + 8 + n

        def skip(kind: int, at: int) -> int:
            if kind == _STRING:
                return at + 8 + struct.unpack_from("<Q", buf, at)[0]
            if kind == _ARRAY:
                item, n = struct.unpack_from("<IQ", buf, at)
                at += 12
                if item in _SCALARS:
                    return at + n * struct.calcsize(_SCALARS[item])
                for _ in range(n):
                    at = skip(item, at)
                return at
            return at + struct.calcsize(_SCALARS[kind])

        self.meta: dict[str, Any] = {}
        for _ in range(n_kv):
            key, pos = string(pos)
            (kind,) = struct.unpack_from("<I", buf, pos)
            pos += 4
            if kind in _SCALARS:
                self.meta[key] = struct.unpack_from(_SCALARS[kind], buf, pos)[0]
            pos = skip(kind, pos)

        entries = []
        for _ in range(n_tensors):
            name, pos = string(pos)
            (n_dims,) = struct.unpack_from("<I", buf, pos)
            dims = struct.unpack_from(f"<{n_dims}Q", buf, pos + 4)
            pos += 4 + 8 * n_dims
            kind, offset = struct.unpack_from("<IQ", buf, pos)
            pos += 12
            entries.append((name, tuple(reversed(dims)), kind, offset))
        align = int(self.meta.get("general.alignment", 32))
        start = (pos + align - 1) // align * align
        self._tensors = {name: (shape, kind, start + offset) for name, shape, kind, offset in entries}

    def __contains__(self, name: str) -> bool:
        return name in self._tensors

    def shape(self, name: str) -> tuple[int, ...]:
        return self._tensors[name][0]

    def _floats(self, kind: int, offset: int, count: int) -> np.ndarray:
        if kind == _F32:
            return np.frombuffer(self._map, "<f4", count, offset).astype(np.float32)
        if kind == _F16:
            return np.frombuffer(self._map, "<f2", count, offset).astype(np.float32)
        if kind == _BF16:
            bits = np.frombuffer(self._map, "<u2", count, offset).astype(np.uint32)
            bits <<= 16
            return bits.view(np.float32)
        if kind == _Q8_0:
            blocks = np.frombuffer(self._map, _Q8_BLOCK, count // 32, offset)
            out = blocks["q"].astype(np.float32)
            out *= blocks["d"].astype(np.float32)[:, None]
            return out.reshape(-1)
        raise ValueError(f"Unsupported GGUF tensor type {kind}")

    def get(self, name: str) -> np.ndarray:
        """A tensor as float32, shaped like the PyTorch weight."""
        shape, kind, offset = self._tensors[name]
        return self._floats(kind, offset, int(np.prod(shape))).reshape(shape)

    def rows(self, name: str, rows: np.ndarray) -> np.ndarray:
        """Some rows of a matrix, without reading the rest."""
        shape, kind, offset = self._tensors[name]
        width = shape[-1]
        size = width // 32 * _Q8_BLOCK.itemsize if kind == _Q8_0 else width * (4 if kind == _F32 else 2)
        return np.stack([self._floats(kind, offset + int(r) * size, width) for r in rows])

    def row_range(self, name: str, first: int, last: int) -> np.ndarray:
        return self.rows(name, np.arange(first, last))

    def raw(self, name: str) -> tuple[int, tuple[int, ...], np.ndarray]:
        """A tensor as stored: its type, shape and bytes."""
        shape, kind, offset = self._tensors[name]
        count = int(np.prod(shape))
        size = count // 32 * _Q8_BLOCK.itemsize if kind == _Q8_0 else count * (4 if kind == _F32 else 2)
        return kind, shape, np.frombuffer(self._map, np.uint8, size, offset)


def _rms(x: np.ndarray, weight: Optional[np.ndarray] = None) -> np.ndarray:
    scale = np.mean(x * x, axis=-1, keepdims=True)
    scale += _EPS
    np.sqrt(scale, out=scale)
    out = x / scale
    if weight is not None:
        out *= weight
    return out


def _softmax(x: np.ndarray) -> np.ndarray:
    x -= x.max(axis=-1, keepdims=True)
    np.exp(x, out=x)
    x /= x.sum(axis=-1, keepdims=True)
    return x


def _gelu_tanh(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(np.float32(np.sqrt(2.0 / np.pi)) * (x + np.float32(0.044715) * x * x * x)))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):  # a very negative value overflows exp() and correctly gives 0
        return 1.0 / (1.0 + np.exp(-x))


# --- text ------------------------------------------------------------------------------------------

class TextTap:
    """EmbeddingGemma 2's text model up to and including layer ``tap_layer``."""

    _NAMES = (
        "attn_norm", "attn_q", "attn_k", "attn_v", "attn_output", "attn_q_norm", "attn_k_norm",
        "post_attention_norm", "ffn_norm", "ffn_gate", "ffn_up", "ffn_down", "post_ffw_norm",
        "inp_gate", "proj", "post_norm", "layer_output_scale",
    )

    def __init__(self, gguf: Gguf, tap_layer: int) -> None:
        self.gguf = gguf
        meta = gguf.meta
        prefix = meta.get("general.architecture", "gemma-embedding2")
        # llama.cpp stores the whole window (both sides); PyTorch's is one side of it. Every
        # layer the probes tap is a sliding-window layer (full attention starts at layer 5).
        self.window = int(meta[f"{prefix}.attention.sliding_window"]) // 2
        self.theta = float(meta.get(f"{prefix}.rope.freq_base_swa", 10000.0))
        self.hidden = gguf.shape("token_embd.weight")[1]
        per_layer = gguf.shape("per_layer_proj_norm.weight")[0]
        ple_norm = gguf.get("per_layer_proj_norm.weight")
        self.layers: list[dict[str, np.ndarray]] = []
        for il in range(tap_layer + 1):
            layer = {n: gguf.get(f"blk.{il}.{n}.weight") for n in self._NAMES}
            layer["ple_in"] = gguf.row_range("per_layer_model_proj.weight", il * per_layer, (il + 1) * per_layer)
            layer["ple_norm"] = ple_norm
            self.layers.append(layer)

    def __call__(self, ids: np.ndarray) -> np.ndarray:
        """Hidden states ``(tokens, hidden)`` for one unpadded sequence of token ids."""
        ids = np.asarray(ids).reshape(-1)
        n = ids.size
        x = self.gguf.rows("token_embd.weight", ids) * np.float32(np.sqrt(self.hidden))
        ple = [
            _rms((x @ layer["ple_in"].T) * np.float32(self.hidden**-0.5), layer["ple_norm"])
            for layer in self.layers
        ]
        for layer, per_token in zip(self.layers, ple):
            head = layer["attn_q_norm"].shape[0]
            h = _rms(x, layer["attn_norm"])
            q = _rms((h @ layer["attn_q"].T).reshape(n, -1, head), layer["attn_q_norm"])
            k = _rms((h @ layer["attn_k"].T).reshape(n, -1, head), layer["attn_k_norm"])
            v = _rms((h @ layer["attn_v"].T).reshape(n, -1, head))
            q = self._rotate(q).transpose(1, 0, 2)  # (heads, tokens, head)
            k = self._rotate(k).transpose(1, 0, 2)
            v = v.transpose(1, 0, 2)
            groups = q.shape[0] // k.shape[0]
            k, v = np.repeat(k, groups, axis=0), np.repeat(v, groups, axis=0)

            # In blocks, so that a long text doesn't need a tokens-by-tokens table.
            out = np.empty_like(q)
            step = max(1, self.window)
            for start in range(0, n, step):
                end = min(start + step, n)
                lo, hi = max(0, start - self.window), min(n, end + self.window)
                scores = q[:, start:end] @ k[:, lo:hi].transpose(0, 2, 1)
                distance = np.abs(np.arange(start, end)[:, None] - np.arange(lo, hi)[None, :])
                scores[:, distance > self.window] = -np.inf
                out[:, start:end] = _softmax(scores) @ v[:, lo:hi]
            attn = out.transpose(1, 0, 2).reshape(n, -1) @ layer["attn_output"].T
            x = x + _rms(attn, layer["post_attention_norm"])

            h = _rms(x, layer["ffn_norm"])
            h = (_gelu_tanh(h @ layer["ffn_gate"].T) * (h @ layer["ffn_up"].T)) @ layer["ffn_down"].T
            x = x + _rms(h, layer["post_ffw_norm"])

            h = _gelu_tanh(x @ layer["inp_gate"].T) * per_token
            x = x + _rms(h @ layer["proj"].T, layer["post_norm"])
            x = x * layer["layer_output_scale"]
        return x.astype(np.float32, copy=False)

    def _rotate(self, states: np.ndarray) -> np.ndarray:
        """Rotary position embedding on ``(tokens, heads, head)``."""
        head = states.shape[-1]
        inv = 1.0 / (self.theta ** (np.arange(0, head, 2, dtype=np.float32) / head))
        angle = np.arange(states.shape[0], dtype=np.float32)[:, None] * inv
        cos = np.cos(angle)[:, None, :]
        sin = np.sin(angle)[:, None, :]
        a, b = states[..., : head // 2], states[..., head // 2 :]
        return np.concatenate([a * cos - b * sin, b * cos + a * sin], axis=-1)


# --- audio -----------------------------------------------------------------------------------------

# Chunked attention, fixed for every Gemma 4 audio tower: each block of 12 frames is given itself
# and the 12 frames before it, and each frame attends to itself and the 11 before it.
_CHUNK, _PAST, _SOFTCAP = 12, 12, 50.0


def relative_table(width: int) -> np.ndarray:
    """Sines and cosines of the relative distances 12..0, for a ``width``-wide audio model."""
    count = width // 2
    step = np.log(10000.0) / max(count - 1, 1)
    inv = np.exp(np.arange(count, dtype=np.float32) * np.float32(-step))
    angle = np.arange(_PAST, -1, -1, dtype=np.float32)[:, None] * inv
    return np.concatenate([np.sin(angle), np.cos(angle)], axis=-1)


class AudioTower:
    """EmbeddingGemma 2's audio tower: log-mel frames to 1536-wide frames at 25 Hz.

    Weights are read from the file as each step needs them and freed afterwards.
    """

    def __init__(self, gguf: Gguf) -> None:
        self.gguf = gguf
        self.n_layers = 0
        while f"a.blk.{self.n_layers}.attn_q.weight" in gguf:
            self.n_layers += 1
        if not self.n_layers:
            raise ValueError("This file has no audio tower")

    def _linear(self, x: np.ndarray, name: str) -> np.ndarray:
        g = self.gguf
        if f"{name}.input_min" in g:
            x = np.clip(x, g.get(f"{name}.input_min")[0], g.get(f"{name}.input_max")[0])
        y = x @ g.get(f"{name}.weight").T
        if f"{name}.bias" in g:
            y += g.get(f"{name}.bias")
        if f"{name}.output_min" in g:
            np.clip(y, g.get(f"{name}.output_min")[0], g.get(f"{name}.output_max")[0], out=y)
        return y

    def _norm(self, x: np.ndarray, name: str) -> np.ndarray:
        return _rms(x, self.gguf.get(f"{name}.weight"))

    def _subsample(self, mel: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, int]:
        x = mel[None].astype(np.float32)  # (channels, time, frequency)
        for i in range(2):
            x = x * mask[None, :, None]
            x = self._conv(x, self.gguf.get(f"a.conv1d.{i}.weight"))
            mean = x.mean(axis=0, keepdims=True)
            var = np.mean((x - mean) ** 2, axis=0, keepdims=True)
            x = (x - mean) / np.sqrt(var + _EPS)
            x *= self.gguf.get(f"a.conv1d.{i}.norm.weight")[:, None, None]
            np.maximum(x, 0.0, out=x)
            mask = mask[::2]
        channels, time, freq = x.shape
        x = x.transpose(1, 2, 0).reshape(time, freq * channels)
        return x @ self.gguf.get("a.input_projection.weight").T, int(mask.sum())

    @staticmethod
    def _conv(x: np.ndarray, weight: np.ndarray) -> np.ndarray:
        """3x3 convolution, stride 2, one frame of zero padding, on ``(channels, time, freq)``."""
        padded = np.pad(x, ((0, 0), (1, 1), (1, 1)))
        patches = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(1, 2))[:, ::2, ::2]
        channels, time, freq = patches.shape[:3]
        flat = patches.transpose(1, 2, 0, 3, 4).reshape(time * freq, channels * 9)
        out = flat @ weight.reshape(weight.shape[0], -1).T
        return out.T.reshape(weight.shape[0], time, freq)

    def _feed_forward(self, x: np.ndarray, blk: str, suffix: str) -> np.ndarray:
        h = self._norm(x, f"{blk}.ffn_norm{suffix}")
        h = self._linear(h, f"{blk}.ffn_up{suffix}")
        h *= _sigmoid(h)  # SiLU
        h = self._linear(h, f"{blk}.ffn_down{suffix}")
        h = self._norm(h, f"{blk}.ffn_post_norm{suffix}")
        return x + 0.5 * h

    def _attention(self, x: np.ndarray, blk: str) -> np.ndarray:
        n = x.shape[0]
        scale = self.gguf.get(f"{blk}.per_dim_scale.weight")  # softplus applied by the converter
        head = scale.shape[0]
        q = self._linear(x, f"{blk}.attn_q").reshape(n, -1, head)
        k = self._linear(x, f"{blk}.attn_k").reshape(n, -1, head)
        v = self._linear(x, f"{blk}.attn_v").reshape(n, -1, head)
        heads = q.shape[1]
        q = q * (np.float32(head**-0.5 / np.log(2.0)) * scale)
        k = k * np.float32(np.log(1.0 + np.e) / np.log(2.0))

        blocks = (n + _CHUNK - 1) // _CHUNK
        span = _CHUNK + _PAST
        q = np.pad(q, ((0, blocks * _CHUNK - n), (0, 0), (0, 0)))
        q = q.reshape(blocks, _CHUNK, heads, head).transpose(2, 0, 1, 3)  # (heads, blocks, chunk, head)
        pad = ((_PAST, _CHUNK - 1), (0, 0), (0, 0))
        take = np.arange(blocks)[:, None] * _CHUNK + np.arange(span)[None, :]  # (blocks, span)
        k = np.pad(k, pad)[take].transpose(2, 0, 1, 3)  # (heads, blocks, span, head)
        v = np.pad(v, pad)[take].transpose(2, 0, 1, 3)
        scores = q @ k.transpose(0, 1, 3, 2)  # (heads, blocks, chunk, span)

        # Relative positions, as sines and cosines of the distance 12..0.
        table = relative_table(x.shape[1])
        rel = (table @ self.gguf.get(f"{blk}.attn_k_rel.weight").T).reshape(_PAST + 1, heads, head)
        flat = q.reshape(heads, blocks * _CHUNK, head) @ rel.transpose(1, 2, 0)  # (heads, frames, 13)
        flat = flat.reshape(heads, blocks, _CHUNK, _PAST + 1)
        flat = np.pad(flat, ((0, 0), (0, 0), (0, 0), (0, span - _PAST)))
        flat = flat.reshape(heads, blocks, _CHUNK * (span + 1))[..., : _CHUNK * span]
        scores += flat.reshape(heads, blocks, _CHUNK, span)

        scores = np.float32(_SOFTCAP) * np.tanh(scores / np.float32(_SOFTCAP))
        query = np.arange(blocks)[:, None] * _CHUNK + np.arange(_CHUNK)[None, :]  # (blocks, chunk)
        key = take - _PAST  # (blocks, span), negative before the clip starts
        seen = (key[:, None, :] >= 0) & (key[:, None, :] <= query[:, :, None]) & (
            key[:, None, :] > query[:, :, None] - _PAST
        )
        scores = np.where(seen[None], scores, np.float32(-1e9))
        out = _softmax(scores) @ v  # (heads, blocks, chunk, head)
        out = out.transpose(1, 2, 0, 3).reshape(blocks * _CHUNK, heads * head)[:n]
        return self._linear(out, f"{blk}.attn_out")

    def _convolution(self, x: np.ndarray, blk: str) -> np.ndarray:
        # llama.cpp's converter crosses these names: "conv_norm" is the norm before the module
        # (PyTorch's pre_layer_norm) and "norm_conv" the one after the convolution (conv_norm).
        h = self._linear(self._norm(x, f"{blk}.conv_norm"), f"{blk}.conv_pw1")
        half = h.shape[1] // 2
        h = h[:, :half] * _sigmoid(h[:, half:])
        weight = self.gguf.get(f"{blk}.conv_dw.weight")  # (channels, kernel)
        kernel = weight.shape[1]
        padded = np.pad(h, ((kernel - 1, 0), (0, 0)))
        y = np.zeros_like(h)
        for i in range(kernel):
            y += padded[i : i + h.shape[0]] * weight[:, i]
        y = self._norm(y, f"{blk}.norm_conv")
        y *= _sigmoid(y)
        return x + self._linear(y, f"{blk}.conv_pw2")

    def __call__(self, mel: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """``(frames, 1536)`` for one clip's ``(time, mel)`` features and validity mask."""
        x, n = self._subsample(mel, np.asarray(mask, dtype=bool))
        # Everything after this looks only backwards, so trailing padding can simply go.
        x = x[:n]
        if not n:
            return np.zeros((0, self.gguf.shape("a.pre_encode.out.weight")[0]), dtype=np.float32)
        for il in range(self.n_layers):
            blk = f"a.blk.{il}"
            x = self._feed_forward(x, blk, "")
            h = self._attention(self._norm(x, f"{blk}.attn_pre_norm"), blk)
            x = x + self._norm(h, f"{blk}.attn_post_norm")
            x = self._convolution(x, blk)
            x = self._feed_forward(x, blk, "_1")
            x = self._norm(x, f"{blk}.ln2")
        return self._linear(x, "a.pre_encode.out").astype(np.float32, copy=False)


def audio_features(waveform: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Log-mel features and their mask, from the same extractor the PyTorch processor uses."""
    from transformers import Gemma4AudioFeatureExtractor

    # As a list of one clip: the extractor fails on a bare 1-D array.
    out = Gemma4AudioFeatureExtractor()(
        [np.asarray(waveform, dtype=np.float32)], sampling_rate=16000, return_tensors="np",
    )
    return np.asarray(out["input_features"][0]), np.asarray(out["input_features_mask"][0])
