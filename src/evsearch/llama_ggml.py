"""The probe layers of :mod:`evsearch.llama_probes`, run on the GPU.

llama.cpp's release folder ships the ``ggml`` libraries ``llama-server`` itself is built on.
This module calls them directly to run the same layers on the same GPU: nothing extra to
download. The NumPy code in :mod:`evsearch.llama_probes` is the reference for every step
here, and takes over if anything on this path fails.

The function signatures below are those of the pinned llama.cpp build
(``llama_runtime.LLAMA_BUILD``); check them when changing it.
"""

from __future__ import annotations

import ctypes as C
import logging
import os
import sys
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from . import llama_probes
from .llama_probes import _CHUNK, _EPS, _PAST, _SOFTCAP, Gguf

logger = logging.getLogger(__name__)

_F32, _F16, _Q8_0, _I32 = 0, 1, 8, 26
_MATRIX_TYPE = _Q8_0
_CPU, _GPU, _IGPU = 0, 1, 2
_NODES = 16384

_T = C.c_void_p  # every ggml object is an opaque pointer here
_I, _L, _Z, _B, _X = C.c_int, C.c_int64, C.c_size_t, C.c_bool, C.c_float


class _InitParams(C.Structure):
    _fields_ = [("mem_size", _Z), ("mem_buffer", C.c_void_p), ("no_alloc", _B)]


_SIGNATURES: dict[str, tuple[Any, tuple[Any, ...]]] = {
    "ggml_init": (_T, (_InitParams,)),
    "ggml_free": (None, (_T,)),
    "ggml_tensor_overhead": (_Z, ()),
    "ggml_graph_overhead_custom": (_Z, (_Z, _B)),
    "ggml_new_graph_custom": (_T, (_T, _Z, _B)),
    "ggml_graph_n_nodes": (_I, (_T,)),
    "ggml_graph_node": (_T, (_T, _I)),
    "ggml_build_forward_expand": (None, (_T, _T)),
    "ggml_set_input": (None, (_T,)),
    "ggml_set_output": (None, (_T,)),
    "ggml_new_tensor_1d": (_T, (_T, _I, _L)),
    "ggml_new_tensor_2d": (_T, (_T, _I, _L, _L)),
    "ggml_new_tensor_3d": (_T, (_T, _I, _L, _L, _L)),
    "ggml_new_tensor_4d": (_T, (_T, _I, _L, _L, _L, _L)),
    "ggml_mul_mat": (_T, (_T, _T, _T)),
    "ggml_add": (_T, (_T, _T, _T)),
    "ggml_sub": (_T, (_T, _T, _T)),
    "ggml_mul": (_T, (_T, _T, _T)),
    "ggml_scale": (_T, (_T, _T, _X)),
    "ggml_clamp": (_T, (_T, _T, _X, _X)),
    "ggml_rms_norm": (_T, (_T, _T, _X)),
    "ggml_norm": (_T, (_T, _T, _X)),
    "ggml_gelu": (_T, (_T, _T)),
    "ggml_silu": (_T, (_T, _T)),
    "ggml_sigmoid": (_T, (_T, _T)),
    "ggml_relu": (_T, (_T, _T)),
    "ggml_tanh": (_T, (_T, _T)),
    "ggml_soft_max": (_T, (_T, _T)),
    "ggml_cont": (_T, (_T, _T)),
    "ggml_reshape_2d": (_T, (_T, _T, _L, _L)),
    "ggml_reshape_3d": (_T, (_T, _T, _L, _L, _L)),
    "ggml_reshape_4d": (_T, (_T, _T, _L, _L, _L, _L)),
    "ggml_permute": (_T, (_T, _T, _I, _I, _I, _I)),
    "ggml_view_1d": (_T, (_T, _T, _L, _Z)),
    "ggml_view_2d": (_T, (_T, _T, _L, _L, _Z, _Z)),
    "ggml_view_3d": (_T, (_T, _T, _L, _L, _L, _Z, _Z, _Z)),
    "ggml_pad": (_T, (_T, _T, _I, _I, _I, _I)),
    "ggml_concat": (_T, (_T, _T, _T, _I)),
    "ggml_get_rows": (_T, (_T, _T, _T)),
    "ggml_im2col": (_T, (_T, _T, _T, _I, _I, _I, _I, _I, _I, _B, _I)),
    "ggml_backend_load_all_from_path": (None, (C.c_char_p,)),
    "ggml_backend_dev_by_type": (_T, (_I,)),
    "ggml_backend_dev_init": (_T, (_T, C.c_char_p)),
    "ggml_backend_dev_supports_op": (_B, (_T, _T)),
    "ggml_backend_dev_description": (C.c_char_p, (_T,)),
    "ggml_backend_get_default_buffer_type": (_T, (_T,)),
    "ggml_backend_alloc_ctx_tensors": (_T, (_T, _T)),
    "ggml_backend_buffer_free": (None, (_T,)),
    "ggml_backend_tensor_set": (None, (_T, C.c_void_p, _Z, _Z)),
    "ggml_backend_tensor_get": (None, (_T, C.c_void_p, _Z, _Z)),
    "ggml_backend_graph_compute": (_I, (_T, _T)),
    "ggml_gallocr_new": (_T, (_T,)),
    "ggml_gallocr_alloc_graph": (_B, (_T, _T)),
    "ggml_gallocr_free": (None, (_T,)),
}


class _Library:
    """The ggml functions, found across the libraries in one llama.cpp folder."""

    def __init__(self, folder: Path) -> None:
        if sys.platform == "win32":
            os.add_dll_directory(str(folder))
            names = ("ggml-base.dll", "ggml.dll")
        else:
            names = ("libggml-base.so", "libggml.so")
        libs = [C.CDLL(str(folder / name), mode=C.RTLD_GLOBAL) for name in names]
        for symbol, (restype, argtypes) in _SIGNATURES.items():
            for lib in libs:
                function = getattr(lib, symbol, None)
                if function is not None:
                    break
            else:
                raise RuntimeError(f"{symbol} is missing from the libraries in {folder}")
            function.restype, function.argtypes = restype, list(argtypes)
            setattr(self, symbol[len("ggml_"):], function)
        self.backend_load_all_from_path(str(folder).encode())


@lru_cache(maxsize=None)
def _library(folder: Path) -> _Library:
    return _Library(folder)


class Device:
    """One compute device, and the libraries that drive it."""

    def __init__(self, folder: Path | str, kinds: tuple[int, ...] = (_GPU, _IGPU)) -> None:
        self.g = g = _library(Path(folder))
        for kind in kinds:
            self.device = g.backend_dev_by_type(kind)
            if self.device:
                break
        else:
            raise RuntimeError("llama.cpp found no GPU")
        self.backend = g.backend_dev_init(self.device, None)
        if not self.backend:
            raise RuntimeError("llama.cpp couldn't open the GPU")
        self.name = (g.backend_dev_description(self.device) or b"").decode(errors="replace")
        self.lock = threading.Lock()  # one graph at a time on this backend
        self._allocator = None

    def context(self, tensors: int = _NODES) -> int:
        g = self.g
        size = g.tensor_overhead() * tensors + g.graph_overhead_custom(_NODES, False)
        ctx = g.init(_InitParams(size, None, True))
        if not ctx:
            raise MemoryError("ggml couldn't make a context")
        return ctx

    def run(self, build: Callable[["_Graph"], int], shape: tuple[int, ...]) -> np.ndarray:
        """Build a graph with ``build``, compute it, and read its float output back."""
        g = self.g
        with self.lock:
            ctx = self.context()
            try:
                graph = _Graph(g, ctx)
                out = build(graph)
                g.set_output(out)
                nodes = g.new_graph_custom(ctx, _NODES, False)
                g.build_forward_expand(nodes, out)
                for i in range(g.graph_n_nodes(nodes)):
                    if not g.backend_dev_supports_op(self.device, g.graph_node(nodes, i)):
                        raise RuntimeError("the GPU doesn't support one of the steps")
                if self._allocator is None:
                    self._allocator = g.gallocr_new(g.backend_get_default_buffer_type(self.backend))
                if not g.gallocr_alloc_graph(self._allocator, nodes):
                    raise MemoryError("not enough GPU memory")
                for tensor, data in graph.inputs:
                    g.backend_tensor_set(tensor, data.ctypes.data, 0, data.nbytes)
                status = g.backend_graph_compute(self.backend, nodes)
                if status != 0:
                    raise RuntimeError(f"ggml compute failed with status {status}")
                result = np.empty(shape, dtype=np.float32)
                g.backend_tensor_get(out, result.ctypes.data, 0, result.nbytes)
                return result
            finally:
                g.free(ctx)

    def release(self) -> None:
        """Give back the working memory."""
        with self.lock:
            if self._allocator is not None:
                self.g.gallocr_free(self._allocator)
                self._allocator = None


def _new_tensor(g: _Library, ctx: int, kind: int, shape: tuple[int, ...]) -> int:
    """A tensor for a NumPy-shaped array (ggml lists dimensions the other way round)."""
    make = (g.new_tensor_1d, g.new_tensor_2d, g.new_tensor_3d, g.new_tensor_4d)[len(shape) - 1]
    return make(ctx, kind, *reversed(shape))


class _Graph:
    """The inputs of one graph; ``g`` builds the steps in ``ctx``."""

    def __init__(self, g: _Library, ctx: int) -> None:
        self.g, self.ctx = g, ctx
        self.inputs: list[tuple[int, np.ndarray]] = []

    def input(self, data: np.ndarray, kind: int = _F32) -> int:
        data = np.ascontiguousarray(data, dtype=np.int32 if kind == _I32 else np.float32)
        tensor = _new_tensor(self.g, self.ctx, kind, data.shape)
        self.g.set_input(tensor)
        self.inputs.append((tensor, data))
        return tensor

    def __getattr__(self, op: str) -> Callable[..., int]:
        function = getattr(self.g, op)
        return lambda *args: function(self.ctx, *args)

    def rms(self, x: int, weight: Optional[int] = None) -> int:
        x = self.rms_norm(x, _EPS)
        return x if weight is None else self.mul(x, weight)

    def swap(self, x: int) -> int:
        """Swap the second and third dimensions, as a new contiguous tensor."""
        return self.cont(self.permute(x, 0, 2, 1, 3))


class _Weights:
    """Weights held in the GPU's memory."""

    def __init__(self, device: Device, arrays: dict[str, tuple[int, tuple[int, ...], np.ndarray]]) -> None:
        g = device.g
        self.g = g
        self.ctx = device.context(len(arrays) + 1)
        self.buffer = None
        self.tensors = {
            name: _new_tensor(g, self.ctx, kind, shape) for name, (kind, shape, _) in arrays.items()
        }
        self.buffer = g.backend_alloc_ctx_tensors(self.ctx, device.backend)
        if not self.buffer:
            g.free(self.ctx)
            self.ctx = None
            raise MemoryError("not enough GPU memory")
        for name, (_, _, data) in arrays.items():
            g.backend_tensor_set(self.tensors[name], data.ctypes.data, 0, data.nbytes)

    def __getitem__(self, name: str) -> int:
        return self.tensors[name]

    def __contains__(self, name: str) -> bool:
        return name in self.tensors

    def close(self) -> None:
        if self.ctx is not None:
            self.g.backend_buffer_free(self.buffer)
            self.g.free(self.ctx)
            self.ctx = None


def _floats(array: np.ndarray) -> tuple[int, tuple[int, ...], np.ndarray]:
    array = np.ascontiguousarray(array, dtype=np.float32)
    return _F32, array.shape, array


def _matrix(gguf: Gguf, name: str) -> tuple[int, tuple[int, ...], np.ndarray]:
    """A matrix weight for ``mul_mat``, stored as ``_MATRIX_TYPE``."""
    if _MATRIX_TYPE == _Q8_0:
        kind, shape, data = gguf.raw(name)
        if kind == _Q8_0:
            return kind, shape, data
    array = gguf.get(name)
    if _MATRIX_TYPE == _F16:
        array = np.ascontiguousarray(array, dtype=np.float16)
        return _F16, array.shape, array
    return _floats(array)


# --- text ------------------------------------------------------------------------------------------

_MATRICES = ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down",
             "inp_gate", "proj")


class TextTap:
    """:class:`evsearch.llama_probes.TextTap` on a ggml device."""

    def __init__(self, device: Device, gguf: Gguf, tap_layer: int) -> None:
        self.device, self.gguf = device, gguf
        self.n_layers = tap_layer + 1
        meta = gguf.meta
        prefix = meta.get("general.architecture", "gemma-embedding2")
        self.window = int(meta[f"{prefix}.attention.sliding_window"]) // 2
        self.theta = float(meta.get(f"{prefix}.rope.freq_base_swa", 10000.0))
        self.hidden = gguf.shape("token_embd.weight")[1]
        self.per_layer = gguf.shape("per_layer_proj_norm.weight")[0]
        arrays = {"ple_norm": _floats(gguf.get("per_layer_proj_norm.weight"))}
        self.head: list[int] = []
        self.kv_heads: list[int] = []
        self.heads: list[int] = []
        for il in range(self.n_layers):
            for name in llama_probes.TextTap._NAMES:
                full = f"blk.{il}.{name}.weight"
                if name in _MATRICES:
                    arrays[f"{il}.{name}"] = _matrix(gguf, full)
                else:
                    arrays[f"{il}.{name}"] = _floats(gguf.get(full).reshape(-1))
            arrays[f"{il}.ple_in"] = _floats(
                gguf.row_range("per_layer_model_proj.weight", il * self.per_layer, (il + 1) * self.per_layer))
            head = gguf.shape(f"blk.{il}.attn_q_norm.weight")[0]
            self.head.append(head)
            self.heads.append(gguf.shape(f"blk.{il}.attn_q.weight")[0] // head)
            self.kv_heads.append(gguf.shape(f"blk.{il}.attn_k.weight")[0] // head)
        self.weights = _Weights(device, arrays)

    def __call__(self, ids: np.ndarray) -> np.ndarray:
        ids = np.asarray(ids).reshape(-1)
        n = ids.size
        x = self.gguf.rows("token_embd.weight", ids) * np.float32(np.sqrt(self.hidden))
        return self.device.run(lambda graph: self._build(graph, x, n), (n, self.hidden))

    def _build(self, g: _Graph, embedded: np.ndarray, n: int) -> int:
        w = self.weights
        x = g.input(embedded)
        ple = []
        for il in range(self.n_layers):
            projected = g.scale(g.mul_mat(w[f"{il}.ple_in"], x), float(self.hidden**-0.5))
            ple.append(g.rms(projected, w["ple_norm"]))
        for il in range(self.n_layers):
            head, heads, kv = self.head[il], self.heads[il], self.kv_heads[il]
            h = g.rms(x, w[f"{il}.attn_norm"])
            q = g.reshape_3d(g.mul_mat(w[f"{il}.attn_q"], h), head, heads, n)
            k = g.reshape_3d(g.mul_mat(w[f"{il}.attn_k"], h), head, kv, n)
            v = g.reshape_3d(g.mul_mat(w[f"{il}.attn_v"], h), head, kv, n)
            q = self._rotate(g, g.rms(q, w[f"{il}.attn_q_norm"]), head, heads, n)
            k = self._rotate(g, g.rms(k, w[f"{il}.attn_k_norm"]), head, kv, n)
            q, k, v = g.swap(q), g.swap(k), g.swap(g.rms(v))  # (head, tokens, heads)

            out = None
            step = max(1, self.window)
            for start in range(0, n, step):
                end = min(start + step, n)
                lo, hi = max(0, start - self.window), min(n, end + self.window)
                queries = self._tokens(g, q, head, heads, n, start, end)
                keys = self._tokens(g, k, head, kv, n, lo, hi)
                values = g.cont(g.permute(self._tokens(g, v, head, kv, n, lo, hi), 1, 0, 2, 3))
                distance = np.abs(np.arange(start, end)[:, None] - np.arange(lo, hi)[None, :])
                mask = g.input(np.where(distance > self.window, -np.inf, 0.0))
                weights = g.soft_max(g.add(g.mul_mat(keys, queries), mask))
                block = g.mul_mat(values, weights)  # (head, queries, heads)
                out = block if out is None else g.concat(out, block, 1)
            attn = g.mul_mat(w[f"{il}.attn_output"], g.reshape_2d(g.swap(out), head * heads, n))
            x = g.add(x, g.rms(attn, w[f"{il}.post_attention_norm"]))

            h = g.rms(x, w[f"{il}.ffn_norm"])
            h = g.mul(g.gelu(g.mul_mat(w[f"{il}.ffn_gate"], h)), g.mul_mat(w[f"{il}.ffn_up"], h))
            x = g.add(x, g.rms(g.mul_mat(w[f"{il}.ffn_down"], h), w[f"{il}.post_ffw_norm"]))

            h = g.mul(g.gelu(g.mul_mat(w[f"{il}.inp_gate"], x)), ple[il])
            x = g.add(x, g.rms(g.mul_mat(w[f"{il}.proj"], h), w[f"{il}.post_norm"]))
            x = g.mul(x, w[f"{il}.layer_output_scale"])
        return x

    @staticmethod
    def _tokens(g: _Graph, x: int, head: int, heads: int, n: int, first: int, last: int) -> int:
        """Tokens ``first:last`` of a ``(head, tokens, heads)`` tensor."""
        if first == 0 and last == n:
            return x
        return g.cont(g.view_3d(x, head, last - first, heads, head * 4, head * n * 4, first * head * 4))

    def _rotate(self, g: _Graph, x: int, head: int, heads: int, n: int) -> int:
        """Rotary position embedding on ``(head, heads, tokens)``."""
        half = head // 2
        inv = 1.0 / (self.theta ** (np.arange(0, head, 2, dtype=np.float32) / head))
        angle = np.arange(n, dtype=np.float32)[:, None] * inv
        cos = g.input(np.cos(angle)[:, None, :])
        sin = g.input(np.sin(angle)[:, None, :])
        a = g.cont(g.view_3d(x, half, heads, n, head * 4, head * heads * 4, 0))
        b = g.cont(g.view_3d(x, half, heads, n, head * 4, head * heads * 4, half * 4))
        return g.concat(g.sub(g.mul(a, cos), g.mul(b, sin)), g.add(g.mul(b, cos), g.mul(a, sin)), 0)

    def close(self) -> None:
        self.weights.close()


# --- audio -----------------------------------------------------------------------------------------

_AUDIO_LINEARS = ("ffn_up", "ffn_down", "ffn_up_1", "ffn_down_1", "attn_q", "attn_k", "attn_v",
                  "attn_out", "conv_pw1", "conv_pw2")
_AUDIO_NORMS = ("ffn_norm", "ffn_post_norm", "ffn_norm_1", "ffn_post_norm_1", "attn_pre_norm",
                "attn_post_norm", "conv_norm", "norm_conv", "ln2")


class AudioTower:
    """:class:`evsearch.llama_probes.AudioTower` on a ggml device."""

    def __init__(self, device: Device, gguf: Gguf) -> None:
        self.device, self.gguf = device, gguf
        self.n_layers = llama_probes.AudioTower(gguf).n_layers
        arrays: dict[str, tuple[int, tuple[int, ...], np.ndarray]] = {}
        self.clamps: dict[str, tuple[float, float]] = {}
        for i in range(2):
            kernel = gguf.get(f"a.conv1d.{i}.weight")  # (out, in, 3, 3)
            arrays[f"conv{i}"] = _floats(kernel.reshape(kernel.shape[0], -1))
            arrays[f"conv{i}.norm"] = _floats(gguf.get(f"a.conv1d.{i}.norm.weight").reshape(-1))
        arrays["projection"] = _matrix(gguf, "a.input_projection.weight")
        linears = ["a.pre_encode.out"]
        width = gguf.shape("a.input_projection.weight")[0]
        for il in range(self.n_layers):
            blk = f"a.blk.{il}"
            linears += [f"{blk}.{name}" for name in _AUDIO_LINEARS]
            for name in _AUDIO_NORMS:
                arrays[f"{blk}.{name}"] = _floats(gguf.get(f"{blk}.{name}.weight").reshape(-1))
            scale = gguf.get(f"{blk}.per_dim_scale.weight").reshape(-1)  # softplus already applied
            head = scale.size
            arrays[f"{blk}.q_scale"] = _floats(scale * np.float32(head**-0.5 / np.log(2.0)))
            table = llama_probes.relative_table(width)
            rel = (table @ gguf.get(f"{blk}.attn_k_rel.weight").T).reshape(_PAST + 1, -1, head)
            arrays[f"{blk}.rel"] = _floats(rel.transpose(1, 0, 2))  # (heads, 13, head)
            arrays[f"{blk}.dw"] = _floats(gguf.get(f"{blk}.conv_dw.weight").T)  # (kernel, channels)
        for name in linears:
            arrays[name] = _matrix(gguf, f"{name}.weight")
            if f"{name}.bias" in gguf:
                arrays[f"{name}.bias"] = _floats(gguf.get(f"{name}.bias").reshape(-1))
            for end in ("input", "output"):
                if f"{name}.{end}_min" in gguf:
                    self.clamps[f"{name}.{end}"] = (
                        float(gguf.get(f"{name}.{end}_min").reshape(-1)[0]),
                        float(gguf.get(f"{name}.{end}_max").reshape(-1)[0]),
                    )
        self.out_width = gguf.shape("a.pre_encode.out.weight")[0]
        self.weights = _Weights(device, arrays)

    def __call__(self, mel: np.ndarray, mask: np.ndarray) -> np.ndarray:
        mask = np.asarray(mask, dtype=bool)
        n = int(mask[::2][::2].sum())
        if not n:
            return np.zeros((0, self.out_width), dtype=np.float32)
        return self.device.run(lambda graph: self._build(graph, mel, mask, n), (n, self.out_width))

    def _linear(self, g: _Graph, x: int, name: str) -> int:
        w = self.weights
        if f"{name}.input" in self.clamps:
            x = g.clamp(x, *self.clamps[f"{name}.input"])
        y = g.mul_mat(w[name], x)
        if f"{name}.bias" in w:
            y = g.add(y, w[f"{name}.bias"])
        if f"{name}.output" in self.clamps:
            y = g.clamp(y, *self.clamps[f"{name}.output"])
        return y

    def _subsample(self, g: _Graph, mel: np.ndarray, mask: np.ndarray) -> int:
        """Two strided convolutions; returns ``(1024, frames)``."""
        w = self.weights
        time, freq = mel.shape
        x = g.input(np.asarray(mel, dtype=np.float32)[None])  # (channels, time, freq)
        for i in range(2):
            x = g.mul(x, g.input(mask.astype(np.float32)[None, :, None]))
            kernel = w[f"conv{i}"]  # (in * 9, out), the order im2col lays patches out in
            channels = 1 if i == 0 else self._channels(0)
            shape = g.input(np.zeros((1, channels, 3, 3), dtype=np.float32))  # only its size is read
            patches = g.im2col(shape, x, 2, 2, 1, 1, 1, 1, True, _F32)
            time, freq = (time + 1) // 2, (freq + 1) // 2
            patches = g.reshape_2d(patches, channels * 9, freq * time)
            x = g.mul_mat(kernel, patches)  # (out, positions)
            x = g.relu(g.mul(g.norm(x, _EPS), w[f"conv{i}.norm"]))
            out = self._channels(i)
            if i == 0:
                x = g.cont(g.permute(g.reshape_3d(x, out, freq, time), 2, 0, 1, 3))
                mask = mask[::2]
        return g.mul_mat(w["projection"], g.reshape_2d(x, out * freq, time))

    def _channels(self, i: int) -> int:
        return self.gguf.shape(f"a.conv1d.{i}.weight")[0]

    def _feed_forward(self, g: _Graph, x: int, blk: str, suffix: str) -> int:
        w = self.weights
        h = g.rms(x, w[f"{blk}.ffn_norm{suffix}"])
        h = g.silu(self._linear(g, h, f"{blk}.ffn_up{suffix}"))
        h = g.rms(self._linear(g, h, f"{blk}.ffn_down{suffix}"), w[f"{blk}.ffn_post_norm{suffix}"])
        return g.add(x, g.scale(h, 0.5))

    def _attention(self, g: _Graph, x: int, blk: str, n: int, layout: tuple) -> int:
        """Chunked attention: each block of 12 frames sees itself and the 12 before it."""
        w = self.weights
        head = self.gguf.shape(f"{blk}.per_dim_scale.weight")[0]
        width = self.gguf.shape(f"{blk}.attn_q.weight")[0]
        heads = width // head
        blocks, span, queries, keys, mask = layout
        q = g.reshape_3d(self._linear(g, x, f"{blk}.attn_q"), head, heads, n)
        q = g.reshape_2d(g.mul(q, w[f"{blk}.q_scale"]), width, n)
        k = g.scale(self._linear(g, x, f"{blk}.attn_k"), float(np.log(1.0 + np.e) / np.log(2.0)))
        v = self._linear(g, x, f"{blk}.attn_v")

        zero = g.input(np.zeros((1, width), dtype=np.float32))  # row n: frames outside the clip

        def gather(states: int, rows: np.ndarray, length: int) -> int:
            picked = g.get_rows(g.concat(states, zero, 1), g.input(rows, _I32))
            return g.reshape_4d(picked, head, heads, length, blocks)

        q = g.swap(gather(q, queries, _CHUNK))  # (head, chunk, heads, blocks)
        k = g.swap(gather(k, keys, span))  # (head, span, heads, blocks)
        v = g.cont(g.permute(gather(v, keys, span), 1, 2, 0, 3))  # (span, head, heads, blocks)
        scores = g.mul_mat(k, q)  # (span, chunk, heads, blocks)

        # Relative positions: shift each query's 13 distances along to its place in the span.
        flat = g.pad(g.mul_mat(w[f"{blk}.rel"], q), span - _PAST, 0, 0, 0)  # (25, chunk, ...)
        flat = g.reshape_3d(flat, _CHUNK * (span + 1), heads, blocks)
        flat = g.cont(g.view_3d(
            flat, _CHUNK * span, heads, blocks,
            _CHUNK * (span + 1) * 4, _CHUNK * (span + 1) * heads * 4, 0))
        scores = g.add(scores, g.reshape_4d(flat, span, _CHUNK, heads, blocks))

        scores = g.scale(g.tanh(g.scale(scores, 1.0 / _SOFTCAP)), _SOFTCAP)
        attended = g.mul_mat(v, g.soft_max(g.add(scores, g.input(mask))))  # (head, chunk, heads, blocks)
        attended = g.reshape_2d(g.swap(attended), width, blocks * _CHUNK)
        attended = g.cont(g.view_2d(attended, width, n, width * 4, 0))
        return self._linear(g, attended, f"{blk}.attn_out")

    def _convolution(self, g: _Graph, x: int, blk: str, n: int) -> int:
        w = self.weights
        # As in llama_probes: "conv_norm" comes before the module, "norm_conv" inside it.
        h = self._linear(g, g.rms(x, w[f"{blk}.conv_norm"]), f"{blk}.conv_pw1")
        channels, kernel = self.gguf.shape(f"{blk}.conv_dw.weight")
        gate = g.cont(g.view_2d(h, channels, n, channels * 8, channels * 4))
        h = g.mul(g.cont(g.view_2d(h, channels, n, channels * 8, 0)), g.sigmoid(gate))
        if kernel > 1:  # causal: zeros before the first frame
            h = g.concat(g.input(np.zeros((kernel - 1, channels), dtype=np.float32)), h, 1)
        y = None
        for i in range(kernel):
            shifted = g.view_2d(h, channels, n, channels * 4, i * channels * 4)
            term = g.mul(shifted, g.view_1d(w[f"{blk}.dw"], channels, i * channels * 4))
            y = term if y is None else g.add(y, term)
        y = g.silu(g.rms(y, w[f"{blk}.norm_conv"]))
        return g.add(x, self._linear(g, y, f"{blk}.conv_pw2"))

    def _build(self, g: _Graph, mel: np.ndarray, mask: np.ndarray, n: int) -> int:
        w = self.weights
        x = self._subsample(g, mel, mask)
        # Everything after this looks only backwards, so trailing padding can simply go.
        x = g.cont(g.view_2d(x, self.gguf.shape("a.input_projection.weight")[0], n,
                             self.gguf.shape("a.input_projection.weight")[0] * 4, 0))
        layout = _attention_layout(n)
        for il in range(self.n_layers):
            blk = f"a.blk.{il}"
            x = self._feed_forward(g, x, blk, "")
            h = self._attention(g, g.rms(x, w[f"{blk}.attn_pre_norm"]), blk, n, layout)
            x = g.add(x, g.rms(h, w[f"{blk}.attn_post_norm"]))
            x = self._convolution(g, x, blk, n)
            x = self._feed_forward(g, x, blk, "_1")
            x = g.rms(x, w[f"{blk}.ln2"])
        return self._linear(g, x, "a.pre_encode.out")

    def close(self) -> None:
        self.weights.close()


def _attention_layout(n: int) -> tuple[int, int, np.ndarray, np.ndarray, np.ndarray]:
    """Which frames each block of queries and keys takes, and which pairs may attend."""
    blocks = (n + _CHUNK - 1) // _CHUNK
    span = _CHUNK + _PAST
    query = np.arange(blocks)[:, None] * _CHUNK + np.arange(_CHUNK)[None, :]
    key = np.arange(blocks)[:, None] * _CHUNK + np.arange(span)[None, :] - _PAST
    seen = (key[:, None, :] >= 0) & (key[:, None, :] <= query[:, :, None]) & (
        key[:, None, :] > query[:, :, None] - _PAST
    )
    mask = np.where(seen, 0.0, -1e9).astype(np.float32)[:, None]  # (blocks, 1, chunk, span)
    queries = np.where(query < n, query, n).reshape(-1).astype(np.int32)
    keys = np.where((key >= 0) & (key < n), key, n).reshape(-1).astype(np.int32)
    return blocks, span, queries, keys, mask


# --- choosing where to run -------------------------------------------------------------------------

class OnGpu:
    """A probe layer on the GPU, moving to the NumPy version for good if that fails."""

    def __init__(self, device: Device, on_gpu: type, on_cpu: type, *args: Any) -> None:
        self._on_cpu, self._args = on_cpu, args
        self._gpu: Optional[Any] = None
        self._cpu: Optional[Any] = None
        try:
            self._gpu = on_gpu(device, *args)
        except Exception as exc:
            logger.warning("Probes will run on the CPU (%s)", exc)

    def __call__(self, *inputs: Any) -> np.ndarray:
        if self._gpu is not None:
            try:
                return self._gpu(*inputs)
            except Exception as exc:
                logger.warning("Probes moved to the CPU (%s)", exc)
                self.close()
        if self._cpu is None:
            self._cpu = self._on_cpu(*self._args)
        return self._cpu(*inputs)

    def close(self) -> None:
        if self._gpu is not None:
            self._gpu.close()
            self._gpu = None


@lru_cache(maxsize=None)
def open_device(folder: Path) -> Optional[Device]:
    """The GPU that llama.cpp in ``folder`` would use, or ``None`` to stay on the CPU."""
    try:
        return Device(folder)
    except Exception as exc:
        logger.warning("Probes will run on the CPU (%s)", exc)
        return None
