"""Write small GGUF files for the llama.cpp probe tests (only what those tests need).

Tensor names are the ones llama.cpp's converter gives EmbeddingGemma 2 (see the convert.log in
ggml-org/embeddinggemma-2-GGUF).
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any

import numpy as np

_F32, _F16, _Q8_0, _BF16 = 0, 1, 8, 30


def _string(s: str) -> bytes:
    raw = s.encode()
    return struct.pack("<Q", len(raw)) + raw


def _value(v: Any) -> bytes:
    if isinstance(v, str):
        return struct.pack("<I", 8) + _string(v)
    if isinstance(v, list):
        return struct.pack("<IIQ", 9, 8, len(v)) + b"".join(_string(x) for x in v)
    if isinstance(v, float):
        return struct.pack("<If", 6, v)
    return struct.pack("<II", 4, v)


def _data(a: np.ndarray, kind: int) -> bytes:
    a = np.asarray(a, dtype=np.float32)
    if kind == _F32:
        return a.tobytes()
    if kind == _F16:
        return a.astype("<f2").tobytes()
    if kind == _BF16:
        return (a.view(np.uint32) >> 16).astype("<u2").tobytes()
    blocks = a.reshape(-1, 32)
    scale = (np.abs(blocks).max(axis=1) / 127.0).astype("<f2")
    safe = np.where(scale == 0, 1.0, scale.astype(np.float32))
    out = np.zeros(len(blocks), dtype=[("d", "<f2"), ("q", "i1", 32)])
    out["d"] = scale
    out["q"] = np.clip(np.round(blocks / safe[:, None]), -127, 127)
    return out.tobytes()


def write_gguf(path: Path, meta: dict[str, Any], tensors: dict[str, tuple[np.ndarray, int]]) -> Path:
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta))
    for key, value in meta.items():
        head += _string(key) + _value(value)
    blobs, offset = [], 0
    for name, (array, kind) in tensors.items():
        shape = np.shape(array)
        head += _string(name) + struct.pack("<I", len(shape))
        head += struct.pack(f"<{len(shape)}Q", *reversed(shape))
        head += struct.pack("<IQ", kind, offset)
        blob = _data(array, kind)
        blob += b"\0" * (-len(blob) % 32)
        blobs.append(blob)
        offset += len(blob)
    head += b"\0" * (-len(head) % 32)
    path.write_bytes(head + b"".join(blobs))
    return path
