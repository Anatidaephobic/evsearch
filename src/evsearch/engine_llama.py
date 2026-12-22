"""llama.cpp engine for EmbeddingGemma 2 (Windows and Linux, any Vulkan GPU or CPU).

Text goes to ``llama-server`` as the exact token ids Google's tokenizer makes, so it
sees the same input as the PyTorch backend. Images go as image files, and audio as
16 kHz mono WAV after evsearch's own decoding and resampling.

Not available here: the spoken- and written-language probes, which read the model's
inner layers that ``llama-server`` doesn't expose, and video input. Both need the
PyTorch or MLX backend.
"""

from __future__ import annotations

import io
import os
import time
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import numpy as np
from PIL import Image

from . import llama_runtime as lr
from .audio_probe import AudioLinearProbe
from .engine_base import EngineBase
from .engine_common import (  # noqa: F401  (re-exported for callers and tests)
    AUDIO_SAMPLE_RATE,
    BACKEND,
    DEFAULT_MODEL_ID,
    MLX_DEFAULT_MODEL_ID,
    MODEL_ALIASES,
    MRL_DIMS,
    NATIVE_DIM,
    TASK_PROMPTS,
    TORCH_DEFAULT_MODEL_ID,
    DEFAULT_IMAGE_SOFT_TOKENS,
    VALID_SOFT_TOKENS,
    Backend,
    ModalityMode,
    MultimodalItem,
    _decode_audio_ffmpeg,
    _decode_data_uri,
    _merge_modes,
    _mode_satisfies,
    cached_model_snapshot,
    format_text_with_task,
    has_audio_stream,
    hf_hub_cache_dir,
    load_audio_input,
    load_image_input,
    resolve_model_id,
    resolve_task_prefix,
    select_backend,
    truncate_and_normalize,
    vision_image_size,
)
from .text_probe import TextLinearProbe

PROBES_UNAVAILABLE = (
    "Language detection needs the PyTorch or MLX runtime; evsearch is using llama.cpp on this computer."
)
VIDEO_UNAVAILABLE = "Video needs the PyTorch or MLX runtime; evsearch is using llama.cpp on this computer."
# llama.cpp scales images itself; this only keeps huge photos from being sent whole.
_MAX_IMAGE_SIDE = 2048
# llama.cpp enlarges small pictures differently from Google's processor (similarity about 0.98
# for a 256-pixel picture on the RX 5500 XT). Enlarging them here first (bicubic) brings it to 0.9999.
_MIN_IMAGE_SIDE = 768
# llama-server caps a picture at 280 tokens on its own. Smaller budgets (the 140 default, 70 for
# folder previews) are applied here by sizing the picture the way Google's processor does.
# llama-server enlarges pictures under about 80 tokens, so a 70 budget lands near 80 there.
_SERVER_IMAGE_TOKENS = 280


def resolve_local_model_path(model_id: str) -> Path:
    """The tokenizer folder; the GGUF model files are fetched by :func:`ensure_files`."""
    return lr.tokenizer_path()


def current_settings() -> dict[str, Any]:
    """Runtime flavor, GPU use and model files from ``runtime.json``, else the defaults."""
    from .runtime_pick import load_choice

    choice = load_choice() or {}
    llama = choice.get("llama") or {}
    files = llama.get("files") or {}
    flavor = os.environ.get("EVSEARCH_LLAMA_FLAVOR") or llama.get("flavor") or "vulkan"
    return {
        "flavor": flavor,
        "gpu": flavor != "cpu",
        "model_quant": os.environ.get("EVSEARCH_LLAMA_MODEL_QUANT") or files.get("model") or lr.DEFAULT_QUANT,
        "mmproj_quant": os.environ.get("EVSEARCH_LLAMA_MMPROJ_QUANT") or files.get("mmproj") or lr.DEFAULT_QUANT,
        "parallel": int(llama.get("parallel") or 1),
    }


def ensure_files(*, media: bool = True, quiet: bool = False) -> dict[str, Path]:
    """Download what the llama.cpp backend needs: the server, the GGUF files and the tokenizer."""
    s = current_settings()
    out = {
        "server": lr.ensure_server(s["flavor"], quiet=quiet),
        "model": lr.gguf_file("model", s["model_quant"]),
        "tokenizer": lr.tokenizer_path(),
    }
    if media:
        out["mmproj"] = lr.gguf_file("mmproj", s["mmproj_quant"])
    return out  # type: ignore[return-value]


def version_label() -> str:
    s = current_settings()
    return f"llama.cpp-{lr.LLAMA_BUILD}-{s['flavor']}+{s['model_quant']}/{s['mmproj_quant']}"


class EmbeddingEngine(EngineBase):
    """EmbeddingGemma 2 through a ``llama-server`` child process."""

    _PROCESSOR_TENSORS = "np"
    BACKEND_NAME = "llama.cpp"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs.pop("device", None)
        kwargs.pop("dtype", None)
        self._server: Optional[lr.LlamaServer] = None
        self._settings: dict[str, Any] = {}
        super().__init__(*args, **kwargs)

    # --- lifecycle ------------------------------------------------------------------

    def _drop_dead_server(self) -> None:
        """Forget a llama-server that exited by itself, so the next request starts a new one.

        A driver reset, a game taking all the graphics memory or a crash can end it. Without
        this the engine still counts as loaded, and every search after that fails.
        """
        if self._server is not None and not self._server.running:
            self.unload(keep_tokenizer=True)

    def ensure_mode(self, needed: ModalityMode) -> None:
        with self._lock:
            self._drop_dead_server()
            super().ensure_mode(needed)

    def load(self, mode: ModalityMode = "all", *, force_reload: bool = False) -> None:
        with self._lock:
            self._drop_dead_server()
            if not force_reload and _mode_satisfies(self._active_mode, mode):
                self._last_used_at = time.monotonic()
                return
            if mode == "text_probe_only":
                raise RuntimeError(PROBES_UNAVAILABLE)
            needs_media = mode not in ("text",)
            if self._server is not None:
                self.unload(keep_tokenizer=True)
            t0 = time.perf_counter()
            self._settings = current_settings()
            server = lr.ensure_server(self._settings["flavor"])
            model = lr.gguf_file("model", self._settings["model_quant"])
            mmproj = lr.gguf_file("mmproj", self._settings["mmproj_quant"]) if needs_media else None
            if self._tokenizer is None:
                from transformers import AutoTokenizer

                os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
                path = lr.tokenizer_path()
                self._tokenizer = AutoTokenizer.from_pretrained(path)
                self._model_path = path
            srv = lr.LlamaServer(
                server, model, mmproj=mmproj, gpu=self._settings["gpu"], parallel=self._settings["parallel"],
            )
            srv.start()
            self._server = srv
            self._model = srv
            self._active_mode = "all" if needs_media else "text"
            self._load_seconds = time.perf_counter() - t0
            self._last_used_at = time.monotonic()

    def unload(self, *, keep_tokenizer: bool = False) -> None:
        with self._lock:
            if self._server is not None:
                self._server.stop()
            self._server = None
            self._model = None
            self._active_mode = None
            if not keep_tokenizer:
                self._tokenizer = None
                self._model_path = None

    def memory_stats(self) -> dict[str, Any]:
        stats: dict[str, Any] = {
            "model_id": self.model_id,
            "loaded": self.is_loaded,
            "active_mode": self._active_mode,
            "load_seconds": round(self._load_seconds, 3) if self.is_loaded else None,
            "backend": "llama",
            "runtime": version_label(),
        }
        if self._server is not None and self._server.pid is not None:
            try:
                import psutil

                stats["server_rss_mb"] = round(psutil.Process(self._server.pid).memory_info().rss / 2**20, 2)
            except Exception:
                pass
        return stats

    # --- forward ---------------------------------------------------------------------

    def _run_model(self, model_inputs: dict[str, Any], dim: Optional[int]) -> np.ndarray:
        if self._server is None:
            raise RuntimeError("The llama.cpp engine isn't loaded")
        ids = np.asarray(model_inputs["input_ids"])
        mask = model_inputs.get("attention_mask")
        mask = np.ones_like(ids) if mask is None else np.asarray(mask)
        if hasattr(model_inputs, "clear"):
            model_inputs.clear()
        seqs = [row[m.astype(bool)].tolist() for row, m in zip(ids, mask)]
        arr = self._server.embed_token_ids(seqs)
        self._last_used_at = time.monotonic()
        return truncate_and_normalize(arr, dim=dim)

    def _embed_single_multimodal(
        self,
        item: MultimodalItem,
        *,
        dim: Optional[int],
        max_soft_tokens: Optional[int],
        fps: int,
        max_frames: int,
        add_timestamps: bool,
    ) -> np.ndarray:
        if not (item.images or item.audio or item.videos):
            prompt = format_text_with_task(item.text or "", task=item.task, title=item.title)
            encoded = self._tokenizer([prompt], padding=True, truncation=True, max_length=8192, return_tensors="np")
            return self._run_model(encoded, dim=dim)
        if item.videos:
            raise ValueError(VIDEO_UNAVAILABLE)
        assert self._server is not None
        mark = self._server.media_marker
        media: list[bytes] = []
        budget = max_soft_tokens if max_soft_tokens is not None else DEFAULT_IMAGE_SOFT_TOKENS
        for src in item.images or []:
            media.append(_image_bytes(src, budget))
        n_images = len(media)
        for src in item.audio or []:
            media.append(lr.wav_bytes(load_audio_input(src), AUDIO_SAMPLE_RATE))
        n_audio = len(media) - n_images

        if item.text:
            txt = format_text_with_task(item.text, task=item.task, title=item.title)
            for token, count in (("<|image|>", n_images), ("<|audio|>", n_audio)):
                missing = count - txt.count(token)
                if missing > 0:
                    txt = f"{txt} {' '.join([token] * missing)}"
                txt = txt.replace(token, mark)
            prompt = txt
        else:
            markers = " ".join([mark] * len(media))
            prompt = format_text_with_task(markers, task=item.task, title=item.title) if (item.task or item.title) else markers
        arr = self._server.embed_media(prompt, media)
        self._last_used_at = time.monotonic()
        return truncate_and_normalize(arr, dim=dim)

    def _prepare_images_for_processor(
        self,
        sources: Sequence[Union[str, Path, Image.Image, bytes]],
        *,
        max_soft_tokens: Optional[int],
    ) -> tuple[list[Image.Image], list[Image.Image], bool]:
        images = [load_image_input(s) for s in sources]
        return images, [im for im, s in zip(images, sources) if im is not s], False

    def _audio_probe_batch_posteriors(
        self, probe: AudioLinearProbe, batch_wavs: list[np.ndarray],
    ) -> list[tuple[Optional[np.ndarray], int]]:
        raise RuntimeError(PROBES_UNAVAILABLE)

    def _text_probe_batch_posteriors(
        self,
        lid_probe: TextLinearProbe,
        role_probe: Optional[TextLinearProbe],
        batch_texts: list[str],
        *,
        max_length: int = 1024,
        mask_social_wrappers: bool = False,
    ) -> list[tuple[Optional[np.ndarray], Optional[np.ndarray], int]]:
        raise RuntimeError(PROBES_UNAVAILABLE)


def _image_bytes(
    src: Union[str, Path, Image.Image, bytes], max_soft_tokens: Optional[int] = DEFAULT_IMAGE_SOFT_TOKENS,
) -> bytes:
    im = load_image_input(src)
    try:
        if max_soft_tokens is not None and max_soft_tokens < _SERVER_IMAGE_TOKENS:
            if max_soft_tokens not in VALID_SOFT_TOKENS:
                raise ValueError(f"max_soft_tokens must be one of {VALID_SOFT_TOKENS}, got {max_soft_tokens}")
            h, w = vision_image_size(im.height, im.width, max_soft_tokens)
            if (w, h) != im.size:
                sized = im.resize((w, h), Image.Resampling.BICUBIC)
                if im is not src:
                    im.close()
                im = sized
        elif max(im.size) > _MAX_IMAGE_SIDE:
            im.thumbnail((_MAX_IMAGE_SIDE, _MAX_IMAGE_SIDE), Image.Resampling.BICUBIC)
        elif max(im.size) < _MIN_IMAGE_SIDE:
            scale = _MIN_IMAGE_SIDE / max(im.size)
            size = (max(1, round(im.size[0] * scale)), max(1, round(im.size[1] * scale)))
            big = im.resize(size, Image.Resampling.BICUBIC)
            if im is not src:
                im.close()
            im = big
        # Uncompressed BMP gives llama-server the same pixels as a PNG without the PNG encode
        # (31 ms down to 10 ms per photo on an RTX 2060 SUPER PC, same embeddings).
        buf = io.BytesIO()
        im.save(buf, format="BMP")
        return buf.getvalue()
    finally:
        if im is not src:
            im.close()
