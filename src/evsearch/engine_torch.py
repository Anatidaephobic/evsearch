"""PyTorch + transformers backend for the EmbeddingGemma 2 engine (Windows, Linux, Intel Macs).

Uses the native ``EmbeddingGemma2Model`` / ``EmbeddingGemma2Processor`` from
transformers (>= 5.19) and the official ``google/embeddinggemma-2`` weights.
The public API, selective tower loading, early-exit probes and output vectors
match the MLX backend in :mod:`evsearch.engine_mlx`.

Device and precision:

* ``EVSEARCH_DEVICE`` = ``cuda`` | ``xpu`` | ``mps`` | ``cpu`` (default: first available).
  AMD GPUs run through PyTorch's ROCm builds, which show up as ``cuda`` too.
* ``EVSEARCH_DTYPE`` = ``bf16`` | ``fp32``, or ``--dtype`` on the CLI (default:
  bf16 on CUDA/XPU where torch reports bf16 support, fp32 elsewhere). On cards
  older than Ampere torch emulates bf16; ``fp32`` is the opt-in there. fp16 is
  refused: Gemma activations overflow it.
"""

from __future__ import annotations

import gc
import inspect
import os
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional, Sequence, Union

import numpy as np
from PIL import Image

from . import downloads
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
    VALID_SOFT_TOKENS,
    Backend,
    ModalityMode,
    MultimodalItem,
    _decode_audio_ffmpeg,
    _decode_data_uri,
    _merge_modes,
    _mode_satisfies,
    format_text_with_task,
    cached_model_snapshot,
    model_cache_dir,
    hf_hub_cache_dir,
    pinned_revision,
    has_audio_stream,
    load_audio_input,
    load_image_input,
    resolve_model_id,
    resolve_task_prefix,
    select_backend,
    truncate_and_normalize,
)
from .text_probe import (
    TEXT_TAP_LAYER,
    TextLinearProbe,
    apply_social_wrapper_mask,
    build_body_token_mask,
    pool_text_windows,
    prefix_token_count,
    split_task_prefix,
)

_MODEL_FILES = (
    "config.json",
    "*.safetensors",
    "*.safetensors.index.json",
    "tokenizer*",
    "special_tokens_map.json",
    "processor_config.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "chat_template*",
    "modules.json",
    "config_sentence_transformers.json",
)
_KNOWN_INPUT_KEYS = frozenset({
    "input_ids",
    "attention_mask",
    "pixel_values",
    "image_position_ids",
    "pixel_values_videos",
    "video_position_ids",
    "num_frames_per_video",
    "input_features",
    "input_features_mask",
})
_FLOAT_INPUT_KEYS = frozenset({"pixel_values", "pixel_values_videos", "input_features"})


class _EarlyExit(Exception):
    """Raised from a forward hook to stop the text model after the probe tap layer."""

    def __init__(self, hidden: Any) -> None:
        super().__init__("early exit")
        self.hidden = hidden


def _torch() -> Any:
    import torch

    return torch


def pick_device(env: Optional[str] = None) -> str:
    """Return the torch device string to run on (honours ``EVSEARCH_DEVICE``)."""
    torch = _torch()
    choice = (os.environ.get("EVSEARCH_DEVICE", "") if env is None else env).strip().lower()
    if choice:
        if choice.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(
                "EVSEARCH_DEVICE=cuda but PyTorch sees no CUDA or ROCm GPU (CPU-only torch wheel?)"
            )
        return choice
    if torch.cuda.is_available():
        return "cuda"
    xpu = getattr(torch, "xpu", None)
    if xpu is not None and xpu.is_available():
        return "xpu"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def accelerator_name(device: str) -> str:
    """Human name for ``device``: the GPU's name on CUDA, plus the ROCm version and gfx target on AMD.

    PyTorch's ROCm builds reuse the ``cuda`` device type, so ``torch.version.hip`` is what tells them apart.
    """
    torch = _torch()
    if not device.startswith("cuda"):
        return device
    index = torch.device(device).index or 0
    name = torch.cuda.get_device_name(index)
    hip = getattr(torch.version, "hip", None)
    if not hip:
        return name
    parts = [name, "ROCm " + ".".join(str(hip).split(".")[:2])]
    arch = str(getattr(torch.cuda.get_device_properties(index), "gcnArchName", "") or "").split(":")[0]
    if arch:
        parts.append(arch)
    return ", ".join(parts)


def pick_dtype(device: str, env: Optional[str] = None) -> Any:
    """bf16 where the accelerator supports it, otherwise fp32. Never fp16."""
    torch = _torch()
    choice = (os.environ.get("EVSEARCH_DTYPE", "") if env is None else env).strip().lower()
    if choice in ("bf16", "bfloat16"):
        return torch.bfloat16
    if choice in ("fp32", "float32"):
        return torch.float32
    if choice:
        raise ValueError(f"EVSEARCH_DTYPE must be 'bf16' or 'fp32', got {choice!r} (fp16 overflows Gemma)")
    if device.startswith("cuda") and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    if device.startswith("xpu"):
        return torch.bfloat16
    return torch.float32


def resolve_local_model_path(model_id: str) -> Path:
    """Resolve a model offline-first: local folder, then HF cache, then download."""
    direct = Path(model_id).expanduser()
    if direct.exists():
        return direct.resolve()
    snap = cached_model_snapshot(model_id)
    if snap is not None:
        return snap

    from huggingface_hub import snapshot_download

    with downloads.watching(model_cache_dir(model_id), "Downloading the model"):
        return Path(snapshot_download(model_id, revision=pinned_revision(model_id), allow_patterns=list(_MODEL_FILES)))


def _load_config(path: Path, mode: ModalityMode) -> Any:
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(path)
    if mode in ("text", "text_probe_only"):
        config.vision_config = None
        config.audio_config = None
    elif mode == "vision":
        config.audio_config = None
    elif mode in ("audio", "audio_only"):
        config.vision_config = None
    elif mode != "all":
        raise ValueError(f"Unsupported mode {mode!r}")
    return config


def _load_tokenizer(path: Path) -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(path)


def _load_processor(path: Path) -> Any:
    from transformers import AutoProcessor

    return AutoProcessor.from_pretrained(path)


def _use_pyav_without_torchcodec(processor: Any) -> None:
    """Decode video with PyAV when torchcodec is missing.

    transformers decodes video with torchcodec, which on Windows also needs
    FFmpeg's shared DLLs. PyAV ships its own FFmpeg in the wheel, so it works
    out of the box; it is only used when torchcodec can't be loaded.
    """
    vp = getattr(processor, "video_processor", None)
    if vp is None or getattr(vp, "_evsearch_pyav", False):
        return
    from transformers.utils import is_torchcodec_usable

    if is_torchcodec_usable(decode="video"):
        return
    from transformers.video_utils import load_video

    def _fetch(video_url_or_urls: Any, sample_indices_fn: Any = None) -> Any:
        if isinstance(video_url_or_urls, list):
            return list(zip(*[_fetch(x, sample_indices_fn) for x in video_url_or_urls]))
        return load_video(video_url_or_urls, backend="pyav", sample_indices_fn=sample_indices_fn)

    vp.fetch_videos = _fetch
    vp._evsearch_pyav = True


def _to_numpy(t: Any) -> np.ndarray:
    return t.detach().to("cpu", dtype=_torch().float32).numpy()


class EmbeddingEngine(EngineBase):
    """PyTorch engine for EmbeddingGemma 2 with selective tower loading (CUDA, XPU, MPS or CPU)."""

    _PROCESSOR_TENSORS = "pt"
    BACKEND_NAME = "PyTorch"

    def __init__(self, *args: Any, device: Optional[str] = None, dtype: Optional[str] = None, **kwargs: Any) -> None:
        # Set before the base __init__: it calls load() right away when given a mode.
        self._device_pref = device
        self._dtype_pref = dtype
        self.device: Optional[str] = None
        self.dtype: Any = None
        self._forward_params: frozenset[str] = _KNOWN_INPUT_KEYS
        self._hooks: list[Any] = []
        super().__init__(*args, **kwargs)

    # --- probe taps -----------------------------------------------------------

    def _install_text_probe_tap(self, model: Any) -> None:
        """Hook `language_model.layers[TEXT_TAP_LAYER]` so embedding text classifies it for free."""
        lm = getattr(model, "language_model", None)
        if lm is None or len(getattr(lm, "layers", ())) <= TEXT_TAP_LAYER:
            return

        def _on_hidden(_module: Any, _inputs: Any, output: Any) -> None:
            buf = self._text_probe_capture_buffer
            body_masks = self._pending_text_body_masks
            if buf is None or body_masks is None:
                return
            lid_probe = self._maybe_get_text_lid_probe()
            if lid_probe is None:
                return
            role_probe = self._maybe_get_text_role_probe()
            h = output[0] if isinstance(output, tuple) else output
            empty_flags = self._pending_text_empty_flags or [False] * int(h.shape[0])
            for i in range(int(h.shape[0])):
                idx_np = np.flatnonzero(body_masks[i]) if not empty_flags[i] else np.empty(0, dtype=np.int64)
                if idx_np.size == 0:
                    buf.append((lid_probe, role_probe, None, None, 0))
                    continue
                feats = pool_text_windows(
                    _to_numpy(h[i, idx_np]),
                    window_tokens=lid_probe.window_tokens,
                    hop_tokens=lid_probe.hop_tokens,
                    single_window_max=lid_probe.single_window_max,
                )
                lp = lid_probe.window_probabilities_from_features(feats)
                rp = (
                    role_probe.window_probabilities_from_features(feats)
                    if role_probe is not None and role_probe.tap_layer == lid_probe.tap_layer
                    else None
                )
                buf.append((lid_probe, role_probe, lp, rp, int(idx_np.size)))

        self._hooks.append(lm.layers[TEXT_TAP_LAYER].register_forward_hook(_on_hidden))

    def _install_audio_probe_tap(self, model: Any) -> None:
        """Hook `audio_tower` so embedding audio also classifies it for free."""
        tower = getattr(model, "audio_tower", None)
        if tower is None:
            return

        def _on_audio(_module: Any, _inputs: Any, output: Any) -> None:
            probe = self._maybe_get_audio_probe()
            if probe is None or self._probe_capture_buffer is None:
                return
            feats, valid = (output[0], output[1]) if isinstance(output, tuple) else (
                output.last_hidden_state, output.attention_mask,
            )
            lengths = [int(n) for n in valid.sum(dim=-1).tolist()]
            silence = self._pending_silence_flags or [False] * len(lengths)
            for i, n in enumerate(lengths):
                probs = probe.window_probabilities(_to_numpy(feats[i, :n])) if n and not silence[i] else None
                self._probe_capture_buffer.append((probe, probs, n))

        self._hooks.append(tower.register_forward_hook(_on_audio))

    # --- lifecycle --------------------------------------------------------------

    def load(self, mode: ModalityMode = "all", *, force_reload: bool = False) -> None:
        """Load EmbeddingGemma 2 onto the chosen device, building only the towers `mode` needs."""
        with self._lock:
            if not force_reload and _mode_satisfies(self._active_mode, mode):
                self._last_used_at = time.monotonic()
                return
            if self._model is not None:
                self.unload(keep_tokenizer=True)

            torch = _torch()
            from transformers import EmbeddingGemma2Model

            t0 = time.perf_counter()
            os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
            self.device = pick_device(self._device_pref)
            self.dtype = pick_dtype(self.device, self._dtype_pref)

            path = resolve_local_model_path(self.model_id)
            config = _load_config(path, mode)
            full = EmbeddingGemma2Model.from_pretrained(path, config=config, dtype=self.dtype)
            full.eval()

            model: Any
            if mode == "audio_only":
                if full.audio_tower is None:
                    raise ValueError("The selected model has no audio tower")
                model = SimpleNamespace(audio_tower=full.audio_tower.to(self.device), config=full.config)
            elif mode == "text_probe_only":
                lm = full.language_model
                lm.layers = lm.layers[: TEXT_TAP_LAYER + 1]
                model = SimpleNamespace(language_model=lm.to(self.device), config=full.config)
            else:
                model = full.to(self.device)
                self._forward_params = frozenset(inspect.signature(full.forward).parameters) & _KNOWN_INPUT_KEYS
                self._install_audio_probe_tap(model)
                self._install_text_probe_tap(model)
            del full
            gc.collect()

            reuse_cached = self._model_path == path
            tokenizer = self._tokenizer if reuse_cached and self._tokenizer is not None else None
            if mode in ("text", "text_probe_only"):
                processor = self._processor if reuse_cached else None
                tokenizer = tokenizer or _load_tokenizer(path)
            elif reuse_cached and self._processor is not None:
                processor = self._processor
                tokenizer = processor.tokenizer
            else:
                processor = _load_processor(path)
                tokenizer = processor.tokenizer
            if processor is not None:
                _use_pyav_without_torchcodec(processor)

            self._model_path = path
            self._model = model
            self._processor = processor
            self._tokenizer = tokenizer
            self._active_mode = mode
            self._load_seconds = time.perf_counter() - t0
            self._last_used_at = time.monotonic()
            if self.device.startswith("cuda"):
                torch.cuda.reset_peak_memory_stats()

    def unload(self, *, keep_tokenizer: bool = False) -> None:
        """Release model weights and the accelerator cache."""
        with self._lock:
            for h in self._hooks:
                h.remove()
            self._hooks.clear()
            self._model = None
            self._active_mode = None
            if not keep_tokenizer:
                self._processor = None
                self._tokenizer = None
                self._model_path = None
            gc.collect()
            self._empty_cache()

    def _empty_cache(self) -> None:
        torch = _torch()
        dev = self.device or ""
        if dev.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif dev.startswith("xpu") and getattr(torch, "xpu", None) is not None:
            torch.xpu.empty_cache()
        elif dev.startswith("mps") and hasattr(torch, "mps"):
            torch.mps.empty_cache()

    def memory_stats(self) -> dict[str, Any]:
        """Return device memory in MB (process RSS on CPU)."""
        torch = _torch()
        stats: dict[str, Any] = {
            "model_id": self.model_id,
            "loaded": self.is_loaded,
            "active_mode": self._active_mode,
            "load_seconds": round(self._load_seconds, 3) if self.is_loaded else None,
            "backend": "torch",
            "device": self.device,
            "dtype": str(self.dtype).replace("torch.", "") if self.dtype is not None else None,
        }
        mb = 1024 * 1024
        dev = self.device or ""
        if dev.startswith("cuda") and torch.cuda.is_available():
            stats["active_mb"] = round(torch.cuda.memory_allocated() / mb, 2)
            stats["peak_mb"] = round(torch.cuda.max_memory_allocated() / mb, 2)
            stats["cache_mb"] = round(torch.cuda.memory_reserved() / mb, 2)
        else:
            try:
                import psutil

                rss = psutil.Process().memory_info().rss
                stats["active_mb"] = round(rss / mb, 2)
                stats["peak_mb"] = round(_peak_rss_bytes(rss) / mb, 2)
            except ImportError:
                pass
        return stats

    # --- forward ------------------------------------------------------------------

    def _tensorize(self, model_inputs: dict[str, Any]) -> dict[str, Any]:
        torch = _torch()
        out: dict[str, Any] = {}
        for key, val in model_inputs.items():
            if key not in self._forward_params or val is None:
                continue
            t = val if isinstance(val, torch.Tensor) else torch.as_tensor(np.asarray(val))
            if key in _FLOAT_INPUT_KEYS:
                t = t.to(self.device, dtype=self.dtype)
            else:
                t = t.to(self.device)
            out[key] = t
        return out

    def _run_model(self, model_inputs: dict[str, Any], dim: Optional[int]) -> np.ndarray:
        torch = _torch()
        if self._text_probe_capture_buffer is not None:
            self._pending_text_body_masks = self._compute_text_body_masks(model_inputs)
        inputs = self._tensorize(model_inputs)
        if hasattr(model_inputs, "clear"):
            model_inputs.clear()
        if "attention_mask" not in inputs:
            inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
        mask = inputs["attention_mask"]
        with torch.inference_mode():
            hidden = self._model(**inputs).last_hidden_state
            weights = mask.to(torch.float32).unsqueeze(-1)
            pooled = (hidden.to(torch.float32) * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1e-9)
            pooled = pooled / pooled.norm(dim=-1, keepdim=True).clamp_min(1e-9)
            arr = pooled.cpu().numpy().astype(np.float32, copy=False)
        del inputs, hidden, pooled, weights
        if self.clear_cache_after_call:
            self._empty_cache()
        self._last_used_at = time.monotonic()
        return truncate_and_normalize(arr, dim=dim)

    def _prepare_images_for_processor(
        self,
        sources: Sequence[Union[str, Path, Image.Image, bytes]],
        *,
        max_soft_tokens: Optional[int],
    ) -> tuple[list[Image.Image], list[Image.Image], bool]:
        """Load and downscale images one at a time so batches never hold full-resolution buffers."""
        from transformers.models.gemma4.image_processing_gemma4 import get_aspect_ratio_preserving_size

        ip = getattr(self._processor, "image_processor", None) if self._processor is not None else None
        can_preresize = bool(
            ip is not None
            and getattr(ip, "do_resize", False)
            and all(hasattr(ip, a) for a in ("patch_size", "pooling_kernel_size", "max_soft_tokens"))
        )
        budget = 0
        if can_preresize:
            budget = max_soft_tokens if max_soft_tokens is not None else ip.max_soft_tokens
            if budget not in VALID_SOFT_TOKENS:
                can_preresize = False
        resample = Image.Resampling.BICUBIC
        if can_preresize:
            try:
                resample = Image.Resampling(int(getattr(ip, "resample", resample)))
            except (TypeError, ValueError):
                pass

        images: list[Image.Image] = []
        owned: list[Image.Image] = []
        try:
            for src in sources:
                im = load_image_input(src)
                if can_preresize:
                    th, tw = get_aspect_ratio_preserving_size(
                        im.height, im.width, ip.patch_size,
                        budget * ip.pooling_kernel_size**2, ip.pooling_kernel_size,
                    )
                    if (th, tw) != (im.height, im.width):
                        resized = im.resize((tw, th), resample)
                        if im is not src:
                            im.close()
                        im = resized
                images.append(im)
                if im is not src:
                    owned.append(im)
        except Exception:
            for im in owned:
                im.close()
            raise
        return images, owned, can_preresize

    def _audio_probe_batch_posteriors(
        self, probe: AudioLinearProbe, batch_wavs: list[np.ndarray],
    ) -> list[tuple[Optional[np.ndarray], int]]:
        """Run the audio tower + probe head on one waveform batch."""
        torch = _torch()
        inputs = self._processor(audio=batch_wavs, return_tensors="pt")
        mel = inputs["input_features"].to(self.device, dtype=self.dtype)
        mask = inputs.get("input_features_mask")
        mask = (
            torch.ones(mel.shape[:2], dtype=torch.bool, device=self.device)
            if mask is None else mask.to(self.device)
        )
        with torch.inference_mode():
            out = self._model.audio_tower(mel, mask, return_dict=True)
            lengths = [int(n) for n in out.attention_mask.sum(dim=-1).tolist()]
            results = [
                (probe.window_probabilities(_to_numpy(out.last_hidden_state[i, :n])) if n else None, n)
                for i, n in enumerate(lengths)
            ]
        del inputs, mel, mask, out
        if self.clear_cache_after_call:
            self._empty_cache()
        return [(np.asarray(p, dtype=np.float32) if p is not None else None, n) for p, n in results]

    def _text_probe_batch_posteriors(
        self,
        lid_probe: TextLinearProbe,
        role_probe: Optional[TextLinearProbe],
        batch_texts: list[str],
        *,
        max_length: int = 1024,
        mask_social_wrappers: bool = False,
    ) -> list[tuple[Optional[np.ndarray], Optional[np.ndarray], int]]:
        """Run the text model only up to the probe tap layer, then the probe heads."""
        torch = _torch()
        lm = self._model.language_model
        tap_layer = lid_probe.tap_layer
        if tap_layer < 0 or tap_layer >= len(lm.layers):
            raise ValueError(f"Text probe tap_layer={tap_layer} unavailable in active mode {self._active_mode!r}")

        pref_lens = [prefix_token_count(self._tokenizer, split_task_prefix(t)[0]) for t in batch_texts]
        encoded, offsets = self._encode_text_batch(batch_texts, max_length=max_length, need_offsets=mask_social_wrappers)
        ids_np = encoded["input_ids"]
        attn_np = encoded["attention_mask"]
        body_masks = build_body_token_mask(
            ids_np,
            attn_np,
            bos_id=getattr(self._tokenizer, "bos_token_id", None),
            eos_id=getattr(self._tokenizer, "eos_token_id", None),
            pad_id=getattr(lm.config, "pad_token_id", None),
            prefix_lens=pref_lens,
        )
        if mask_social_wrappers and offsets is not None:
            body_masks = apply_social_wrapper_mask(body_masks, batch_texts, offsets)

        def _stop(_module: Any, _inputs: Any, output: Any) -> None:
            raise _EarlyExit(output[0] if isinstance(output, tuple) else output)

        handle = lm.layers[tap_layer].register_forward_hook(_stop)
        try:
            with torch.inference_mode():
                try:
                    lm(
                        input_ids=torch.as_tensor(ids_np, device=self.device),
                        attention_mask=torch.as_tensor(attn_np, device=self.device),
                    )
                    raise RuntimeError("text model finished without reaching the probe tap layer")
                except _EarlyExit as stop:
                    h = stop.hidden
        finally:
            handle.remove()

        use_role = (
            role_probe is not None
            and role_probe.tap_layer == lid_probe.tap_layer
            and role_probe.input_dim == lid_probe.input_dim
        )
        out: list[tuple[Optional[np.ndarray], Optional[np.ndarray], int]] = []
        for i in range(int(h.shape[0])):
            idx_np = np.flatnonzero(body_masks[i])
            if idx_np.size == 0:
                out.append((None, None, 0))
                continue
            feats = pool_text_windows(
                _to_numpy(h[i, idx_np]),
                window_tokens=lid_probe.window_tokens,
                hop_tokens=lid_probe.hop_tokens,
                single_window_max=lid_probe.single_window_max,
            )
            lp = np.asarray(lid_probe.window_probabilities_from_features(feats), dtype=np.float32)
            rp = (
                np.asarray(role_probe.window_probabilities_from_features(feats), dtype=np.float32)
                if use_role and role_probe is not None else None
            )
            out.append((lp, rp, int(idx_np.size)))
        del h
        if self.clear_cache_after_call:
            self._empty_cache()
        return out


_PEAK_RSS = 0


def _peak_rss_bytes(current: int) -> int:
    global _PEAK_RSS
    _PEAK_RSS = max(_PEAK_RSS, current)
    return _PEAK_RSS

