"""Apple Silicon (MLX / mlx-vlm) backend for the EmbeddingGemma 2 engine."""

from __future__ import annotations

import base64
import gc
import io
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal, Optional, Sequence, Union

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from PIL import Image

from . import downloads
from .audio_probe import (
    DEFAULT_PROBE_PATH,
    FRAME_RATE_HZ,
    SILENCE_RMS_THRESHOLD,
    AudioLinearProbe,
    AudioProbeResult,
    get_audio_probe,
    trim_silence_and_chunk,
    valid_frame_lengths,
    waveform_rms,
)
from .engine_common import (  # noqa: F401  (re-exported for callers and tests)
    AUDIO_SAMPLE_RATE,
    BACKEND,
    Backend,
    DEFAULT_MODEL_ID,
    MLX_DEFAULT_MODEL_ID,
    MODEL_ALIASES,
    MRL_DIMS,
    ModalityMode,
    MultimodalItem,
    NATIVE_DIM,
    TASK_PROMPTS,
    TORCH_DEFAULT_MODEL_ID,
    VALID_SOFT_TOKENS,
    _FFMPEG_AUDIO_EXTS,
    _FFMPEG_INSTALL_HINT,
    _TASK_ALIASES,
    _available,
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
from .engine_base import EngineBase
from .store import classify_file
from .text_probe import (
    DEFAULT_TEXT_LID_PROBE_PATH,
    DEFAULT_TEXT_ROLE_PROBE_PATH,
    TEXT_TAP_LAYER,
    TextLinearProbe,
    TextProbeResult,
    apply_social_wrapper_mask,
    build_body_token_mask,
    get_text_lid_probe,
    get_text_role_probe,
    is_empty_text,
    normalize_text_nfc,
    pool_text_windows,
    prefix_token_count,
    split_task_prefix,
)

def _patch_embedding_gemma2_processor() -> None:
    """Fix mlx-vlm 0.8.1 compatibility with transformers >= 5.24."""
    from mlx_vlm.models.embedding_gemma2.processing_embedding_gemma2 import (
        EmbeddingGemma2Processor,
    )
    from transformers.processing_utils import ProcessorMixin

    if getattr(EmbeddingGemma2Processor, "_evsearch_patched", False):
        return

    def _compat_merge_kwargs(
        self: Any,
        ModelProcessorKwargs: Any = None,
        tokenizer_init_kwargs: Optional[dict[str, Any]] = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        cleaned = {k: v for k, v in (tokenizer_init_kwargs or {}).items() if v is not None}
        return ProcessorMixin._merge_kwargs(
            self,
            ModelProcessorKwargs,
            tokenizer_init_kwargs=cleaned,
            **kwargs,
        )

    def _compat_validate_inputs(
        self: Any,
        images: Any = None,
        text: Any = None,
        videos: Any = None,
        audio: Any = None,
        **kwargs: Any,
    ) -> None:
        # transformers >= 5.24 checks <|audio|>/<|video|> placeholders inside base validate_inputs,
        # so forward videos and audio explicitly (mlx-vlm 0.8.1 omitted them in super() call).
        ProcessorMixin.validate_inputs(
            self,
            images=images,
            text=text,
            videos=videos,
            audio=audio,
            **kwargs,
        )
        if text is None and images is None and videos is None and audio is None:
            raise ValueError(
                "You must provide at least one of `text`, `images`, `videos`, or `audio`."
            )
        if audio is not None and (
            self.audio_token is None or self.boa_token is None or self.eoa_token is None
        ):
            raise ValueError(
                "Audio inputs were provided, but the tokenizer does not have an `audio_token` defined."
            )

    EmbeddingGemma2Processor._merge_kwargs = _compat_merge_kwargs  # type: ignore[method-assign]
    EmbeddingGemma2Processor.validate_inputs = _compat_validate_inputs  # type: ignore[method-assign]
    EmbeddingGemma2Processor._evsearch_patched = True  # type: ignore[attr-defined]


_TOKENIZER_IGNORED_CONFIG_KEYS = frozenset({
    "tokenizer_class",
    "extra_special_tokens",
    "model_specific_special_tokens",
    "backend",
    "is_local",
    "local_files_only",
    "processor_class",
})


def _load_fast_tokenizer(path: Path) -> Any:
    """Load the Rust tokenizers backend directly without slow Python BPE table rebuilds."""
    tok_json = path / "tokenizer.json"
    tok_cfg = path / "tokenizer_config.json"
    if tok_json.is_file() and tok_cfg.is_file():
        tcfg = json.loads(tok_cfg.read_text(encoding="utf-8"))
        if tcfg.get("tokenizer_class") == "GemmaTokenizer" and tcfg.get("backend") == "tokenizers":
            from transformers import TokenizersBackend

            init_kwargs = {k: v for k, v in tcfg.items() if k not in _TOKENIZER_IGNORED_CONFIG_KEYS}
            init_kwargs.setdefault("padding_side", "left")
            tok = TokenizersBackend(tokenizer_file=str(tok_json), **init_kwargs)
            for key, val in (tcfg.get("model_specific_special_tokens") or {}).items():
                if not hasattr(tok, key):
                    setattr(tok, key, val)
            extra = tcfg.get("extra_special_tokens")
            if extra:
                extras = list(extra.values()) if isinstance(extra, dict) else list(extra)
                if extras:
                    tok.add_special_tokens({"additional_special_tokens": extras})
            return tok

    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(path)


def _load_fast_processor(path: Path, tokenizer: Any) -> Any:
    """Assemble EmbeddingGemma2Processor around an existing tokenizer when available."""
    proc_cfg = path / "processor_config.json"
    if proc_cfg.is_file():
        pcfg = json.loads(proc_cfg.read_text(encoding="utf-8"))
        if pcfg.get("processor_class") == "EmbeddingGemma2Processor":
            from mlx_vlm.models.embedding_gemma2.image_processing_embedding_gemma2 import (
                EmbeddingGemma2ImageProcessor,
            )
            from mlx_vlm.models.embedding_gemma2.processing_embedding_gemma2 import (
                EmbeddingGemma2Processor,
            )
            from mlx_vlm.models.embedding_gemma2.video_processing_embedding_gemma2 import (
                EmbeddingGemma2VideoProcessor,
            )
            from transformers.models.gemma4.feature_extraction_gemma4 import (
                Gemma4AudioFeatureExtractor,
            )

            audio_cfg = dict(pcfg.get("feature_extractor", {}))
            sr = audio_cfg.get("sampling_rate", 16000)
            for name in ("frame_length", "hop_length"):
                if name in audio_cfg:
                    audio_cfg[name + "_ms"] = audio_cfg[name] * 1000 / sr
            return EmbeddingGemma2Processor(
                feature_extractor=Gemma4AudioFeatureExtractor(**audio_cfg),
                image_processor=EmbeddingGemma2ImageProcessor(**pcfg.get("image_processor", {})),
                tokenizer=tokenizer,
                video_processor=EmbeddingGemma2VideoProcessor(**pcfg.get("video_processor", {})),
                image_seq_length=pcfg.get("image_seq_length", 280),
                audio_seq_length=pcfg.get("audio_seq_length", 750),
                audio_ms_per_token=pcfg.get("audio_ms_per_token", 40),
            )

    from mlx_vlm.utils import load_processor

    return load_processor(path, add_detokenizer=False)


def resolve_local_model_path(model_id: str) -> Path:
    """Resolve model path offline-first from Hugging Face cache before hitting the network."""
    direct = Path(model_id).expanduser()
    if direct.exists():
        return direct.resolve()

    # Fast, silent lookup in standard HF hub cache to avoid redundant progress-bar chatter
    snap = cached_model_snapshot(model_id)
    if snap is not None:
        return snap

    from mlx_vlm.utils import get_model_path

    revision = pinned_revision(model_id)
    with downloads.watching(model_cache_dir(model_id), "Downloading the model"):
        return get_model_path(model_id, revision=revision) if revision else get_model_path(model_id)


def _gather_vision_position_embeddings(
    table: mx.array, patch_positions: mx.array, padding_positions: mx.array,
) -> mx.array:
    """Look up each axis of the position table without a dense one-hot matmul."""
    size = table.shape[1]
    valid = (patch_positions >= 0) & (patch_positions < size)
    indices = mx.clip(patch_positions, 0, size - 1)
    selected = table[mx.arange(2), indices]
    # The one-hot lookup contributes zero for out-of-range indices, including -1 padding.
    per_axis = mx.where(valid[..., None], selected, 0.0)
    return mx.where(padding_positions[..., None], 0.0, per_axis.sum(axis=-2))


class _CheckpointedVisionEncoder(nn.Module):
    """Evaluate the original Gemma 4 vision blocks one at a time."""

    def __init__(self, layers: list[nn.Module]) -> None:
        super().__init__()
        self.layers = layers

    def __call__(self, hidden_states: mx.array, positions: mx.array, mask: mx.array) -> mx.array:
        # Finish patch embedding before the first block, then bound the lazy graph to
        # one block at a time. Each block still sees all patches and the original mask.
        mx.eval(hidden_states)
        for layer in self.layers:
            hidden_states = layer(hidden_states, positions, mask)
            mx.eval(hidden_states)
        return hidden_states


def _install_vision_memory_optimizations(tower: Any) -> None:
    from mlx_vlm.models.gemma4.vision import VisionModel, VisionPatchEmbedder, VisionTransformerModel

    # These are instance-local inference optimizations for the known upstream tower.
    if type(tower) is not VisionModel:
        return
    patch_embedder = tower.patch_embedder
    if type(patch_embedder) is VisionPatchEmbedder and patch_embedder.position_embedding_table.shape[0] == 2:
        patch_embedder._position_embeddings = partial(
            _gather_vision_position_embeddings, patch_embedder.position_embedding_table,
        )
    if type(tower.encoder) is VisionTransformerModel:
        tower.encoder = _CheckpointedVisionEncoder(tower.encoder.layers).eval()


class _EvalOutputLayer(nn.Module):
    """Evaluate a submodule's output immediately so intermediates do not accumulate."""

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        out = self.inner(*args, **kwargs)
        mx.eval(*out) if isinstance(out, tuple) else mx.eval(out)
        return out


class _CheckpointedConformerBlock(nn.Module):
    """Evaluate a Conformer block eagerly so intermediates do not accumulate across 12 layers."""

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner

    def __call__(self, x: mx.array, mask: mx.array, causal_valid_mask: mx.array) -> mx.array:
        h = self.inner(x, mask, causal_valid_mask)
        mx.eval(h)
        return h


def _install_audio_memory_optimizations(tower: Any) -> None:
    from mlx_vlm.models.gemma4.audio import AudioEncoder, ConformerBlock, SubSampleConvProjection

    if type(tower) is not AudioEncoder:
        return
    sscp = tower.subsample_conv_projection
    if type(sscp) is SubSampleConvProjection:
        for attr in ("layer0", "layer1", "input_proj_linear"):
            child = getattr(sscp, attr, None)
            if child is not None and not isinstance(child, _EvalOutputLayer):
                setattr(sscp, attr, _EvalOutputLayer(child).eval())
    tower.layers = [
        _CheckpointedConformerBlock(block).eval() if type(block) is ConformerBlock else block
        for block in tower.layers
    ]


class _TappedEncoderLayer(nn.Module):
    """Thin nn.Module wrapper around a TextModel layer to tap L02 mid-pass."""

    def __init__(self, inner: nn.Module, on_hidden: Any) -> None:
        super().__init__()
        self.inner = inner
        self._on_hidden = on_hidden

    def __call__(self, x: mx.array, mask: mx.array, position_ids: mx.array, per_layer_input: Any = None) -> mx.array:
        h = self.inner(x, mask, position_ids, per_layer_input)
        self._on_hidden(h)
        return h


class _CheckpointedTextLayer(nn.Module):
    """Bound the long-sequence lazy graph without changing attention or token coverage."""

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner

    def __call__(self, x: mx.array, mask: mx.array, position_ids: mx.array, per_layer_input: Any = None) -> mx.array:
        h = self.inner(x, mask, position_ids, per_layer_input)
        # Short sequences do not need the per-block synchronization overhead.
        if h.shape[1] >= 512:
            mx.eval(h)
        return h


def _install_text_memory_optimizations(model: Any) -> None:
    from mlx_vlm.models.embedding_gemma2.language import TextModel

    lm = getattr(model, "language_model", None)
    if type(lm) is TextModel and lm.layers and not isinstance(lm.layers[0], _CheckpointedTextLayer):
        # Preserve the upstream block and the existing Layer-2 probe tap verbatim.
        lm.layers = [_CheckpointedTextLayer(layer).eval() for layer in lm.layers]


class EmbeddingEngine(EngineBase):
    """Ultralight Apple Silicon MLX engine for EmbeddingGemma 2 with selective tower loading."""

    _PROCESSOR_TENSORS = "mlx"
    BACKEND_NAME = "Apple MLX"

    def _install_text_probe_tap(self, model: Any) -> None:
        """Tap `language_model.layers[TEXT_TAP_LAYER]` mid-pass so embedding text classifies it for free."""
        lm = getattr(model, "language_model", None)
        if lm is None or len(getattr(lm, "layers", ())) <= TEXT_TAP_LAYER:
            return
        if isinstance(lm.layers[TEXT_TAP_LAYER], _TappedEncoderLayer):
            return

        def _on_hidden(h: mx.array) -> None:
            buf = self._text_probe_capture_buffer
            body_masks = self._pending_text_body_masks
            if buf is None or body_masks is None:
                return
            lid_probe = self._maybe_get_text_lid_probe()
            if lid_probe is None:
                return
            role_probe = self._maybe_get_text_role_probe()
            empty_flags = self._pending_text_empty_flags or [False] * int(h.shape[0])
            for i in range(int(h.shape[0])):
                if empty_flags[i]:
                    buf.append((lid_probe, role_probe, None, None, 0))
                    continue
                idx_np = np.flatnonzero(body_masks[i])
                tok_cnt = int(idx_np.size)
                if tok_cnt == 0:
                    buf.append((lid_probe, role_probe, None, None, 0))
                    continue
                h_body = h[i, mx.array(idx_np)]
                feats = pool_text_windows(
                    h_body,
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
                buf.append((lid_probe, role_probe, lp, rp, tok_cnt))
            if self._checkpoint_text_layers and int(h.shape[1]) >= 512:
                to_eval = [p for _, _, lp, rp, _ in buf for p in (lp, rp) if p is not None]
                if to_eval:
                    mx.eval(*to_eval)

        lm.layers[TEXT_TAP_LAYER] = _TappedEncoderLayer(lm.layers[TEXT_TAP_LAYER], _on_hidden)

    def _install_vision_cache_handoff(self, model: Any) -> None:
        """Materialize projected vision embeddings and clear tower Metal cache before the backbone."""
        if getattr(model, "vision_tower", None) is None or getattr(model, "embed_vision", None) is None:
            return
        orig_get_image_features = model.get_image_features

        def _handoff_get_image_features(pixel_values: mx.array, image_position_ids: mx.array) -> mx.array:
            out = orig_get_image_features(pixel_values, image_position_ids)
            mx.eval(out)
            if self.clear_cache_after_call:
                mx.clear_cache()
            return out

        model.get_image_features = _handoff_get_image_features

    def _install_audio_probe_tap(self, model: Any) -> None:
        """Tap `model.audio_tower` inside `get_audio_features` so embedding audio classifies it for free."""
        if getattr(model, "audio_tower", None) is None:
            return

        def _tapped_get_audio_features(
            input_features: mx.array,
            input_features_mask: Optional[mx.array] = None,
        ) -> mx.array:
            if model.audio_tower is None:
                raise ValueError("Audio inputs require audio_config")
            invalid = (
                mx.zeros(input_features.shape[:2], dtype=mx.bool_)
                if input_features_mask is None
                else ~input_features_mask.astype(mx.bool_)
            )
            features, invalid = model.audio_tower(input_features, invalid)
            valid_lengths = valid_frame_lengths(invalid)  # also required by embedding scatter
            probe = self._maybe_get_audio_probe()
            if probe is not None and self._probe_capture_buffer is not None:
                silence = self._pending_silence_flags or [False] * len(valid_lengths)
                for i, n in enumerate(valid_lengths):
                    probs = probe.window_probabilities(features[i, :n]) if n and not silence[i] else None
                    self._probe_capture_buffer.append((probe, probs, n))

            embedded = model.embed_audio(features)
            out = mx.concatenate(
                [embedded[i, :valid_len] for i, valid_len in enumerate(valid_lengths)],
                axis=0,
            )
            to_eval: list[mx.array] = [out]
            if self._probe_capture_buffer:
                to_eval.extend(p for _, p, _ in self._probe_capture_buffer if p is not None)
            mx.eval(*to_eval)
            del features, invalid, embedded, to_eval
            if self.clear_cache_after_call:
                mx.clear_cache()
            return out

        model.get_audio_features = _tapped_get_audio_features

    def load(self, mode: ModalityMode = "all", *, force_reload: bool = False) -> None:
        """Load EmbeddingGemma 2 weights into Apple unified memory with selective modality towers."""
        with self._lock:
            if not force_reload and _mode_satisfies(self._active_mode, mode):
                self._last_used_at = time.monotonic()
                return

            if self._model is not None:
                self.unload(keep_tokenizer=True)

            t0 = time.perf_counter()
            os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
            _patch_embedding_gemma2_processor()

            from mlx_vlm.embedding_loader import load_embedding_model
            from mlx_vlm.utils import load_config

            path = resolve_local_model_path(self.model_id)
            config = load_config(path)
            if mode in ("text", "text_probe_only"):
                config["vision_config"] = None
                config["audio_config"] = None
            elif mode == "vision":
                config["audio_config"] = None
            elif mode in ("audio", "audio_only"):
                config["vision_config"] = None
            elif mode != "all":
                raise ValueError(f"Unsupported mode {mode!r}")

            # Keep the temporary allocations during preprocessing load separate from MLX weights.
            reuse_cached = self._model_path == path
            if reuse_cached and self._tokenizer is not None:
                tokenizer = self._tokenizer
            else:
                tokenizer = _load_fast_tokenizer(path)
            if mode in ("text", "text_probe_only"):
                processor = self._processor if reuse_cached else None
            elif reuse_cached and self._processor is not None:
                processor = self._processor
                tokenizer = processor.tokenizer
            else:
                processor = _load_fast_processor(path, tokenizer)
                tokenizer = processor.tokenizer

            if mode == "audio_only":
                # Reuse upstream sanitization/quantization, but drop the lazy text
                # and projection graphs before materializing any parameters.
                tower = load_embedding_model(path, config=config, lazy=True).audio_tower
                if tower is None:
                    raise ValueError("The selected model has no audio tower")
                mx.eval(tower.parameters())
                _install_audio_memory_optimizations(tower)
                model = SimpleNamespace(audio_tower=tower)
            elif mode == "text_probe_only":
                # Early-exit at TEXT_TAP_LAYER (layers[:3]) skips 21/24 layers and projections (~158 MB).
                lm = load_embedding_model(path, config=config, lazy=True).language_model
                lm.layers = lm.layers[: TEXT_TAP_LAYER + 1]
                lm.norm = None
                lm.embedding_projection = None
                mx.eval(lm.parameters())
                model = SimpleNamespace(language_model=lm)
            else:
                model = load_embedding_model(path, config=config)
                vision_tower = getattr(model, "vision_tower", None)
                if vision_tower is not None:
                    _install_vision_memory_optimizations(vision_tower)
                    self._install_vision_cache_handoff(model)
                audio_tower = getattr(model, "audio_tower", None)
                if audio_tower is not None:
                    _install_audio_memory_optimizations(audio_tower)
                self._install_audio_probe_tap(model)
                self._install_text_probe_tap(model)
                if self._checkpoint_text_layers:
                    _install_text_memory_optimizations(model)
            gc.collect()
            mx.clear_cache()

            self._model_path = path
            self._model = model
            self._processor = processor
            self._tokenizer = tokenizer
            self._active_mode = mode
            self._load_seconds = time.perf_counter() - t0
            self._last_used_at = time.monotonic()

    def unload(self, *, keep_tokenizer: bool = False) -> None:
        """Release weights and clear the MLX cache, optionally retaining tokenizer and processor."""
        with self._lock:
            self._model = None
            self._active_mode = None
            if not keep_tokenizer:
                self._processor = None
                self._tokenizer = None
                self._model_path = None
            gc.collect()
            mx.clear_cache()

    def memory_stats(self) -> dict[str, Any]:
        """Return current MLX unified memory statistics in MB."""
        return {
            "model_id": self.model_id,
            "loaded": self.is_loaded,
            "active_mode": self._active_mode,
            "load_seconds": round(self._load_seconds, 3) if self.is_loaded else None,
            "mlx_active_mb": round(mx.get_active_memory() / (1024 * 1024), 2),
            "mlx_peak_mb": round(mx.get_peak_memory() / (1024 * 1024), 2),
            "mlx_cache_mb": round(mx.get_cache_memory() / (1024 * 1024), 2),
            "backend": "mlx",
            "device": str(mx.default_device()),
            "peak_mb": round(mx.get_peak_memory() / (1024 * 1024), 2),
        }

    def _run_model(self, model_inputs: dict[str, Any], dim: Optional[int]) -> np.ndarray:
        if self._text_probe_capture_buffer is not None:
            self._pending_text_body_masks = self._compute_text_body_masks(model_inputs)
        mlx_inputs = {
            k: (v if isinstance(v, mx.array) else mx.array(v))
            for k, v in model_inputs.items()
            if k not in ("num_soft_tokens_per_image", "num_soft_tokens_per_video", "video_metadata")
        }
        if hasattr(model_inputs, "clear"):
            model_inputs.clear()
        embeds = self._model(**mlx_inputs).text_embeds
        del mlx_inputs
        pending_audio = self._probe_capture_buffer or []
        pending_text = self._text_probe_capture_buffer or []
        mx.eval(
            embeds,
            *[p for _, p, _ in pending_audio if p is not None],
            *[p for _, _, lp, rp, _ in pending_text for p in (lp, rp) if p is not None],
        )
        arr = np.asarray(embeds.astype(mx.float32), dtype=np.float32)
        del embeds
        if self.clear_cache_after_call:
            mx.clear_cache()
        self._last_used_at = time.monotonic()
        return truncate_and_normalize(arr, dim=dim)

    def _prepare_images_for_processor(
        self,
        sources: Sequence[Union[str, Path, Image.Image, bytes]],
        *,
        max_soft_tokens: Optional[int],
    ) -> tuple[list[Image.Image], list[Image.Image], bool]:
        """Load and downscale images one at a time so multi-image batches never stack full-res RGB buffers."""
        from mlx_vlm.models.embedding_gemma2.image_processing_embedding_gemma2 import (
            EmbeddingGemma2ImageProcessor,
        )
        from mlx_vlm.models.gemma4.processing_gemma4 import get_aspect_ratio_preserving_size

        ip = getattr(self._processor, "image_processor", None) if self._processor is not None else None
        can_preresize = isinstance(ip, EmbeddingGemma2ImageProcessor) and bool(getattr(ip, "do_resize", False))
        budget = 0
        if can_preresize:
            budget = max_soft_tokens if max_soft_tokens is not None else ip.max_soft_tokens
            if budget not in VALID_SOFT_TOKENS:
                can_preresize = False

        images: list[Image.Image] = []
        owned: list[Image.Image] = []
        try:
            for src in sources:
                im = load_image_input(src)
                if can_preresize:
                    max_patches = budget * ip.pooling_kernel_size**2
                    th, tw = get_aspect_ratio_preserving_size(
                        im.height, im.width, ip.patch_size, max_patches, ip.pooling_kernel_size,
                    )
                    if (th, tw) != (im.height, im.width):
                        resized = im.resize((tw, th), ip.resample)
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
        """Run audio_tower + probe head on one waveform batch under lock."""
        inputs = self._processor(audio=batch_wavs, return_tensors="mlx")
        mel = inputs["input_features"]
        if not isinstance(mel, mx.array):
            mel = mx.array(mel)
        mask_in = inputs.get("input_features_mask")
        if mask_in is None:
            invalid = mx.zeros(mel.shape[:2], dtype=mx.bool_)
        else:
            mask_mx = mask_in if isinstance(mask_in, mx.array) else mx.array(mask_in)
            invalid = ~mask_mx.astype(mx.bool_)

        encodings, out_invalid = self._model.audio_tower(mel, invalid)
        lengths = valid_frame_lengths(out_invalid)
        windows = [
            probe.window_probabilities(encodings[i, :n]) if n else None
            for i, n in enumerate(lengths)
        ]
        mx.eval([p for p in windows if p is not None])
        out = [
            (np.asarray(p, dtype=np.float32) if p is not None else None, n)
            for p, n in zip(windows, lengths, strict=True)
        ]
        del encodings, out_invalid, inputs, mel, windows
        if self.clear_cache_after_call:
            mx.clear_cache()
        return out

    def _text_probe_batch_posteriors(
        self,
        lid_probe: TextLinearProbe,
        role_probe: Optional[TextLinearProbe],
        batch_texts: list[str],
        *,
        max_length: int = 1024,
        mask_social_wrappers: bool = False,
    ) -> list[tuple[Optional[np.ndarray], Optional[np.ndarray], int]]:
        """Run early-exit L02 text layers + linear probe heads on one batch under lock."""
        lm = self._model.language_model
        tap_layer = lid_probe.tap_layer
        if tap_layer < 0 or tap_layer >= len(lm.layers):
            raise ValueError(
                f"Text probe tap_layer={tap_layer} unavailable in active mode {self._active_mode!r}"
            )

        pref_lens = [
            prefix_token_count(self._tokenizer, split_task_prefix(t)[0])
            for t in batch_texts
        ]
        encoded, offsets = self._encode_text_batch(
            batch_texts, max_length=max_length, need_offsets=mask_social_wrappers
        )
        ids_np = encoded["input_ids"]
        attn_np = encoded["attention_mask"]
        pad_id = getattr(lm.config, "pad_token_id", None)
        body_masks = build_body_token_mask(
            ids_np,
            attn_np,
            bos_id=getattr(self._tokenizer, "bos_token_id", None),
            eos_id=getattr(self._tokenizer, "eos_token_id", None),
            pad_id=pad_id,
            prefix_lens=pref_lens,
        )
        if mask_social_wrappers and offsets is not None:
            body_masks = apply_social_wrapper_mask(body_masks, batch_texts, offsets)

        ids = mx.array(ids_np)
        attn = mx.array(attn_np)
        emb = lm.embed_tokens(ids)
        emb = emb * mx.array(lm.config.hidden_size ** 0.5, dtype=emb.dtype)
        ple = lm.ple(emb) if lm.ple is not None else None
        seq_len = int(emb.shape[1])
        full_mask = attn[:, None, None, :].astype(mx.bool_)
        positions = mx.arange(seq_len)
        pos_ids = positions[None]
        sliding_mask = full_mask & (
            mx.abs(positions[:, None] - positions[None, :]) <= lm.config.sliding_window
        )

        h = emb
        for li in range(tap_layer + 1):
            layer_mask = (
                sliding_mask if lm.config.layer_types[li] == "sliding_attention" else full_mask
            )
            h = lm.layers[li](h, layer_mask, pos_ids, None if ple is None else ple[:, :, li])

        use_role = (
            role_probe is not None
            and role_probe.tap_layer == lid_probe.tap_layer
            and role_probe.input_dim == lid_probe.input_dim
        )
        pending: list[tuple[Optional[mx.array], Optional[mx.array], int]] = []
        for i in range(int(h.shape[0])):
            idx_np = np.flatnonzero(body_masks[i])
            tok_cnt = int(idx_np.size)
            if tok_cnt == 0:
                pending.append((None, None, 0))
                continue
            feats = pool_text_windows(
                h[i, mx.array(idx_np)],
                window_tokens=lid_probe.window_tokens,
                hop_tokens=lid_probe.hop_tokens,
                single_window_max=lid_probe.single_window_max,
            )
            lp = lid_probe.window_probabilities_from_features(feats)
            rp = role_probe.window_probabilities_from_features(feats) if use_role else None
            pending.append((lp, rp, tok_cnt))

        mx.eval([p for lp, rp, _ in pending for p in (lp, rp) if p is not None])
        out = [
            (
                np.asarray(lp, dtype=np.float32) if lp is not None else None,
                np.asarray(rp, dtype=np.float32) if rp is not None else None,
                tok_cnt,
            )
            for lp, rp, tok_cnt in pending
        ]
        del h, emb, ple, ids, attn, pending
        if self.clear_cache_after_call:
            mx.clear_cache()
        return out