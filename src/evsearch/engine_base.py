"""Backend-independent orchestration shared by the MLX and PyTorch engines.

Batching, task prefixes, placeholder insertion, probe bookkeeping and file
routing live here. A backend subclass supplies model loading, the forward
pass, image pre-resizing and the early-exit probe passes.
"""

from __future__ import annotations

import tempfile
import threading
import time
from pathlib import Path
from typing import Any, ClassVar, Optional, Sequence, Union

import numpy as np
from PIL import Image

from .audio_probe import (
    DEFAULT_PROBE_PATH,
    FRAME_RATE_HZ,
    SILENCE_RMS_THRESHOLD,
    AudioLinearProbe,
    AudioProbeResult,
    get_audio_probe,
    trim_silence_and_chunk,
    waveform_rms,
)
from .engine_common import (
    AUDIO_SAMPLE_RATE,
    DEFAULT_IMAGE_SOFT_TOKENS,
    NATIVE_DIM,
    ModalityMode,
    MultimodalItem,
    _decode_data_uri,
    _merge_modes,
    _mode_satisfies,
    format_text_with_task,
    has_audio_stream,
    load_audio_input,
    read_text_file,
    resolve_model_id,
)
from .store import classify_file
from .text_probe import (
    DEFAULT_TEXT_LID_PROBE_PATH,
    DEFAULT_TEXT_ROLE_PROBE_PATH,
    TextLinearProbe,
    TextProbeResult,
    apply_social_wrapper_mask,
    build_body_token_mask,
    get_text_lid_probe,
    get_text_role_probe,
    is_empty_text,
    normalize_text_nfc,
    prefix_token_count,
    split_task_prefix,
)


class EngineBase:
    """Shared engine behaviour; subclasses implement the backend hooks below."""

    #: ``return_tensors`` value for the Hugging Face / mlx-vlm processor.
    _PROCESSOR_TENSORS: ClassVar[str] = "np"
    #: Human-readable backend name for `info` and server metadata.
    BACKEND_NAME: ClassVar[str] = "base"

    # --- backend hooks ---------------------------------------------------------

    def load(self, mode: ModalityMode = "all", *, force_reload: bool = False) -> None:
        raise NotImplementedError

    def unload(self, *, keep_tokenizer: bool = False) -> None:
        raise NotImplementedError

    def memory_stats(self) -> dict[str, Any]:
        raise NotImplementedError

    def _run_model(self, model_inputs: dict[str, Any], dim: Optional[int]) -> np.ndarray:
        raise NotImplementedError

    def _prepare_images_for_processor(
        self,
        sources: Sequence[Union[str, Path, Image.Image, bytes]],
        *,
        max_soft_tokens: Optional[int],
    ) -> tuple[list[Image.Image], list[Image.Image], bool]:
        raise NotImplementedError

    def _audio_probe_batch_posteriors(
        self, probe: AudioLinearProbe, batch_wavs: list[np.ndarray],
    ) -> list[tuple[Optional[np.ndarray], int]]:
        raise NotImplementedError

    def _text_probe_batch_posteriors(
        self,
        lid_probe: TextLinearProbe,
        role_probe: Optional[TextLinearProbe],
        batch_texts: list[str],
        *,
        max_length: int = 1024,
        mask_social_wrappers: bool = False,
    ) -> list[tuple[Optional[np.ndarray], Optional[np.ndarray], int]]:
        raise NotImplementedError

    # --- shared behaviour --------------------------------------------------------

    def __init__(
        self,
        model_id: Optional[str] = None,
        *,
        mode: Optional[ModalityMode] = None,
        auto_upgrade: bool = True,
        clear_cache_after_call: bool = True,
        probe_path: Optional[Union[str, Path]] = None,
        text_probe_path: Optional[Union[str, Path]] = None,
        text_role_probe_path: Optional[Union[str, Path]] = None,
        mask_social_wrappers: bool = False,
        checkpoint_text_layers: bool = False,
    ) -> None:
        self.model_id = resolve_model_id(model_id)
        self.auto_upgrade = auto_upgrade
        self.clear_cache_after_call = clear_cache_after_call
        self._checkpoint_text_layers = checkpoint_text_layers
        self.mask_social_wrappers = bool(mask_social_wrappers)
        self._probe_path: Optional[str] = str(Path(probe_path).expanduser().resolve()) if probe_path else None
        self._text_probe_path: Optional[str] = (
            str(Path(text_probe_path).expanduser().resolve()) if text_probe_path else None
        )
        self._text_role_probe_path: Optional[str] = (
            str(Path(text_role_probe_path).expanduser().resolve()) if text_role_probe_path else None
        )

        self._lock = threading.RLock()
        self._model: Any = None
        self._processor: Any = None
        self._tokenizer: Any = None
        self._active_mode: Optional[ModalityMode] = None
        self._model_path: Optional[Path] = None
        self._last_used_at: float = 0.0
        self._load_seconds: float = 0.0
        self._last_audio_probes: list[AudioProbeResult] = []
        self._last_item_audio_probes: list[list[AudioProbeResult]] = []
        self._probe_capture_buffer: Optional[list[tuple[AudioLinearProbe, Optional[Any], int]]] = None
        self._pending_silence_flags: Optional[list[bool]] = None

        self._last_text_probes: list[TextProbeResult] = []
        self._last_item_text_probes: list[Optional[TextProbeResult]] = []
        self._text_probe_capture_buffer: Optional[
            list[tuple[TextLinearProbe, Optional[TextLinearProbe], Optional[Any], Optional[Any], int]]
        ] = None
        self._pending_text_prefix_lens: Optional[list[int]] = None
        self._pending_text_empty_flags: Optional[list[bool]] = None
        self._pending_text_body_masks: Optional[np.ndarray] = None
        self._pending_text_strings: Optional[list[str]] = None
        self._pending_text_offsets: Optional[Any] = None
        self._pending_mask_social_wrappers: bool = self.mask_social_wrappers

        if mode is not None:
            self.load(mode)

    @property
    def active_mode(self) -> Optional[ModalityMode]:
        return self._active_mode

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def last_used_at(self) -> float:
        return self._last_used_at

    @property
    def last_audio_probes(self) -> list[AudioProbeResult]:
        """Audio probe results captured from the most recent audio/multimodal call."""
        return list(self._last_audio_probes)

    @property
    def last_item_audio_probes(self) -> list[list[AudioProbeResult]]:
        """Per-item audio probe results captured from the most recent `embed_items` call."""
        return [list(p) for p in self._last_item_audio_probes]

    @property
    def last_text_probes(self) -> list[TextProbeResult]:
        """Text probe results captured from the most recent text/multimodal call."""
        return list(self._last_text_probes)

    @property
    def last_item_text_probes(self) -> list[Optional[TextProbeResult]]:
        """Per-item text probe results captured from the most recent `embed_items` call."""
        return list(self._last_item_text_probes)

    def _maybe_get_audio_probe(self) -> Optional[AudioLinearProbe]:
        if self._probe_path is not None:
            return get_audio_probe(self._probe_path)
        if DEFAULT_PROBE_PATH.is_file():
            return get_audio_probe(None)
        return None

    def _maybe_get_text_lid_probe(self) -> Optional[TextLinearProbe]:
        if self._text_probe_path is not None:
            return get_text_lid_probe(self._text_probe_path)
        if DEFAULT_TEXT_LID_PROBE_PATH.is_file():
            return get_text_lid_probe(None)
        return None

    def _maybe_get_text_role_probe(self) -> Optional[TextLinearProbe]:
        if self._text_role_probe_path is not None:
            return get_text_role_probe(self._text_role_probe_path)
        if DEFAULT_TEXT_ROLE_PROBE_PATH.is_file():
            return get_text_role_probe(None)
        return None

    def ensure_mode(self, needed: ModalityMode) -> None:
        """Ensure loaded towers satisfy `needed`, upgrading cleanly if auto_upgrade is enabled."""
        with self._lock:
            if _mode_satisfies(self._active_mode, needed):
                self._last_used_at = time.monotonic()
                return
            if self._model is not None and not self.auto_upgrade:
                raise RuntimeError(
                    f"Loaded mode {self._active_mode!r} cannot handle {needed!r} inputs. "
                    "Reload with a broader --mode or enable auto_upgrade."
                )
            target = _merge_modes(self._active_mode, needed)
            self.load(target, force_reload=True)

    def _encode_text_batch(
        self,
        texts: list[str],
        *,
        max_length: int,
        need_offsets: bool = False,
    ) -> tuple[dict[str, Any], Optional[Any]]:
        kwargs: dict[str, Any] = {
            "padding": True,
            "truncation": True,
            "max_length": max_length,
            "return_tensors": "np",
        }
        if need_offsets and getattr(self._tokenizer, "is_fast", False):
            kwargs["return_offsets_mapping"] = True
        encoded = dict(self._tokenizer(texts, **kwargs))
        offsets = encoded.pop("offset_mapping", None)
        return encoded, offsets

    def _compute_text_body_masks(self, model_inputs: dict[str, Any]) -> Optional[np.ndarray]:
        if "input_ids" not in model_inputs:
            return None
        ids_np = np.asarray(model_inputs["input_ids"])
        if "attention_mask" in model_inputs:
            attn_np = np.asarray(model_inputs["attention_mask"])
        elif "mask" in model_inputs:
            attn_np = np.asarray(model_inputs["mask"])
        else:
            attn_np = np.ones_like(ids_np)

        cfg = getattr(self._model, "config", None)
        media_ids: list[int] = []
        pad_id = getattr(self._tokenizer, "pad_token_id", None)
        if cfg is not None:
            for attr in (
                "image_token_id",
                "video_token_id",
                "audio_token_id",
                "boi_token_id",
                "eoi_token_id",
                "boa_token_id",
                "eoa_token_id",
                "eoa_token_index",
            ):
                val = getattr(cfg, attr, None)
                if val is not None:
                    media_ids.append(int(val))
            tcfg = getattr(cfg, "text_config", None)
            if tcfg is not None and getattr(tcfg, "pad_token_id", None) is not None:
                pad_id = int(tcfg.pad_token_id)

        bos_id = getattr(self._tokenizer, "bos_token_id", None)
        eos_id = getattr(self._tokenizer, "eos_token_id", None)
        whitespace_ids: list[int] = []
        if media_ids and self._tokenizer is not None and np.isin(ids_np, media_ids).any():
            special_set = set(media_ids)
            for sid in (bos_id, eos_id, pad_id):
                if sid is not None:
                    special_set.add(int(sid))
            for tid in np.unique(ids_np).tolist():
                if tid in special_set:
                    continue
                piece = self._tokenizer.decode([int(tid)], skip_special_tokens=False)
                if piece and piece.strip() == "":
                    whitespace_ids.append(int(tid))

        masks = build_body_token_mask(
            ids_np,
            attn_np,
            bos_id=bos_id,
            eos_id=eos_id,
            pad_id=pad_id,
            media_token_ids=media_ids,
            prefix_lens=self._pending_text_prefix_lens,
            whitespace_token_ids=whitespace_ids,
        )
        if (
            self._pending_mask_social_wrappers
            and self._pending_text_strings is not None
            and self._pending_text_offsets is not None
        ):
            masks = apply_social_wrapper_mask(masks, self._pending_text_strings, self._pending_text_offsets)
        return masks

    @staticmethod
    def _materialize_text_probes(
        pending_text: list[
            tuple[TextLinearProbe, Optional[TextLinearProbe], Optional[Any], Optional[Any], int]
        ],
        *,
        en_threshold: Optional[float] = None,
    ) -> list[TextProbeResult]:
        out: list[TextProbeResult] = []
        for lid_p, role_p, lp, rp, tok_cnt in pending_text:
            if lp is None or tok_cnt == 0:
                out.append(lid_p.empty_result(en_threshold=en_threshold))
            else:
                out.append(
                    lid_p.aggregate_windows(
                        np.asarray(lp, dtype=np.float32),
                        en_threshold=en_threshold,
                        token_count=tok_cnt,
                        role_probabilities=None if rp is None else np.asarray(rp, dtype=np.float32),
                        role_probe=role_p,
                    )
                )
        return out

    def embed_texts(
        self,
        texts: Sequence[str],
        *,
        task: Optional[str] = None,
        titles: Optional[Sequence[Optional[str]]] = None,
        dim: Optional[int] = None,
        batch_size: int = 16,
        mask_social_wrappers: Optional[bool] = None,
    ) -> np.ndarray:
        """Embed one or more text/code strings using the lightweight text backbone."""
        if not texts:
            self._last_text_probes = []
            out_dim = dim or NATIVE_DIM
            return np.empty((0, out_dim), dtype=np.float32)

        if titles is not None and len(titles) != len(texts):
            raise ValueError("`titles` must have the same length as `texts`.")

        use_social_mask = (
            self.mask_social_wrappers if mask_social_wrappers is None else bool(mask_social_wrappers)
        )
        formatted = [
            format_text_with_task(
                normalize_text_nfc(t),
                task=task,
                title=titles[i] if titles is not None else None,
            )
            for i, t in enumerate(texts)
        ]

        with self._lock:
            self.ensure_mode("text")
            pref_lens = [prefix_token_count(self._tokenizer, split_task_prefix(ft)[0]) for ft in formatted]
            empty_flags = [is_empty_text(split_task_prefix(ft)[1]) for ft in formatted]
            batches: list[np.ndarray] = []
            captured_probes: list[TextProbeResult] = []
            for start in range(0, len(formatted), batch_size):
                chunk = formatted[start : start + batch_size]
                encoded, offsets = self._encode_text_batch(
                    chunk, max_length=8192, need_offsets=use_social_mask
                )
                pending_text: list[
                    tuple[TextLinearProbe, Optional[TextLinearProbe], Optional[Any], Optional[Any], int]
                ] = []
                self._text_probe_capture_buffer = pending_text
                self._pending_text_prefix_lens = pref_lens[start : start + batch_size]
                self._pending_text_empty_flags = empty_flags[start : start + batch_size]
                self._pending_text_strings = chunk
                self._pending_text_offsets = offsets
                self._pending_mask_social_wrappers = use_social_mask
                try:
                    batches.append(self._run_model(encoded, dim=dim))
                finally:
                    self._text_probe_capture_buffer = None
                    self._pending_text_prefix_lens = None
                    self._pending_text_empty_flags = None
                    self._pending_text_body_masks = None
                    self._pending_text_strings = None
                    self._pending_text_offsets = None
                    self._pending_mask_social_wrappers = self.mask_social_wrappers
                captured_probes.extend(self._materialize_text_probes(pending_text))
            self._last_text_probes = captured_probes
            return np.vstack(batches)

    def embed_items(
        self,
        items: Sequence[MultimodalItem],
        *,
        dim: Optional[int] = None,
        max_soft_tokens: Optional[int] = None,
        fps: int = 1,
        max_frames: int = 32,
        add_timestamps: bool = False,
    ) -> np.ndarray:
        """Embed a sequence of homogeneous or heterogeneous multimodal items."""
        if not items:
            self._last_audio_probes = []
            self._last_item_audio_probes = []
            self._last_text_probes = []
            self._last_item_text_probes = []
            out_dim = dim or NATIVE_DIM
            return np.empty((0, out_dim), dtype=np.float32)

        # Fast path: all items are pure text
        if all(not (it.images or it.audio or it.videos) for it in items):
            self._last_audio_probes = []
            self._last_item_audio_probes = [[] for _ in items]
            formatted = [
                format_text_with_task(normalize_text_nfc(it.text or ""), task=it.task, title=it.title)
                for it in items
            ]
            with self._lock:
                self.ensure_mode("text")
                pref_lens = [prefix_token_count(self._tokenizer, split_task_prefix(ft)[0]) for ft in formatted]
                empty_flags = [is_empty_text(split_task_prefix(ft)[1]) for ft in formatted]
                encoded, offsets = self._encode_text_batch(
                    formatted, max_length=8192, need_offsets=self.mask_social_wrappers
                )
                pending_text: list[
                    tuple[TextLinearProbe, Optional[TextLinearProbe], Optional[Any], Optional[Any], int]
                ] = []
                self._text_probe_capture_buffer = pending_text
                self._pending_text_prefix_lens = pref_lens
                self._pending_text_empty_flags = empty_flags
                self._pending_text_strings = formatted
                self._pending_text_offsets = offsets
                self._pending_mask_social_wrappers = self.mask_social_wrappers
                try:
                    vecs = self._run_model(encoded, dim=dim)
                finally:
                    self._text_probe_capture_buffer = None
                    self._pending_text_prefix_lens = None
                    self._pending_text_empty_flags = None
                    self._pending_text_body_masks = None
                    self._pending_text_strings = None
                    self._pending_text_offsets = None
                    self._pending_mask_social_wrappers = self.mask_social_wrappers
                text_results = self._materialize_text_probes(pending_text)
                self._last_text_probes = list(text_results)
                self._last_item_text_probes = list(text_results)
                return vecs

        needed: ModalityMode = "text"
        for it in items:
            needed = _merge_modes(needed, it.required_mode())

        with self._lock:
            self.ensure_mode(needed)
            results: list[np.ndarray] = []
            flat_probes: list[AudioProbeResult] = []
            item_probes: list[list[AudioProbeResult]] = []
            flat_text_probes: list[TextProbeResult] = []
            item_text_probes: list[Optional[TextProbeResult]] = []
            for item in items:
                pending: list[tuple[AudioLinearProbe, Optional[Any], int]] = []
                pending_text: list[
                    tuple[TextLinearProbe, Optional[TextLinearProbe], Optional[Any], Optional[Any], int]
                ] = []
                has_user_text = item.text is not None and not is_empty_text(item.text)
                if has_user_text:
                    ft = format_text_with_task(item.text or "", task=item.task, title=item.title)
                    self._pending_text_prefix_lens = [prefix_token_count(self._tokenizer, split_task_prefix(ft)[0])]
                    self._pending_text_empty_flags = [False]
                else:
                    self._pending_text_prefix_lens = [0]
                    self._pending_text_empty_flags = [True]

                self._probe_capture_buffer = pending
                self._text_probe_capture_buffer = pending_text
                try:
                    results.append(
                        self._embed_single_multimodal(
                            item,
                            dim=dim,
                            max_soft_tokens=max_soft_tokens,
                            fps=fps,
                            max_frames=max_frames,
                            add_timestamps=add_timestamps,
                        )
                    )
                finally:
                    self._probe_capture_buffer = None
                    self._pending_silence_flags = None
                    self._text_probe_capture_buffer = None
                    self._pending_text_prefix_lens = None
                    self._pending_text_empty_flags = None
                    self._pending_text_body_masks = None
                buf = [
                    probe.silence_result() if p is None else probe.aggregate_windows(
                        np.asarray(p), duration_seconds=n / FRAME_RATE_HZ,
                    )
                    for probe, p, n in pending
                ]
                item_probes.append(buf)
                flat_probes.extend(buf)
                if has_user_text and pending_text:
                    tp = self._materialize_text_probes(pending_text)[0]
                    item_text_probes.append(tp)
                    flat_text_probes.append(tp)
                else:
                    item_text_probes.append(None)
            self._last_item_audio_probes = item_probes
            self._last_audio_probes = flat_probes
            self._last_item_text_probes = item_text_probes
            self._last_text_probes = flat_text_probes
            return np.vstack(results)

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
        # Pure text item inside mixed batch
        if not (item.images or item.audio or item.videos):
            prompt = format_text_with_task(item.text or "", task=item.task, title=item.title)
            encoded = self._tokenizer(
                [prompt], padding=True, truncation=True, max_length=8192, return_tensors="np"
            )
            return self._run_model(encoded, dim=dim)

        if max_soft_tokens is None and item.images and not item.videos:
            max_soft_tokens = DEFAULT_IMAGE_SOFT_TOKENS
        images: Optional[list[Image.Image]] = None
        owned_images: list[Image.Image] = []
        pre_resized = False
        temp_dir: Optional[tempfile.TemporaryDirectory[str]] = None
        video_sources: list[str] = []
        try:
            if item.images:
                images, owned_images, pre_resized = self._prepare_images_for_processor(
                    item.images, max_soft_tokens=max_soft_tokens,
                )
            audio_waves = [load_audio_input(a) for a in item.audio] if item.audio else []
            if item.videos:
                for idx, vid in enumerate(item.videos):
                    if isinstance(vid, bytes):
                        temp_dir = temp_dir or tempfile.TemporaryDirectory(prefix="evsearch_vid_")
                        tmp_path = Path(temp_dir.name) / f"video_{idx}.mp4"
                        tmp_path.write_bytes(vid)
                        vid_str = str(tmp_path)
                    elif isinstance(vid, str) and vid.startswith("data:"):
                        temp_dir = temp_dir or tempfile.TemporaryDirectory(prefix="evsearch_vid_")
                        tmp_path = Path(temp_dir.name) / f"video_{idx}.mp4"
                        tmp_path.write_bytes(_decode_data_uri(vid))
                        vid_str = str(tmp_path)
                    elif isinstance(vid, str) and vid.startswith(("http://", "https://")):
                        vid_str = vid
                    else:
                        p = Path(str(vid)).expanduser().resolve()
                        if not p.exists():
                            raise FileNotFoundError(f"Video file not found: {vid}")
                        vid_str = str(p)

                    video_sources.append(vid_str)
                    if item.with_video_audio and has_audio_stream(vid_str):
                        audio_waves.append(load_audio_input(vid_str))

            videos = video_sources if video_sources else None
            audio = audio_waves if audio_waves else None
            self._pending_silence_flags = (
                [waveform_rms(w) <= SILENCE_RMS_THRESHOLD for w in audio_waves]
                if audio_waves
                else None
            )

            # Construct text prompt with exact placeholder count when text is supplied
            text_arg: Optional[list[str]] = None
            if item.text is not None and item.text != "":
                txt = format_text_with_task(item.text, task=item.task, title=item.title)
                missing_tokens: list[str] = []
                if images:
                    existing = txt.count("<|image|>")
                    if existing < len(images):
                        missing_tokens.extend(["<|image|>"] * (len(images) - existing))
                if videos:
                    existing = txt.count("<|video|>")
                    if existing < len(videos):
                        missing_tokens.extend(["<|video|>"] * (len(videos) - existing))
                if audio:
                    existing = txt.count("<|audio|>")
                    if existing < len(audio):
                        missing_tokens.extend(["<|audio|>"] * (len(audio) - existing))
                if missing_tokens:
                    txt = f"{txt} {' '.join(missing_tokens)}"
                text_arg = [txt]
            elif item.task or item.title:
                # Apply task/title prefix even when only media is provided if caller asked explicitly
                placeholders: list[str] = []
                if images:
                    placeholders.extend(["<|image|>"] * len(images))
                if videos:
                    placeholders.extend(["<|video|>"] * len(videos))
                if audio:
                    placeholders.extend(["<|audio|>"] * len(audio))
                text_arg = [
                    format_text_with_task(" ".join(placeholders), task=item.task, title=item.title)
                ]

            proc_kwargs: dict[str, Any] = {"return_tensors": self._PROCESSOR_TENSORS}
            if images is not None:
                img_kwargs: dict[str, Any] = {}
                if max_soft_tokens is not None:
                    img_kwargs["max_soft_tokens"] = max_soft_tokens
                if pre_resized:
                    img_kwargs["do_resize"] = False
                if img_kwargs:
                    proc_kwargs["images_kwargs"] = img_kwargs
            if videos is not None:
                v_kwargs: dict[str, Any] = {
                    "fps": fps,
                    "max_frames": max_frames,
                    "add_timestamps": add_timestamps,
                }
                if max_soft_tokens is not None:
                    v_kwargs["max_soft_tokens"] = max_soft_tokens
                proc_kwargs["videos_kwargs"] = v_kwargs

            # When multiple images belong to ONE sample, pass nested [[img1, img2]]
            images_arg = [images] if images is not None else None
            inputs = self._processor(
                text=text_arg,
                images=images_arg,
                videos=videos,
                audio=audio,
                **proc_kwargs,
            )
            for im in owned_images:
                im.close()
            owned_images.clear()
            del images, images_arg, audio_waves, audio
            return self._run_model(inputs, dim=dim)
        finally:
            for im in owned_images:
                im.close()
            if temp_dir is not None:
                temp_dir.cleanup()

    def embed_images(
        self,
        images: Sequence[Union[str, Path, Image.Image, bytes]],
        *,
        texts: Optional[Sequence[Optional[str]]] = None,
        task: Optional[str] = None,
        max_soft_tokens: Optional[int] = None,
        dim: Optional[int] = None,
    ) -> np.ndarray:
        items = [
            MultimodalItem(
                text=texts[i] if texts is not None else None,
                images=[img],
                task=task,
            )
            for i, img in enumerate(images)
        ]
        return self.embed_items(items, dim=dim, max_soft_tokens=max_soft_tokens)

    def embed_audio(
        self,
        audios: Sequence[Union[str, Path, np.ndarray, bytes]],
        *,
        texts: Optional[Sequence[Optional[str]]] = None,
        task: Optional[str] = None,
        dim: Optional[int] = None,
    ) -> np.ndarray:
        items = [
            MultimodalItem(
                text=texts[i] if texts is not None else None,
                audio=[a],
                task=task,
            )
            for i, a in enumerate(audios)
        ]
        return self.embed_items(items, dim=dim)

    def classify_audio(
        self,
        audios: Sequence[Union[str, Path, np.ndarray, bytes]],
        *,
        en_threshold: Optional[float] = None,
        probe_path: Optional[Union[str, Path]] = None,
        batch_size: int = 8,
    ) -> list[AudioProbeResult]:
        """Detect spoken languages and non-speech using only the audio tower.

        Skips the 24-layer Gemma 4 language backbone completely and short-circuits silent clips
        (`rms <= 0.003` / `-50 dBFS`) on CPU without touching the GPU.
        """
        if not audios:
            self._last_audio_probes = []
            return []

        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        resolved_probe = (
            str(Path(probe_path).expanduser().resolve())
            if probe_path is not None
            else self._probe_path
        )
        probe = get_audio_probe(resolved_probe)
        waveforms = [load_audio_input(a) for a in audios]

        results: list[Optional[AudioProbeResult]] = [None] * len(waveforms)
        active_indices: list[int] = []
        for idx, wav in enumerate(waveforms):
            if waveform_rms(wav) <= SILENCE_RMS_THRESHOLD:
                results[idx] = probe.silence_result(en_threshold=en_threshold)
            else:
                active_indices.append(idx)

        if active_indices:
            with self._lock:
                self.ensure_mode("audio_only")
                for start in range(0, len(active_indices), batch_size):
                    batch_idxs = active_indices[start : start + batch_size]
                    batch_wavs = [waveforms[i] for i in batch_idxs]
                    batch_out = self._audio_probe_batch_posteriors(probe, batch_wavs)
                    for idx, (probs_np, n) in zip(batch_idxs, batch_out, strict=True):
                        results[idx] = (
                            probe.aggregate_windows(
                                probs_np, en_threshold=en_threshold, duration_seconds=n / FRAME_RATE_HZ,
                            )
                            if probs_np is not None else probe.silence_result(en_threshold=en_threshold)
                        )
                self._last_used_at = time.monotonic()

        final_results = [r if r is not None else probe.silence_result(en_threshold=en_threshold) for r in results]
        self._last_audio_probes = final_results
        return final_results

    def classify_long_audio(
        self,
        audio: Union[str, Path, np.ndarray, bytes],
        *,
        en_threshold: Optional[float] = None,
        probe_path: Optional[Union[str, Path]] = None,
        max_chunk_seconds: float = 30.0,
        max_chunks: Optional[int] = None,
        batch_size: int = 4,
    ) -> dict[str, Any]:
        """Classify long recordings by trimming >1 s silence and aggregating <=30 s chunks."""
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if max_chunk_seconds <= 0:
            raise ValueError("max_chunk_seconds must be positive")

        wav = load_audio_input(audio)
        total_seconds = float(len(wav) / AUDIO_SAMPLE_RATE)
        if len(wav) <= int(round(max_chunk_seconds * AUDIO_SAMPLE_RATE)):
            res = self.classify_audio([wav], en_threshold=en_threshold, probe_path=probe_path)[0]
            return {
                "result": res,
                "total_seconds": total_seconds,
                "active_seconds": 0.0 if res.is_silence else total_seconds,
                "num_chunks": 1,
                "chunk_labels": [res.label],
                "truncated": False,
            }

        resolved_probe = (
            str(Path(probe_path).expanduser().resolve())
            if probe_path is not None
            else self._probe_path
        )
        probe = get_audio_probe(resolved_probe)
        chunks, active_seconds = trim_silence_and_chunk(
            wav, sr=AUDIO_SAMPLE_RATE, max_chunk_seconds=max_chunk_seconds,
        )
        truncated = False
        if max_chunks is not None and max_chunks >= 0 and len(chunks) > max_chunks:
            chunks = chunks[:max_chunks]
            active_seconds = float(sum(len(c) for c in chunks) / AUDIO_SAMPLE_RATE)
            truncated = True

        chunk_prob_arrays: list[np.ndarray] = []
        chunk_labels: list[str] = []
        evaluated_frames = 0
        if chunks:
            with self._lock:
                self.ensure_mode("audio_only")
                for start in range(0, len(chunks), batch_size):
                    batch_out = self._audio_probe_batch_posteriors(
                        probe, chunks[start : start + batch_size],
                    )
                    for probs_np, n in batch_out:
                        if probs_np is None or n == 0:
                            continue
                        chunk_prob_arrays.append(probs_np)
                        chunk_res = probe.aggregate_windows(
                            probs_np, en_threshold=en_threshold, duration_seconds=n / FRAME_RATE_HZ,
                        )
                        chunk_labels.append(chunk_res.label)
                        evaluated_frames += n
                self._last_used_at = time.monotonic()

        if not chunk_prob_arrays:
            res = probe.silence_result(en_threshold=en_threshold)
            self._last_audio_probes = [res]
            return {
                "result": res,
                "total_seconds": total_seconds,
                "active_seconds": 0.0,
                "num_chunks": 0,
                "chunk_labels": [],
                "truncated": truncated,
            }

        all_probs = np.vstack(chunk_prob_arrays)
        res = probe.aggregate_windows(
            all_probs, en_threshold=en_threshold, duration_seconds=evaluated_frames / FRAME_RATE_HZ,
        )
        self._last_audio_probes = [res]
        return {
            "result": res,
            "total_seconds": total_seconds,
            "active_seconds": active_seconds,
            "num_chunks": len(chunk_prob_arrays),
            "chunk_labels": chunk_labels,
            "truncated": truncated,
        }

    def classify_text(
        self,
        texts: Sequence[str],
        *,
        en_threshold: Optional[float] = None,
        probe_path: Optional[Union[str, Path]] = None,
        role_probe_path: Optional[Union[str, Path]] = None,
        batch_size: int = 16,
        max_length: int = 1024,
        max_batch_tokens: int = 1024,
        mask_social_wrappers: Optional[bool] = None,
    ) -> list[TextProbeResult]:
        """Detect written language, code/noise, and content role via L02 early-exit.

        Loads only `embed_tokens`, `ple`, and `layers[0..2]` (~158 MB RAM in 8-bit) when
        called cold, and short-circuits empty/whitespace strings on CPU without touching GPU.
        """
        if not texts:
            self._last_text_probes = []
            return []
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if max_length < 1 or max_batch_tokens < 1:
            raise ValueError("max_length and max_batch_tokens must be positive")

        resolved_lid = (
            str(Path(probe_path).expanduser().resolve())
            if probe_path is not None
            else self._text_probe_path
        )
        lid_probe = get_text_lid_probe(resolved_lid)
        if role_probe_path is not None:
            role_probe: Optional[TextLinearProbe] = get_text_role_probe(
                str(Path(role_probe_path).expanduser().resolve())
            )
        else:
            role_probe = self._maybe_get_text_role_probe()

        norm_texts = [normalize_text_nfc(t) for t in texts]
        results: list[Optional[TextProbeResult]] = [None] * len(norm_texts)
        active_indices: list[int] = []
        for idx, raw in enumerate(norm_texts):
            _, body = split_task_prefix(raw)
            if is_empty_text(body):
                results[idx] = lid_probe.empty_result(en_threshold=en_threshold)
            else:
                active_indices.append(idx)

        if active_indices:
            with self._lock:
                self.ensure_mode("text_probe_only")
                tok_lens = {
                    idx: len(self._tokenizer.encode(norm_texts[idx], truncation=True, max_length=max_length))
                    for idx in active_indices
                }
                order = sorted(active_indices, key=lambda idx: tok_lens[idx])
                batches: list[list[int]] = []
                cur_batch: list[int] = []
                cur_max_len = 0
                for idx in order:
                    tlen = tok_lens[idx]
                    next_max = max(cur_max_len, tlen)
                    if cur_batch and (
                        len(cur_batch) >= batch_size
                        or (len(cur_batch) + 1) * next_max > max_batch_tokens
                    ):
                        batches.append(cur_batch)
                        cur_batch = [idx]
                        cur_max_len = tlen
                    else:
                        cur_batch.append(idx)
                        cur_max_len = next_max
                if cur_batch:
                    batches.append(cur_batch)

                use_social_mask = (
                    self.mask_social_wrappers
                    if mask_social_wrappers is None
                    else bool(mask_social_wrappers)
                )
                for batch_idxs in batches:
                    batch_texts = [norm_texts[i] for i in batch_idxs]
                    batch_out = self._text_probe_batch_posteriors(
                        lid_probe,
                        role_probe,
                        batch_texts,
                        max_length=max_length,
                        mask_social_wrappers=use_social_mask,
                    )
                    for idx, (lp_np, rp_np, tok_cnt) in zip(batch_idxs, batch_out, strict=True):
                        if lp_np is None or tok_cnt == 0:
                            results[idx] = lid_probe.empty_result(en_threshold=en_threshold)
                        else:
                            results[idx] = lid_probe.aggregate_windows(
                                lp_np,
                                en_threshold=en_threshold,
                                token_count=tok_cnt,
                                role_probabilities=rp_np,
                                role_probe=role_probe,
                            )
                self._last_used_at = time.monotonic()

        final_results = [
            r if r is not None else lid_probe.empty_result(en_threshold=en_threshold)
            for r in results
        ]
        self._last_text_probes = final_results
        return final_results

    def embed_videos(
        self,
        videos: Sequence[Union[str, Path, bytes]],
        *,
        texts: Optional[Sequence[Optional[str]]] = None,
        task: Optional[str] = None,
        fps: int = 1,
        max_frames: int = 32,
        max_soft_tokens: Optional[int] = None,
        add_timestamps: bool = False,
        with_audio: bool = False,
        dim: Optional[int] = None,
    ) -> np.ndarray:
        items = [
            MultimodalItem(
                text=texts[i] if texts is not None else None,
                videos=[v],
                task=task,
                with_video_audio=with_audio,
            )
            for i, v in enumerate(videos)
        ]
        return self.embed_items(
            items,
            dim=dim,
            max_soft_tokens=max_soft_tokens,
            fps=fps,
            max_frames=max_frames,
            add_timestamps=add_timestamps,
        )

    def embed_file(
        self,
        path: Union[str, Path],
        *,
        task: Optional[str] = None,
        dim: Optional[int] = None,
        max_soft_tokens: Optional[int] = None,
        fps: int = 1,
        max_frames: int = 32,
        with_audio: bool = False,
        max_text_chars: int = 24000,
    ) -> tuple[np.ndarray, str, str]:
        """Embed a local file by auto-detected modality; returns (embedding, modality, preview)."""
        p = Path(path).expanduser().resolve()
        modality = classify_file(p)
        if modality is None:
            raise ValueError(f"Unsupported file extension for {p.name}")

        if modality in ("text", "code"):
            raw_text = read_text_file(p)
            content = raw_text[:max_text_chars]
            preview = " ".join(content[:220].split())
            vec = self.embed_texts(
                [content],
                task=task or "Document",
                titles=[p.name],
                dim=dim,
            )[0]
            return vec, modality, preview

        if modality == "image":
            vec = self.embed_images([p], max_soft_tokens=max_soft_tokens, dim=dim)[0]
            with Image.open(p) as im:
                preview = f"{im.width}x{im.height} {im.format or p.suffix.lstrip('.').upper()}"
            return vec, modality, preview

        if modality == "audio":
            vec = self.embed_audio([p], dim=dim)[0]
            probe_tag = ""
            if self._last_audio_probes:
                pr = self._last_audio_probes[0]
                probe_tag = (
                    ", silence"
                    if pr.is_silence
                    else f", {pr.label} p_en={pr.p_en_speech:.3f}"
                )
            preview = f"audio ({p.suffix.lstrip('.').lower()}, {p.stat().st_size // 1024} KB{probe_tag})"
            return vec, modality, preview

        if modality == "video":
            vec = self.embed_videos(
                [p],
                fps=fps,
                max_frames=max_frames,
                max_soft_tokens=max_soft_tokens,
                with_audio=with_audio,
                dim=dim,
            )[0]
            preview = f"video ({p.suffix.lstrip('.').lower()}, {p.stat().st_size // 1024} KB)"
            return vec, modality, preview

        raise ValueError(f"Unhandled modality {modality!r}")
