"""Language and speech probes on EmbeddingGemma 2's frozen audio tower."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import cached_property, lru_cache
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

try:  # MLX on Apple Silicon; NumPy arrays (from the PyTorch backend) work everywhere.
    import mlx.core as mx
except ImportError:  # pragma: no cover - depends on platform
    mx = None  # type: ignore[assignment]

AudioLabel = str  # v2 uses language codes for spoken labels
V1_CLASSES = ("en_speech", "other_speech", "non_speech")
V2_CLASSES = (
    "en", "pt", "es", "fr", "de", "it", "nl", "pl", "ru", "uk", "tr", "ar",
    "hi", "zh", "ja", "ko", "vi", "other_speech", "music_vocals", "non_speech",
)
V3_CLASSES = V2_CLASSES[:-2] + ("music", "non_speech")
_ASSETS = Path(__file__).resolve().parent / "assets"
V1_PROBE_PATH = _ASSETS / "audio_lid_probe.npz"
V2_PROBE_PATH = _ASSETS / "audio_lid_probe_v2.npz"
V3_PROBE_PATH = _ASSETS / "audio_lid_probe_v3.npz"
DEFAULT_PROBE_PATH = (
    V3_PROBE_PATH
    if V3_PROBE_PATH.is_file()
    else (V2_PROBE_PATH if V2_PROBE_PATH.is_file() else V1_PROBE_PATH)
)
SILENCE_RMS_THRESHOLD = 0.003
AUDIO_TOWER_STATS_DIM = 3072
FRAME_RATE_HZ = 25.0  # audio_tower output frames per second
WINDOW_FRAMES = 125  # 5 s at 25 Hz; 2.5 s hop rounded to 62 frames
HOP_FRAMES = 62
SINGLE_WINDOW_MAX = 150
# Below this much active speech the language tag is a guess: on ASCEND (conversational
# English/Mandarin) accuracy fell from ~98% for turns of 3 s or more to 30-60% under 1.5 s.
MIN_SPEECH_SECONDS = 2.0
# Music: the stored class is still named "music_vocals" (the .npz taxonomy is frozen) because
# its training music came from genre labels. On MUSDB18 it fired for vocal mixes *and*
# accompaniment alone, so the API exposes it as generic "music" (`label`, `has_music`,
# `music_ratio`, `p_music`), never as evidence that someone is singing.


@dataclass(frozen=True)
class AudioProbeResult:
    """Clip decision. In v2 the legacy English gate is the strict, reranker-safe gate.

    `primary_language` is the dominant spoken language: a few borrowed words in another
    language do not change it. `language_confident` says whether to rely on it: True only
    when a named language wins, its score clears that language's calibrated threshold,
    music does not outweigh speech, and (when the duration is known) at least
    `MIN_SPEECH_SECONDS` of speech were heard. It is v2-only and never changes the label.
    """

    label: AudioLabel
    p_en_speech: float
    p_other_speech: float
    p_non_speech: float
    en_threshold: float
    is_english_speech: bool
    is_silence: bool = False
    format_version: str = "1"
    has_speech: bool = False
    primary_language: Optional[str] = None
    detected_languages: list[str] = field(default_factory=list)
    has_english_speech: bool = False
    is_bilingual: bool = False
    speech_ratio: float = 0.0
    speech_seconds: Optional[float] = None
    language_confident: bool = False
    has_music: bool = False
    music_ratio: float = 0.0
    p_music: float = 0.0

    @property
    def is_pure_english_speech(self) -> bool:
        return self.is_english_speech

    def to_dict(self) -> dict[str, Any]:
        return {
            "format_version": self.format_version,
            "label": self.label,
            "is_english_speech": self.is_english_speech,
            "is_silence": self.is_silence,
            "has_speech": self.has_speech,
            "primary_language": self.primary_language,
            "language_confident": self.language_confident,
            "detected_languages": list(self.detected_languages),
            "is_bilingual": self.is_bilingual,
            "has_english_speech": self.has_english_speech,
            "is_pure_english_speech": self.is_pure_english_speech,
            "speech_ratio": round(self.speech_ratio, 4),
            "speech_seconds": None if self.speech_seconds is None else round(self.speech_seconds, 2),
            "has_music": self.has_music,
            "music_ratio": round(self.music_ratio, 4),
            "p_en_speech": round(self.p_en_speech, 4),
            "p_other_speech": round(self.p_other_speech, 4),
            "p_non_speech": round(self.p_non_speech, 4),
            "p_music": round(self.p_music, 4),
            "en_threshold": round(self.en_threshold, 4),
        }


def waveform_rms(waveform: np.ndarray) -> float:
    """Compute root-mean-square amplitude of a float32 mono waveform."""
    if waveform.size == 0:
        return 0.0
    arr = np.asarray(waveform, dtype=np.float32)
    return float(np.sqrt(np.mean(arr * arr)))


def trim_silence_and_chunk(
    waveform: np.ndarray,
    *,
    sr: int = 16000,
    max_chunk_seconds: float = 30.0,
    frame_seconds: float = 0.5,
    rms_threshold: float = SILENCE_RMS_THRESHOLD,
    max_internal_pause_seconds: float = 1.0,
) -> tuple[list[np.ndarray], float]:
    """Trim leading/trailing silence and >1 s pauses, then split into <=30 s chunks."""
    arr = np.asarray(waveform, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=-1)
    if arr.size == 0:
        return [], 0.0

    frame_samples = max(1, int(round(frame_seconds * sr)))
    chunk_samples = max(1, int(round(max_chunk_seconds * sr)))
    max_pause_frames = max(0, int(round(max_internal_pause_seconds / frame_seconds)))

    frames = [arr[s : s + frame_samples] for s in range(0, len(arr), frame_samples)]
    active = [waveform_rms(fr) > rms_threshold for fr in frames]
    if not any(active):
        return [], 0.0

    first_active = active.index(True)
    last_active = len(active) - 1 - active[::-1].index(True)

    kept_frames: list[np.ndarray] = []
    idx = first_active
    while idx <= last_active:
        if active[idx]:
            kept_frames.append(frames[idx])
            idx += 1
            continue
        end = idx
        while end <= last_active and not active[end]:
            end += 1
        if end - idx <= max_pause_frames:
            kept_frames.extend(frames[idx:end])
        idx = end

    trimmed = np.concatenate(kept_frames).astype(np.float32, copy=False)
    chunks = [trimmed[s : s + chunk_samples] for s in range(0, len(trimmed), chunk_samples)]
    if len(chunks) > 1 and len(chunks[-1]) < int(0.5 * sr):
        chunks.pop()
    active_seconds = float(sum(len(c) for c in chunks) / sr)
    return chunks, active_seconds


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return (exp / exp.sum(axis=-1, keepdims=True)).astype(np.float32)


def _stats(frames: mx.array) -> mx.array:
    if isinstance(frames, np.ndarray):
        frames = frames.astype(np.float32, copy=False)
        return np.concatenate([frames.mean(axis=0), np.sqrt(frames.var(axis=0) + 1e-6)])
    return mx.concatenate([frames.mean(axis=0), mx.sqrt(frames.var(axis=0) + 1e-6)])


def valid_frame_lengths(invalid_mask: mx.array) -> list[int]:
    """MLX marks trailing padding True (opposite the processor/PyTorch convention)."""
    if isinstance(invalid_mask, np.ndarray):
        return [int(n) for n in (~invalid_mask.astype(bool)).sum(axis=1)]
    return (~invalid_mask).sum(axis=1).tolist()


def pool_audio_tower_stats(
    audio_encodings: mx.array, invalid_mask: mx.array,
) -> tuple[list[Optional[np.ndarray]], list[int]]:
    """Original global pooling API, e.g. for training parity references."""
    lengths = valid_frame_lengths(invalid_mask)
    if isinstance(audio_encodings, np.ndarray):
        return [_stats(audio_encodings[i, :n]) if n else None for i, n in enumerate(lengths)], lengths
    pooled = [
        _stats(audio_encodings[i, :n].astype(mx.float32)) if n else None
        for i, n in enumerate(lengths)
    ]
    mx.eval([v for v in pooled if v is not None])
    return [np.asarray(v) if v is not None else None for v in pooled], lengths


class AudioLinearProbe:
    """Folded linear heads: v1 global three-way and v2 windowed 20-way."""

    def __init__(
        self,
        w_eff: np.ndarray,
        b_eff: np.ndarray,
        classes: Sequence[str],
        en_threshold: Optional[float] = None,
        metadata: Optional[dict[str, Any]] = None,
        *,
        class_thresholds: Optional[np.ndarray] = None,
    ) -> None:
        self.classes = tuple(str(c) for c in classes)
        if self.classes == V3_CLASSES:
            self.format_version = "3"
        elif self.classes == V2_CLASSES:
            self.format_version = "2"
        elif self.classes == V1_CLASSES:
            self.format_version = "1"
        else:
            raise ValueError(f"Unsupported probe class order: {self.classes!r}")
        n = len(self.classes)
        self.w_eff = np.asarray(w_eff, dtype=np.float32)
        self.b_eff = np.asarray(b_eff, dtype=np.float32)
        if self.w_eff.shape != (n, AUDIO_TOWER_STATS_DIM) or self.b_eff.shape != (n,):
            raise ValueError(f"Invalid linear head shapes: W={self.w_eff.shape}, b={self.b_eff.shape}")
        if not np.isfinite(self.w_eff).all() or not np.isfinite(self.b_eff).all():
            raise ValueError("Nonfinite probe weights")
        self.class_thresholds = (
            np.asarray(class_thresholds, dtype=np.float32) if class_thresholds is not None else None
        )
        if self.format_version in ("2", "3"):
            t = self.class_thresholds
            if t is None or t.shape != (n,) or not ((t >= 0) & (t <= 1)).all():
                raise ValueError(f"v{self.format_version} requires one probability threshold per class")
            en_threshold = float(t[0])
        if en_threshold is None:
            raise ValueError("Missing English threshold")
        self.en_threshold = self._threshold(en_threshold)
        self.metadata = metadata or {}

    @classmethod
    def from_npz(cls, path: Optional[Path | str] = None) -> AudioLinearProbe:
        target = Path(path).expanduser().resolve() if path is not None else DEFAULT_PROBE_PATH
        with np.load(target, allow_pickle=False) as data:
            version = str(data["format_version"].item()) if "format_version" in data else "1"
            classes = tuple(data["classes"].tolist())
            expected = {"1": V1_CLASSES, "2": V2_CLASSES, "3": V3_CLASSES}.get(version)
            if expected != classes:
                raise ValueError(f"Unsupported probe version/taxonomy in {target}")
            thresholds = None
            if version in ("2", "3"):
                if float(data["window_seconds"]) != 5.0 or float(data["hop_seconds"]) != 2.5:
                    raise ValueError(f"Unsupported v{version} window/hop duration")
                thresholds = data["class_thresholds"]
            return cls(
                data["W_eff"], data["b_eff"], classes,
                en_threshold=None if version in ("2", "3") else float(data["en_threshold"]),
                class_thresholds=thresholds,
                metadata=json.loads(str(data["metadata_json"])) if "metadata_json" in data else {},
            )

    @cached_property
    def _device_head(self) -> tuple[mx.array, mx.array]:
        # Do not allocate MLX buffers on the CPU-only silence path.
        return mx.array(self.w_eff.T.copy()), mx.array(self.b_eff)

    def window_probabilities(self, frames: mx.array) -> mx.array:
        """Lazy (K, C) probs from one valid (unpadded) clip, in one head matmul."""
        n = frames.shape[0]
        if n == 0:
            raise ValueError("Cannot pool a clip with no valid frames")
        numpy = isinstance(frames, np.ndarray)
        frames = frames.astype(np.float32) if numpy else frames.astype(mx.float32)
        stack = np.stack if numpy else mx.stack
        if self.format_version == "1" or n <= SINGLE_WINDOW_MAX:
            stats = _stats(frames)[None, :]
        else:
            tail = n - WINDOW_FRAMES
            starts = list(range(0, tail + 1, HOP_FRAMES))
            if starts[-1] != tail:
                starts.append(tail)
            stats = stack([_stats(frames[s:s + WINDOW_FRAMES]) for s in starts])
        if numpy:
            return _softmax_np(stats @ self.w_eff.T + self.b_eff)
        w_t, b = self._device_head
        return mx.softmax(stats @ w_t + b, axis=-1)

    @staticmethod
    def _threshold(value: float) -> float:
        if not 0 <= value <= 1:
            raise ValueError("English threshold must be in [0, 1]")
        return float(value)

    def silence_result(self, *, en_threshold: Optional[float] = None) -> AudioProbeResult:
        tau = self.en_threshold if en_threshold is None else self._threshold(en_threshold)
        return AudioProbeResult(
            label="non_speech", p_en_speech=0.0, p_other_speech=0.0, p_non_speech=1.0,
            en_threshold=tau, is_english_speech=False, is_silence=True, format_version=self.format_version,
        )

    def aggregate_windows(
        self,
        probabilities: np.ndarray,
        *,
        en_threshold: Optional[float] = None,
        duration_seconds: Optional[float] = None,
    ) -> AudioProbeResult:
        """Aggregate a single clip's window posteriors, never windows across clips.

        `duration_seconds` (valid tower frames / 25 Hz) enables the minimum-speech check in
        `language_confident`; when omitted that one check is skipped.
        """
        p = np.asarray(probabilities, dtype=np.float32)
        if p.ndim != 2 or not len(p) or p.shape[1] != len(self.classes):
            raise ValueError(f"Unexpected window probabilities shape: {p.shape}")
        tau = self.en_threshold if en_threshold is None else self._threshold(en_threshold)
        if self.format_version == "1":
            if len(p) != 1:
                raise ValueError("v1 uses a single global window")
            en, other, non = map(float, p[0])
            label = self.classes[int(p[0].argmax())]
            primary = {"en_speech": "en", "other_speech": "other_speech"}.get(label)
            return AudioProbeResult(
                label=label, p_en_speech=en, p_other_speech=other, p_non_speech=non,
                en_threshold=tau, is_english_speech=en >= tau, primary_language=primary,
                detected_languages=[primary] if primary else [], has_english_speech=primary == "en",
                has_speech=primary is not None, speech_ratio=float(primary is not None),
            )

        # Last two classes are the stored music class and non_speech; other_speech IS spoken.
        mass = p[:, :-2].sum(axis=1)
        active = mass >= 0.50
        has_speech = bool(active.any())
        speech_ratio = float(active.mean())
        music_ratio = float((p[:, -2] >= 0.50).mean())
        speech_seconds = None if duration_seconds is None else speech_ratio * duration_seconds
        primary = None
        detected: list[str] = []
        confident = False
        if has_speech:
            spoken = p[active, :-2]
            weights = mass[active] * spoken.max(axis=1) ** 2
            scores = np.average(p[active], axis=0, weights=weights)
            lang = scores[:-2]  # deliberately not renormalized by speech mass
            top = int(lang.argmax())
            primary = self.classes[top]
            # The caller's reranker override must not change language detection.
            peaks = ((spoken >= self.class_thresholds[:-2]) & (mass[active, None] >= 0.70)).any(axis=0)
            detected = [
                self.classes[i] for i in np.argsort(-lang, kind="stable")
                if lang[i] >= 0.20 or peaks[i]
            ]
            label = primary
            confident = bool(
                primary != "other_speech"  # there is no named language to rely on
                and lang[top] >= self.class_thresholds[top]
                and music_ratio <= speech_ratio  # music must not outweigh speech
                and (speech_seconds is None or speech_seconds >= MIN_SPEECH_SECONDS)
            )
        else:
            scores = p.mean(axis=0)
            label = "music" if p[:, -2].max() >= 0.50 else "non_speech"
        bilingual = len(detected) >= 2
        return AudioProbeResult(
            format_version=self.format_version, label=label, has_speech=has_speech, primary_language=primary,
            language_confident=confident, detected_languages=detected, is_bilingual=bilingual,
            has_english_speech="en" in detected,
            is_english_speech=bool(primary == "en" and not bilingual and scores[0] >= tau),
            en_threshold=tau, speech_ratio=speech_ratio, speech_seconds=speech_seconds,
            has_music=music_ratio > 0, music_ratio=music_ratio,
            p_en_speech=float(scores[0]), p_other_speech=float(scores[1:-2].sum()),
            p_non_speech=float(scores[-1]), p_music=float(scores[-2]),
        )

    def predict_from_stats(
        self, stats_3072: np.ndarray, *, en_threshold: Optional[float] = None,
    ) -> list[AudioProbeResult]:
        """Compatibility API: each row is one independent, pre-pooled clip."""
        arr = np.atleast_2d(np.asarray(stats_3072, dtype=np.float32))
        if arr.ndim != 2 or arr.shape[1] != AUDIO_TOWER_STATS_DIM:
            raise ValueError(f"Invalid pooled stats shape: {arr.shape}")
        logits = arr @ self.w_eff.T + self.b_eff
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs = exp / exp.sum(axis=1, keepdims=True)
        return [self.aggregate_windows(row[None], en_threshold=en_threshold) for row in probs]


@lru_cache(maxsize=4)
def get_audio_probe(path: Optional[str] = None) -> AudioLinearProbe:
    return AudioLinearProbe.from_npz(path)
