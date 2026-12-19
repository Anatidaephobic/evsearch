"""Language, content-role, and extensible tag probes on EmbeddingGemma 2's frozen text tower."""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from functools import cached_property, lru_cache
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

try:  # MLX on Apple Silicon; NumPy arrays (from the PyTorch backend) work everywhere.
    import mlx.core as mx
except ImportError:  # pragma: no cover - depends on platform
    mx = None  # type: ignore[assignment]

TextLabel = str
TEXT_LID_CLASSES = (
    "en", "pt", "es", "fr", "de", "it", "nl", "pl", "ru", "uk", "tr", "ar",
    "hi", "zh", "ja", "ko", "vi", "other_lang", "code", "noise",
)
TEXT_ROLE_CLASSES = (
    "prose", "source_code", "config", "markup", "logs", "tabular", "noise",
)

_ASSETS = Path(__file__).resolve().parent / "assets"
DEFAULT_TEXT_LID_PROBE_PATH = _ASSETS / "text_lid_probe_v1.npz"
DEFAULT_TEXT_ROLE_PROBE_PATH = _ASSETS / "text_role_probe_v1.npz"

TEXT_TAP_LAYER = 2
TEXT_HIDDEN_DIM = 512
TEXT_WINDOW_TOKENS = 64
TEXT_HOP_TOKENS = 32
TEXT_SINGLE_WINDOW_MAX = 80
MIN_PROSE_TOKENS = 5
BAYESIAN_PRIOR_TOKENS = 6.0

_PREFIX_RE = re.compile(
    r"^\s*(?:task: [^\n|]{1,64} \| query: |title: [^\n|]{0,256} \| text: )"
)
_SOCIAL_RT_RE = re.compile(r"(?:^|\s)RT\s+@[A-Za-z0-9_.-]+:?")
_SOCIAL_URL_RE = re.compile(r"https?://\S+|www\.\S+|\bhttp/URL\b")
_SOCIAL_AT_RE = re.compile(r"(?<!\w)@[A-Za-z0-9_]{1,32}:?(?=\s|$|[.,!?;)\]])")
_SOCIAL_HASH_RE = re.compile(r"(?<!\w)#[A-Za-z0-9_]{2,64}(?=\s|$|[.,!?;)\]])")
_C_PREPROC_TAGS = frozenset({
    "#include", "#define", "#ifdef", "#ifndef", "#endif", "#pragma", "#else", "#elif", "#undef",
})


def normalize_text_nfc(text: str) -> str:
    """Return canonical NFC Unicode form (safe for code and prose; fixes NFD diacritics)."""
    return unicodedata.normalize("NFC", text)


def is_empty_text(text: Optional[str]) -> bool:
    """Return True if text has no non-whitespace characters (pure-CPU short-circuit)."""
    return not text or not text.strip()


def split_task_prefix(text: str) -> tuple[str, str]:
    """Split a leading EmbeddingGemma 2 task/title prefix from body text."""
    m = _PREFIX_RE.match(text)
    if not m:
        return "", text
    end = m.end()
    return text[:end], text[end:]


def prefix_token_count(tokenizer: Any, prefix: str) -> int:
    """Count leading tokens (including BOS) occupied by an EmbeddingGemma 2 prefix.

    Tokenizes `prefix.rstrip()` so the trailing space does not split into an extra
    SentencePiece whitespace token that shifts the body boundary by one.
    """
    if not prefix:
        return 0
    ids = tokenizer(prefix.rstrip(), add_special_tokens=True)["input_ids"]
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is not None and ids and ids[-1] == eos_id:
        return max(0, len(ids) - 1)
    return len(ids)


def build_body_token_mask(
    input_ids: np.ndarray,
    attention_mask: np.ndarray,
    *,
    bos_id: Optional[int] = None,
    eos_id: Optional[int] = None,
    pad_id: Optional[int] = None,
    media_token_ids: Sequence[int] = (),
    prefix_lens: Optional[Sequence[int]] = None,
    whitespace_token_ids: Sequence[int] = (),
) -> np.ndarray:
    """Return boolean (B, L) mask selecting non-prefix, non-special body tokens."""
    ids = np.asarray(input_ids)
    attn = np.asarray(attention_mask)
    mask = attn.astype(bool, copy=True)

    if pad_id is not None:
        mask &= ids != pad_id
    if bos_id is not None:
        mask &= ids != bos_id
    if eos_id is not None:
        mask &= ids != eos_id

    is_media = np.zeros_like(mask, dtype=bool)
    for mid in media_token_ids:
        if mid is not None:
            m = ids == int(mid)
            is_media |= m
            mask &= ~m

    if whitespace_token_ids and is_media.any():
        is_ws = np.zeros_like(mask, dtype=bool)
        for wid in whitespace_token_ids:
            if wid is not None:
                is_ws |= ids == int(wid)
        seq_len = ids.shape[1]
        for i in range(ids.shape[0]):
            if not (is_media[i].any() and is_ws[i].any()):
                continue
            ws_pos = np.flatnonzero(is_ws[i])
            breaks = np.flatnonzero(np.diff(ws_pos) > 1) + 1
            for run in np.split(ws_pos, breaks):
                start = int(run[0])
                end = int(run[-1])
                if (start > 0 and is_media[i, start - 1]) or (
                    end + 1 < seq_len and is_media[i, end + 1]
                ):
                    mask[i, run] = False

    if prefix_lens is not None:
        seq_len = ids.shape[1]
        for i, plen in enumerate(prefix_lens):
            if plen > 0:
                mask[i, : min(int(plen), seq_len)] = False

    return mask


def find_social_wrapper_spans(text: str, *, body_start: int = 0) -> list[tuple[int, int]]:
    """Return character spans of RT/@mention/URL/#hashtag tokens when >=6 letters remain."""
    spans: list[tuple[int, int]] = []
    for rx in (_SOCIAL_RT_RE, _SOCIAL_URL_RE, _SOCIAL_AT_RE):
        for m in rx.finditer(text, body_start):
            spans.append((m.start(), m.end()))
    if not spans:
        return []
    for m in _SOCIAL_HASH_RE.finditer(text, body_start):
        if m.group(0).lower() not in _C_PREPROC_TAGS:
            spans.append((m.start(), m.end()))
    rem_alpha = sum(
        1
        for idx_c in range(body_start, len(text))
        if text[idx_c].isalpha() and not any(sa <= idx_c < sb for sa, sb in spans)
    )
    if rem_alpha < 6:
        return []
    return spans


def apply_social_wrapper_mask(
    body_masks: np.ndarray,
    texts: Sequence[str],
    offset_mappings: Sequence[Sequence[Sequence[int]]],
) -> np.ndarray:
    """Exclude RT/@mention/URL/#hashtag tokens from L02 pooling when >=3 body tokens remain."""
    masked = np.asarray(body_masks, dtype=bool).copy()
    seq_len = masked.shape[1]
    for i, txt in enumerate(texts):
        if i >= len(masked) or i >= len(offset_mappings):
            break
        pref, _ = split_task_prefix(txt)
        spans = find_social_wrapper_spans(txt, body_start=len(pref))
        if not spans:
            continue
        cand = masked[i].copy()
        for ti, span in enumerate(offset_mappings[i]):
            if ti >= seq_len:
                break
            a, b = int(span[0]), int(span[1])
            if a < b and any(max(a, sa) < min(b, sb) for sa, sb in spans):
                cand[ti] = False
        if int(cand.sum()) >= 3:
            masked[i] = cand
    return masked


def bayesian_shrink_probabilities(
    probs: np.ndarray,
    prose_tokens: Optional[float],
    *,
    prior_tokens: float = BAYESIAN_PRIOR_TOKENS,
) -> np.ndarray:
    """Shrink normalized-feature posteriors toward uniform prior as body token count shrinks."""
    p = np.asarray(probs, dtype=np.float32)
    if prose_tokens is None or prior_tokens <= 0.0:
        return p
    inv_temp = 1.0 / float(np.sqrt(1.0 + float(prior_tokens) / max(float(prose_tokens), 1.0)))
    q = np.power(np.clip(p, 1e-12, 1.0), inv_temp)
    return (q / q.sum()).astype(np.float32)


def pool_text_windows(
    body_hidden: mx.array,
    *,
    window_tokens: int = TEXT_WINDOW_TOKENS,
    hop_tokens: int = TEXT_HOP_TOKENS,
    single_window_max: int = TEXT_SINGLE_WINDOW_MAX,
) -> mx.array:
    """Pool (T_body, D) unpadded body hidden states into (K, D) L2-normalized windows."""
    n = int(body_hidden.shape[0])
    if n == 0:
        raise ValueError("Cannot pool a text with no valid body tokens")
    if isinstance(body_hidden, np.ndarray):
        x = body_hidden.astype(np.float32)
        if n <= single_window_max or n <= window_tokens:
            pooled = x.mean(axis=0)[None, :]
        else:
            tail = n - window_tokens
            starts = list(range(0, tail + 1, hop_tokens))
            if starts[-1] != tail:
                starts.append(tail)
            pooled = np.stack([x[s : s + window_tokens].mean(axis=0) for s in starts])
        return pooled / np.maximum(np.linalg.norm(pooled, axis=-1, keepdims=True), 1e-12)
    x = body_hidden.astype(mx.float32)
    if n <= single_window_max or n <= window_tokens:
        pooled = x.mean(axis=0)[None, :]
    else:
        tail = n - window_tokens
        starts = list(range(0, tail + 1, hop_tokens))
        if starts[-1] != tail:
            starts.append(tail)
        pooled = mx.stack([x[s : s + window_tokens].mean(axis=0) for s in starts])
    norms = mx.maximum(mx.linalg.norm(pooled, axis=-1, keepdims=True), 1e-12)
    return pooled / norms


@dataclass(frozen=True)
class TextProbeResult:
    """Document/text classification result mirroring `AudioProbeResult`."""

    label: TextLabel
    p_en: float
    p_other_lang: float
    p_code: float
    p_noise: float
    en_threshold: float
    is_english_prose: bool
    is_empty: bool = False
    format_version: str = "1"
    has_prose: bool = False
    primary_language: Optional[str] = None
    detected_languages: list[str] = field(default_factory=list)
    has_english_prose: bool = False
    is_bilingual: bool = False
    prose_ratio: float = 0.0
    code_ratio: float = 0.0
    noise_ratio: float = 0.0
    has_code: bool = False
    token_count: Optional[int] = None
    language_confident: bool = False
    content_role: Optional[str] = None
    role_confidence: Optional[float] = None
    role_scores: Optional[dict[str, float]] = None

    @property
    def is_pure_english_prose(self) -> bool:
        return self.is_english_prose

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "format_version": self.format_version,
            "label": self.label,
            "is_english_prose": self.is_english_prose,
            "is_empty": self.is_empty,
            "has_prose": self.has_prose,
            "primary_language": self.primary_language,
            "language_confident": self.language_confident,
            "detected_languages": list(self.detected_languages),
            "is_bilingual": self.is_bilingual,
            "has_english_prose": self.has_english_prose,
            "is_pure_english_prose": self.is_pure_english_prose,
            "prose_ratio": round(self.prose_ratio, 4),
            "code_ratio": round(self.code_ratio, 4),
            "noise_ratio": round(self.noise_ratio, 4),
            "has_code": self.has_code,
            "token_count": self.token_count,
            "p_en": round(self.p_en, 4),
            "p_other_lang": round(self.p_other_lang, 4),
            "p_code": round(self.p_code, 4),
            "p_noise": round(self.p_noise, 4),
            "en_threshold": round(self.en_threshold, 4),
        }
        if self.content_role is not None:
            out["content_role"] = self.content_role
            out["role_confidence"] = (
                None if self.role_confidence is None else round(self.role_confidence, 4)
            )
            if self.role_scores is not None:
                out["role_scores"] = {k: round(float(v), 4) for k, v in self.role_scores.items()}
        return out


class TextLinearProbe:
    """Folded linear probe head on EmbeddingGemma 2's text tower (L02 or text_embeds)."""

    def __init__(
        self,
        w_eff: np.ndarray,
        b_eff: np.ndarray,
        classes: Sequence[str],
        *,
        probe_kind: str = "lid",
        tap_point: str = "layer_02",
        tap_layer: int = TEXT_TAP_LAYER,
        pooling: str = "body_mean_l2",
        en_threshold: Optional[float] = None,
        class_thresholds: Optional[Sequence[float] | np.ndarray] = None,
        window_tokens: int = TEXT_WINDOW_TOKENS,
        hop_tokens: int = TEXT_HOP_TOKENS,
        single_window_max: int = TEXT_SINGLE_WINDOW_MAX,
        metadata: Optional[dict[str, Any]] = None,
        format_version: str = "1",
    ) -> None:
        self.format_version = str(format_version)
        self.probe_kind = str(probe_kind)
        self.tap_point = str(tap_point)
        self.tap_layer = int(tap_layer)
        self.pooling = str(pooling)
        self.classes = tuple(str(c) for c in classes)
        if not self.classes:
            raise ValueError("Probe must define at least one class")
        if self.probe_kind == "lid" and self.classes != TEXT_LID_CLASSES:
            raise ValueError(f"Unsupported text LID class order: {self.classes!r}")
        if self.probe_kind == "role" and self.classes != TEXT_ROLE_CLASSES:
            raise ValueError(f"Unsupported text role class order: {self.classes!r}")

        self.window_tokens = int(window_tokens)
        self.hop_tokens = int(hop_tokens)
        self.single_window_max = int(single_window_max)
        if self.window_tokens < 1 or self.hop_tokens < 1 or self.single_window_max < self.window_tokens:
            raise ValueError("Invalid text probe window configuration")

        n = len(self.classes)
        self.w_eff = np.asarray(w_eff, dtype=np.float32)
        self.b_eff = np.asarray(b_eff, dtype=np.float32)
        if self.w_eff.ndim != 2 or self.w_eff.shape[0] != n or self.b_eff.shape != (n,):
            raise ValueError(f"Invalid linear head shapes: W={self.w_eff.shape}, b={self.b_eff.shape}")
        if not np.isfinite(self.w_eff).all() or not np.isfinite(self.b_eff).all():
            raise ValueError("Nonfinite probe weights")
        self.input_dim = int(self.w_eff.shape[1])

        if class_thresholds is not None:
            t = np.asarray(class_thresholds, dtype=np.float32)
            if t.shape != (n,) or not ((t >= 0.0) & (t <= 1.0)).all():
                raise ValueError("class_thresholds must have one [0, 1] threshold per class")
            self.class_thresholds: np.ndarray = t
        else:
            self.class_thresholds = np.full(n, 0.65, dtype=np.float32)

        if en_threshold is None:
            en_idx = self.classes.index("en") if "en" in self.classes else 0
            en_threshold = float(self.class_thresholds[en_idx])
        self.en_threshold = self._threshold(en_threshold)
        self.metadata = metadata or {}

    @classmethod
    def from_npz(cls, path: Optional[Path | str] = None) -> TextLinearProbe:
        target = Path(path).expanduser().resolve() if path is not None else DEFAULT_TEXT_LID_PROBE_PATH
        with np.load(target, allow_pickle=False) as data:
            version = str(data["format_version"].item()) if "format_version" in data else "1"
            probe_kind = str(data["probe_kind"].item()) if "probe_kind" in data else "lid"
            tap_point = str(data["tap_point"].item()) if "tap_point" in data else "layer_02"
            tap_layer = int(data["tap_layer"].item()) if "tap_layer" in data else TEXT_TAP_LAYER
            pooling = str(data["pooling"].item()) if "pooling" in data else "body_mean_l2"
            classes = tuple(str(c) for c in data["classes"].tolist())
            thresholds = data["class_thresholds"] if "class_thresholds" in data else None
            en_threshold = float(data["en_threshold"].item()) if "en_threshold" in data else None
            win = int(data["window_tokens"].item()) if "window_tokens" in data else TEXT_WINDOW_TOKENS
            hop = int(data["hop_tokens"].item()) if "hop_tokens" in data else TEXT_HOP_TOKENS
            single_max = (
                int(data["single_window_max"].item()) if "single_window_max" in data else TEXT_SINGLE_WINDOW_MAX
            )
            meta = json.loads(str(data["metadata_json"])) if "metadata_json" in data else {}
            return cls(
                data["W_eff"],
                data["b_eff"],
                classes,
                probe_kind=probe_kind,
                tap_point=tap_point,
                tap_layer=tap_layer,
                pooling=pooling,
                en_threshold=en_threshold,
                class_thresholds=thresholds,
                window_tokens=win,
                hop_tokens=hop,
                single_window_max=single_max,
                metadata=meta,
                format_version=version,
            )

    @cached_property
    def _device_head(self) -> tuple[mx.array, mx.array]:
        # Do not allocate MLX buffers on the pure-CPU empty-text short-circuit path.
        return mx.array(self.w_eff.T.copy()), mx.array(self.b_eff)

    def window_probabilities_from_features(self, window_features: mx.array) -> mx.array:
        """Evaluate (K, D) pooled window features into (K, C) softmax probabilities."""
        if isinstance(window_features, np.ndarray):
            logits = window_features.astype(np.float32) @ self.w_eff.T + self.b_eff
            shifted = logits - logits.max(axis=-1, keepdims=True)
            exp = np.exp(shifted)
            return (exp / exp.sum(axis=-1, keepdims=True)).astype(np.float32)
        w_t, b = self._device_head
        return mx.softmax(window_features.astype(mx.float32) @ w_t + b, axis=-1)

    def window_probabilities(self, body_hidden: mx.array) -> mx.array:
        """Pool unpadded (T_body, D) hidden states into windows and compute (K, C) probs."""
        feats = pool_text_windows(
            body_hidden,
            window_tokens=self.window_tokens,
            hop_tokens=self.hop_tokens,
            single_window_max=self.single_window_max,
        )
        return self.window_probabilities_from_features(feats)

    @staticmethod
    def _threshold(value: float) -> float:
        if not 0.0 <= value <= 1.0:
            raise ValueError("English threshold must be in [0, 1]")
        return float(value)

    def empty_result(self, *, en_threshold: Optional[float] = None) -> TextProbeResult:
        tau = self.en_threshold if en_threshold is None else self._threshold(en_threshold)
        return TextProbeResult(
            label="noise",
            p_en=0.0,
            p_other_lang=0.0,
            p_code=0.0,
            p_noise=1.0,
            en_threshold=tau,
            is_english_prose=False,
            is_empty=True,
            format_version=self.format_version,
            token_count=0,
            content_role="noise",
            role_confidence=1.0,
        )

    def aggregate_windows(
        self,
        probabilities: np.ndarray,
        *,
        en_threshold: Optional[float] = None,
        token_count: Optional[int] = None,
        role_probabilities: Optional[np.ndarray] = None,
        role_probe: Optional[TextLinearProbe] = None,
    ) -> TextProbeResult:
        """Aggregate one text's window posteriors into a document-level `TextProbeResult`."""
        p = np.asarray(probabilities, dtype=np.float32)
        if p.ndim != 2 or not len(p) or p.shape[1] != len(self.classes):
            raise ValueError(f"Unexpected window probabilities shape: {p.shape}")
        if self.probe_kind != "lid":
            raise ValueError("aggregate_windows expects a LID probe head")

        tau = self.en_threshold if en_threshold is None else self._threshold(en_threshold)

        # Last two classes in TEXT_LID_CLASSES are `code` (-2) and `noise` (-1).
        mass = p[:, :-2].sum(axis=1)
        active = mass >= 0.50
        has_prose = bool(active.any())
        prose_ratio = float(active.mean())
        code_ratio = float((p[:, -2] >= 0.50).mean())
        noise_ratio = float((p[:, -1] >= 0.50).mean())
        has_code = bool(code_ratio > 0.0 or float(p[:, -2].mean()) >= 0.35)
        prose_tokens = None if token_count is None else prose_ratio * float(token_count)

        primary: Optional[str] = None
        detected: list[str] = []
        confident = False
        if has_prose:
            prose_w = p[active, :-2]
            weights = mass[active] * prose_w.max(axis=1) ** 2
            scores = np.average(p[active], axis=0, weights=weights)
            lang = scores[:-2]
            top = int(lang.argmax())
            primary = self.classes[top]
            peaks = (
                (prose_w >= self.class_thresholds[:-2]) & (mass[active, None] >= 0.70)
            ).any(axis=0)
            detected = [
                self.classes[i]
                for i in np.argsort(-lang, kind="stable")
                if lang[i] >= 0.20 or peaks[i]
            ]
            overall_mean = p.mean(axis=0)
            if prose_ratio >= max(code_ratio, noise_ratio) and (
                prose_ratio > max(code_ratio, noise_ratio)
                or float(overall_mean[:-2].sum()) >= float(max(overall_mean[-2], overall_mean[-1]))
            ):
                label = primary
            elif float(overall_mean[-2]) >= float(overall_mean[-1]):
                label = "code"
            else:
                label = "noise"

            bayes_scores = bayesian_shrink_probabilities(scores, prose_tokens)
            confident = bool(
                label == primary
                and primary != "other_lang"
                and float(bayes_scores[top]) >= float(self.class_thresholds[top])
                and code_ratio <= prose_ratio
                and noise_ratio <= prose_ratio
                and (prose_tokens is None or prose_tokens >= MIN_PROSE_TOKENS)
            )
        else:
            scores = p.mean(axis=0)
            label = "code" if float(scores[-2]) >= float(scores[-1]) else "noise"

        display_scores = (
            overall_mean
            if has_prose and label in ("code", "noise")
            else scores
        )
        bilingual = len(detected) >= 2
        content_role: Optional[str] = None
        role_confidence: Optional[float] = None
        role_scores: Optional[dict[str, float]] = None
        if role_probabilities is not None and role_probe is not None:
            rp = np.asarray(role_probabilities, dtype=np.float32)
            if rp.ndim == 2 and len(rp) and rp.shape[1] == len(role_probe.classes):
                r_mean = rp.mean(axis=0)
                r_top = int(r_mean.argmax())
                content_role = role_probe.classes[r_top]
                role_confidence = float(r_mean[r_top])
                role_scores = {c: round(float(r_mean[i]), 4) for i, c in enumerate(role_probe.classes)}

        return TextProbeResult(
            format_version=self.format_version,
            label=label,
            has_prose=has_prose,
            primary_language=primary,
            language_confident=confident,
            detected_languages=detected,
            is_bilingual=bilingual,
            has_english_prose="en" in detected,
            is_english_prose=bool(label == "en" and not bilingual and display_scores[0] >= tau),
            en_threshold=tau,
            prose_ratio=prose_ratio,
            code_ratio=code_ratio,
            noise_ratio=noise_ratio,
            has_code=has_code,
            token_count=token_count,
            p_en=float(display_scores[0]),
            p_other_lang=float(display_scores[1:-2].sum()),
            p_code=float(display_scores[-2]),
            p_noise=float(display_scores[-1]),
            content_role=content_role,
            role_confidence=role_confidence,
            role_scores=role_scores,
        )

    def predict_from_features(
        self,
        features: np.ndarray,
        *,
        en_threshold: Optional[float] = None,
    ) -> list[TextProbeResult]:
        """Compatibility NumPy API: each row is one independent, pre-pooled vector."""
        arr = np.atleast_2d(np.asarray(features, dtype=np.float32))
        if arr.ndim != 2 or arr.shape[1] != self.input_dim:
            raise ValueError(f"Invalid pooled features shape: {arr.shape}")
        logits = arr @ self.w_eff.T + self.b_eff
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        return [self.aggregate_windows(row[None], en_threshold=en_threshold) for row in probs]


@lru_cache(maxsize=4)
def get_text_lid_probe(path: Optional[str] = None) -> TextLinearProbe:
    return TextLinearProbe.from_npz(path)


@lru_cache(maxsize=4)
def get_text_role_probe(path: Optional[str] = None) -> TextLinearProbe:
    target = Path(path).expanduser().resolve() if path is not None else DEFAULT_TEXT_ROLE_PROBE_PATH
    return TextLinearProbe.from_npz(target)
