"""Hybrid per-bucket z-score calibration, FTS5 coverage fusion, and text gates."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Iterator, Optional, Sequence

import numpy as np

from .store import VectorStore
from .store_v2 import ONE_BIT_PREFILTER_CANDIDATES, VALID_CENTERING_BUCKETS, StoreV2, _key_batches

# §1.1 Calibration constants
MIN_BUCKET_SAMPLES = 20
SELF_MATCH_COSINE = 0.9995
MIN_GLOBAL_STD = 0.02

# §1.2 Hybrid fusion & gate constants
DEFAULT_Z_GATE = 2.0
DEFAULT_COV_GATE = 0.5
DIR_BOOST_WEIGHT = 0.35
DIR_BOOST_THRESHOLD = 1.0
DIR_BOOST_CAP = 0.75
COV_POWER = 1.5
WEAK_HIT_RATIO = 0.5
DEFAULT_MEANING_WEIGHT = 1.0
# Below this many indexed pieces, search ranks everything instead of applying the default
# semantic gate. Its z-scores compare a hit with the rest of the index, and with only a few
# hundred pieces they swing so much that the gate can hide the best match: in a fresh index,
# a note about a Lisbon trip didn't show for "weekend trip to portugal" while a photo did.
SMALL_INDEX_CHUNKS = 500
SCOPE_WORDS_WEIGHT: dict[str, float] = {
    "personal": 2.0,
    "code": 1.0,
}
LOOKUP_MEANING_WEIGHT = 0.5
LOOKUP_WORDS_MULTIPLIER = 2.0
KIND_HINT_BONUS = 1.0

KIND_HINT_MAP: dict[str, str] = {
    "screenshot": "screenshot",
    "screenshots": "screenshot",
    "video": "video",
    "videos": "video",
    "pdf": "pdf",
    "pdfs": "pdf",
    "photo": "image",
    "photos": "image",
    "audio": "audio",
}

STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "but", "by",
        "for", "from", "had", "has", "have", "he", "her", "hers", "him", "his", "how",
        "i", "if", "in", "into", "is", "it", "its",
        "me", "my", "no", "nor", "not",
        "of", "on", "or", "our", "ours", "out",
        "she", "so", "some", "such",
        "than", "that", "the", "their", "theirs", "them", "then", "there", "these", "they", "this", "those", "to", "too",
        "up", "us",
        "was", "we", "were", "what", "when", "where", "which", "who", "whom", "why", "will", "with", "would",
        "you", "your", "yours",
    }
)

_TOKEN_RE = re.compile(r"[^\W_]+(?:[-_.][^\W_]+)*", re.UNICODE)
_VALID_QUERY_MODES = frozenset({"text", "media_only", "multimodal"})


# ---------------------------------------------------------------------------
# §1.3 Prose & Numeric-Density Gates (Before Embedding)
# ---------------------------------------------------------------------------


def has_words(text: str) -> bool:
    """Return True if >= 20% of non-whitespace characters are Unicode letters (`letters * 4 >= others`)."""
    letters = 0
    others = 0
    for ch in text:
        if ch.isspace():
            continue
        if ch.isalpha():
            letters += 1
        else:
            others += 1
    return letters > 0 and (letters * 4 >= others)


def has_prose(text: str, *, min_words: int = 4) -> bool:
    """Return True if `text` passes `has_words` and has >= `min_words` whitespace-delimited words with letters."""
    if min_words < 1:
        raise ValueError("min_words must be >= 1.")
    if not has_words(text):
        return False
    letter_words = 0
    for token in text.split():
        if any(ch.isalpha() for ch in token):
            letter_words += 1
            if letter_words >= min_words:
                return True
    return False


def should_embed_text(text: str) -> bool:
    """Gate whether a text chunk should receive a dense vector (`True`) or stay FTS5-only (`False`)."""
    return has_prose(text)


# ---------------------------------------------------------------------------
# §1.1 Per-Bucket Z-Score Calibration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BucketCalibration:
    """Per-bucket mean shifts paired with one shared global standard deviation."""

    bucket_means: dict[str, float]
    global_mean: float
    centered_mean: float
    global_std: float
    bucket_counts: dict[str, int]
    total_scale_rows: int


def calibrate_bucket_stats(
    cosines: Sequence[float] | np.ndarray,
    buckets: Sequence[str],
    sets_scale: Sequence[bool | int],
    *,
    min_bucket_samples: int = MIN_BUCKET_SAMPLES,
    self_match_cosine: float = SELF_MATCH_COSINE,
    min_global_std: float = MIN_GLOBAL_STD,
    cold_bucket_offsets: Optional[dict[str, float]] = None,
) -> BucketCalibration:
    """Compute per-bucket means (`n_b >= 20`, excluding `c > 0.9995` and `sets_scale == 0`) + shared global std."""
    cos_arr = np.asarray(cosines, dtype=np.float64).reshape(-1)
    n = int(cos_arr.shape[0])
    if len(buckets) != n or len(sets_scale) != n:
        raise ValueError("cosines, buckets, and sets_scale must have identical length.")

    if n == 0:
        return BucketCalibration(
            bucket_means={},
            global_mean=0.0,
            centered_mean=0.0,
            global_std=float(min_global_std),
            bucket_counts={},
            total_scale_rows=0,
        )

    scale_flags = np.asarray(sets_scale, dtype=bool)
    finite_mask = np.isfinite(cos_arr)
    non_self_mask = cos_arr <= float(self_match_cosine)
    scale_mask = scale_flags & finite_mask & non_self_mask

    # Fallback if no non-self scale-setting rows exist (e.g., all rows marked backfill or tiny self-only index).
    if not np.any(scale_mask):
        fallback_mask = finite_mask & non_self_mask
        if not np.any(fallback_mask):
            return BucketCalibration(
                bucket_means={},
                global_mean=0.0,
                centered_mean=0.0,
                global_std=float(min_global_std),
                bucket_counts={},
                total_scale_rows=0,
            )
        scale_mask = fallback_mask

    scale_indices = np.flatnonzero(scale_mask)
    scale_cos = cos_arr[scale_indices]
    global_mean = float(np.mean(scale_cos))

    grouped: dict[str, list[float]] = defaultdict(list)
    for idx in scale_indices:
        grouped[buckets[int(idx)]].append(float(cos_arr[int(idx)]))

    bucket_counts = {bucket: len(vals) for bucket, vals in grouped.items()}
    bucket_means = {
        bucket: (float(np.mean(vals)) if len(vals) >= min_bucket_samples else global_mean)
        for bucket, vals in grouped.items()
    }
    if cold_bucket_offsets:
        # A media bucket too small to centre on itself would otherwise inherit the
        # global mean, which the main (text) bucket dominates; cross-modal cosines
        # sit lower, so its best matches never clear the gate. Centre it on the main
        # bucket's mean shifted by the measured modality gap instead.
        ref = max(bucket_counts, key=lambda b: (bucket_counts[b], b))
        ref_mean = bucket_means[ref]
        for bucket, offset in cold_bucket_offsets.items():
            if bucket != ref and bucket_counts.get(bucket, 0) < min_bucket_samples:
                bucket_means[bucket] = ref_mean + float(offset)

    centered_scale = np.array(
        [cos_arr[int(idx)] - bucket_means[buckets[int(idx)]] for idx in scale_indices],
        dtype=np.float64,
    )
    centered_mean = float(np.mean(centered_scale))
    raw_std = float(np.std(centered_scale))
    global_std = max(raw_std, float(min_global_std))

    return BucketCalibration(
        bucket_means=bucket_means,
        global_mean=global_mean,
        centered_mean=centered_mean,
        global_std=global_std,
        bucket_counts=bucket_counts,
        total_scale_rows=int(scale_indices.shape[0]),
    )


_MEDIA_BUCKETS = frozenset({"image", "audio", "video", "composite_vision"})
_GAP_REF_SAMPLE = 32
_GAP_BUCKET_SAMPLE = 64


def estimate_cold_bucket_offsets(
    store: StoreV2,
    samples: Sequence[tuple[str, str]],
    *,
    min_bucket_samples: int = MIN_BUCKET_SAMPLES,
) -> dict[str, float]:
    """Estimate how far below the main bucket each small media bucket's cosines sit.

    Uses the stored vectors only: the mean cosine between main-bucket and media
    vectors, minus the mean cosine among main-bucket vectors. Returns offsets for
    media buckets with fewer than ``min_bucket_samples`` scale rows.
    """
    by_bucket: dict[str, list[str]] = defaultdict(list)
    for key, bucket in samples:
        if key not in by_bucket[bucket]:
            by_bucket[bucket].append(key)
    if not by_bucket:
        return {}
    ref = max(by_bucket, key=lambda b: (len(by_bucket[b]), b))
    cold = [
        b for b, keys in by_bucket.items()
        if b != ref and b in _MEDIA_BUCKETS and 0 < len(keys) < min_bucket_samples
    ]
    ref_keys = by_bucket[ref][:_GAP_REF_SAMPLE]
    if not cold or len(ref_keys) < 2:
        return {}
    wanted = list(ref_keys)
    for b in cold:
        wanted.extend(by_bucket[b][:_GAP_BUCKET_SAMPLE])
    vectors = store.get_vectors(wanted)
    ref_mat = np.stack([vectors[k] for k in ref_keys if k in vectors]) if ref_keys else None
    if ref_mat is None or ref_mat.shape[0] < 2:
        return {}
    gram = ref_mat @ ref_mat.T
    n = gram.shape[0]
    ref_baseline = float((gram.sum() - np.trace(gram)) / (n * (n - 1)))
    offsets: dict[str, float] = {}
    for b in cold:
        keys = [k for k in by_bucket[b][:_GAP_BUCKET_SAMPLE] if k in vectors]
        if keys:
            cross = ref_mat @ np.stack([vectors[k] for k in keys]).T
            offsets[b] = float(cross.mean()) - ref_baseline
    return offsets


def score_z(cosine: float, bucket: str, calibration: BucketCalibration) -> float:
    """Calibrate a single cosine score against its bucket mean and shared global std dev."""
    mu_b = calibration.bucket_means.get(bucket, calibration.global_mean)
    centered = float(cosine) - mu_b
    return float((centered - calibration.centered_mean) / calibration.global_std)


def score_z_array(
    cosines: Sequence[float] | np.ndarray,
    buckets: Sequence[str],
    calibration: BucketCalibration,
) -> np.ndarray:
    """Vectorized z-score calibration across mixed-modality segments."""
    cos_arr = np.asarray(cosines, dtype=np.float64).reshape(-1)
    if len(buckets) != int(cos_arr.shape[0]):
        raise ValueError("cosines and buckets must have identical length.")
    if cos_arr.size == 0:
        return np.empty((0,), dtype=np.float64)
    mu_arr = np.array(
        [calibration.bucket_means.get(b, calibration.global_mean) for b in buckets],
        dtype=np.float64,
    )
    return ((cos_arr - mu_arr) - calibration.centered_mean) / calibration.global_std


def compute_dir_boost(z_dir: float) -> float:
    """Return capped semantic directory boost `min(0.75, 0.35 * max(z_dir - 1.0, 0))`."""
    return min(DIR_BOOST_CAP, DIR_BOOST_WEIGHT * max(float(z_dir) - DIR_BOOST_THRESHOLD, 0.0))


# ---------------------------------------------------------------------------
# §1.2 Query Parsing, Lookup Detector, Kind Hints & Fusion Math
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ParsedQuery:
    """Structured query terms, extracted modality kind hints, and lookup classification."""

    raw_query: str
    terms: tuple[str, ...]
    kind_hints: frozenset[str]
    is_lookup: bool


def _is_lookup_term(term: str) -> bool:
    has_digit = any(ch.isdigit() for ch in term)
    if not has_digit:
        return False
    has_letter = any(ch.isalpha() for ch in term)
    return has_letter or len(term) >= 4


def parse_query(query_text: str) -> ParsedQuery:
    """Extract non-stopword FTS5 terms, strip kind-hint tokens, and detect ID/code lookups."""
    terms: list[str] = []
    seen_lower: set[str] = set()
    kind_hints: set[str] = set()

    for raw_token in _TOKEN_RE.findall(query_text or ""):
        lower = raw_token.lower()
        mapped_kind = KIND_HINT_MAP.get(lower)
        if mapped_kind is not None:
            kind_hints.add(mapped_kind)
            continue
        if lower in STOPWORDS:
            continue
        if lower not in seen_lower:
            seen_lower.add(lower)
            terms.append(raw_token)

    is_lookup = bool(terms) and all(_is_lookup_term(term) for term in terms)
    return ParsedQuery(
        raw_query=query_text,
        terms=tuple(terms),
        kind_hints=frozenset(kind_hints),
        is_lookup=is_lookup,
    )


def _fts_quote_term(term: str) -> str:
    return '"' + term.replace('"', '""') + '"'


def compute_fused_score(
    *,
    z_eff: float,
    cov: float,
    scope: str = "personal",
    is_lookup: bool = False,
    kind_match: bool = False,
) -> float:
    """Compute the hybrid fused score."""
    w_meaning = LOOKUP_MEANING_WEIGHT if is_lookup else DEFAULT_MEANING_WEIGHT
    base_words = SCOPE_WORDS_WEIGHT.get(scope, SCOPE_WORDS_WEIGHT["personal"])
    w_words = (LOOKUP_WORDS_MULTIPLIER * base_words) if is_lookup else base_words
    kind_bonus = KIND_HINT_BONUS if kind_match else 0.0
    return (
        w_meaning * max(float(z_eff), 0.0)
        + w_words * (max(float(cov), 0.0) ** COV_POWER)
        + kind_bonus
    )


# ---------------------------------------------------------------------------
# §1.1–1.2 StoreV2 Hybrid Search
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HybridSearchHit:
    """Calibrated hybrid search hit returned by `search_v2`."""

    file_id: int
    file_path: str
    scope: str
    kind: str
    score: float
    z: float
    z_dir: float
    z_eff: float
    cov: float
    bm25: Optional[float]
    kind_bonus: float
    weak: bool
    chunk_id: Optional[int]
    chunk_index: Optional[int]
    chunk_key: Optional[str]
    centering_bucket: Optional[str]
    loc_start: Optional[float]
    loc_end: Optional[float]
    preview: str
    metadata: dict[str, Any]
    contexts: tuple[tuple[str, str], ...] = ()
    matched_terms: tuple[str, ...] = ()
    is_lookup: bool = False


@dataclass
class _ChunkRow:
    chunk_id: int
    file_id: int
    chunk_index: int
    chunk_key: Optional[str]
    centering_bucket: str
    loc_start: Optional[float]
    loc_end: Optional[float]
    sets_scale: int
    preview: str
    metadata_json: str
    dir_id: int
    scope: str
    file_path: str
    kind: str
    _parsed_meta: Optional[dict[str, Any]] = None

    def parsed_metadata(self) -> dict[str, Any]:
        if self._parsed_meta is None:
            self._parsed_meta = json.loads(self.metadata_json) if self.metadata_json else {}
        return self._parsed_meta


def _iter_vector_chunks(store: StoreV2, keys: Optional[Sequence[str]] = None) -> Iterator[_ChunkRow]:
    sql = """
        SELECT c.id, c.file_id, c.chunk_index, c.chunk_key, c.centering_bucket,
               c.loc_start, c.loc_end, c.sets_scale, c.preview, c.metadata_json,
               f.dir_id, f.scope, f.path, f.kind
        FROM chunks c JOIN files f ON f.id = c.file_id
    """
    if keys is None:
        for row in store._conn.execute(sql + " WHERE c.chunk_key IS NOT NULL"):
            yield _ChunkRow(*row)
    else:
        for batch in _key_batches(keys):
            binds = ",".join("?" for _ in batch)
            for row in store._conn.execute(sql + f" WHERE c.chunk_key IN ({binds})", batch):
                yield _ChunkRow(*row)


def _packed_chunk_rows(
    store: StoreV2,
    query: np.ndarray,
    matches: Callable[[_ChunkRow], bool],
    limit: int,
) -> dict[int, _ChunkRow]:
    """Select the nearest eligible unique vectors by Hamming distance, with all their occurrences."""
    selected: dict[int, _ChunkRow] = {}
    remaining = limit
    for keys in store.iter_one_bit_candidates(query):
        by_key = defaultdict(list)
        for row in _iter_vector_chunks(store, keys):
            if matches(row):
                by_key[row.chunk_key].append(row)
        for key in keys:
            if key in by_key:
                selected.update((row.chunk_id, row) for row in by_key[key])
                remaining -= 1
                if remaining == 0:
                    return selected
    return selected


def _directory_keys(store: StoreV2, dir_ids: Optional[Sequence[int]] = None) -> dict[int, str]:
    sql = "SELECT id, chunk_key FROM directories WHERE chunk_key IS NOT NULL"
    if dir_ids is None:
        return dict(store._conn.execute(sql))
    result: dict[int, str] = {}
    for batch in _key_batches(dir_ids):
        binds = ",".join("?" for _ in batch)
        result.update(store._conn.execute(sql + f" AND id IN ({binds})", batch))
    return result


def _normalize_filter_set(values: Optional[Iterable[str]]) -> Optional[set[str]]:
    if values is None:
        return None
    cleaned = {str(v).strip().lower() for v in values if str(v).strip()}
    return cleaned or None


def _split_modality_filters(
    modalities: Optional[Iterable[str]],
) -> tuple[Optional[set[str]], Optional[set[str]]]:
    mod_set = _normalize_filter_set(modalities)
    if mod_set is None:
        return None, None
    bucket_mods = {m for m in mod_set if m in VALID_CENTERING_BUCKETS}
    kind_mods = {m for m in mod_set if m not in VALID_CENTERING_BUCKETS}
    return bucket_mods, kind_mods


def _matches_filters(
    row: _ChunkRow,
    *,
    scope: Optional[str],
    bucket_mods: Optional[set[str]],
    kind_mods: Optional[set[str]],
    languages: Optional[set[str]],
    roles: Optional[set[str]],
    exclude_noise: bool,
    confident_only: bool,
) -> bool:
    if scope is not None and row.scope != scope:
        return False
    if bucket_mods is not None or kind_mods is not None:
        in_bucket = bool(bucket_mods and row.centering_bucket.lower() in bucket_mods)
        in_kind = bool(kind_mods and row.kind.lower() in kind_mods)
        if not (in_bucket or in_kind):
            return False
    if languages is not None or roles is not None or exclude_noise or confident_only:
        return VectorStore._matches_probe_filters(
            row.parsed_metadata(),
            languages=languages,
            roles=roles,
            exclude_noise=exclude_noise,
            confident_only=confident_only,
        )
    return True


def _collect_fts_coverage(
    store: StoreV2,
    terms: Sequence[str],
    *,
    scope: Optional[str],
    bucket_mods: Optional[set[str]],
    kind_mods: Optional[set[str]],
    languages: Optional[set[str]],
    roles: Optional[set[str]],
    exclude_noise: bool,
    confident_only: bool,
) -> tuple[dict[int, _ChunkRow], dict[int, set[int]], dict[int, float], dict[int, set[int]], dict[int, float]]:
    """Query FTS5 per non-stopword term so partial-coverage files (`cov >= 0.5`) qualify."""
    chunk_rows_by_id: dict[int, _ChunkRow] = {}
    chunk_matched_indices: dict[int, set[int]] = defaultdict(set)
    chunk_best_bm25: dict[int, float] = {}
    file_matched_indices: dict[int, set[int]] = defaultdict(set)
    file_best_bm25: dict[int, float] = {}

    if not terms:
        return (
            chunk_rows_by_id,
            chunk_matched_indices,
            chunk_best_bm25,
            file_matched_indices,
            file_best_bm25,
        )

    for term_idx, term in enumerate(terms):
        fts_expr = _fts_quote_term(term)
        rows = store._conn.execute(
            """
            SELECT c.id, c.file_id, c.chunk_index, c.chunk_key, c.centering_bucket,
                   c.loc_start, c.loc_end, c.sets_scale, c.preview, c.metadata_json,
                   f.dir_id, f.scope, f.path, f.kind,
                   bm25(fts, 3.0, 1.0, 1.5, 1.0) AS bm25_score
            FROM fts
            JOIN chunks c ON c.id = fts.rowid
            JOIN files f ON f.id = c.file_id
            WHERE fts MATCH ?
            """,
            (fts_expr,),
        ).fetchall()

        for r in rows:
            cid = int(r[0])
            row_obj = chunk_rows_by_id.get(cid)
            if row_obj is None:
                row_obj = _ChunkRow(
                    chunk_id=cid,
                    file_id=int(r[1]),
                    chunk_index=int(r[2]),
                    chunk_key=r[3],
                    centering_bucket=r[4],
                    loc_start=r[5],
                    loc_end=r[6],
                    sets_scale=int(r[7]),
                    preview=r[8],
                    metadata_json=r[9],
                    dir_id=int(r[10]),
                    scope=r[11],
                    file_path=r[12],
                    kind=r[13],
                )
                if not _matches_filters(
                    row_obj,
                    scope=scope,
                    bucket_mods=bucket_mods,
                    kind_mods=kind_mods,
                    languages=languages,
                    roles=roles,
                    exclude_noise=exclude_noise,
                    confident_only=confident_only,
                ):
                    continue
                chunk_rows_by_id[cid] = row_obj

            bm25_val = float(r[14])
            chunk_matched_indices[cid].add(term_idx)
            prev_c = chunk_best_bm25.get(cid)
            if prev_c is None or bm25_val < prev_c:
                chunk_best_bm25[cid] = bm25_val

            fid = row_obj.file_id
            file_matched_indices[fid].add(term_idx)
            prev_f = file_best_bm25.get(fid)
            if prev_f is None or bm25_val < prev_f:
                file_best_bm25[fid] = bm25_val

    return (
        chunk_rows_by_id,
        chunk_matched_indices,
        chunk_best_bm25,
        file_matched_indices,
        file_best_bm25,
    )


def _resolve_query_mode(
    query_mode: Optional[str],
    has_text: bool,
    has_vec: bool,
) -> Optional[str]:
    if query_mode is not None:
        mode = str(query_mode).strip().lower()
        if mode not in _VALID_QUERY_MODES:
            raise ValueError(
                f"Invalid query_mode {query_mode!r}; expected one of {sorted(_VALID_QUERY_MODES)}."
            )
        return mode
    if has_vec and not has_text:
        return "media_only"
    if has_vec or has_text:
        return "text"
    return None


def default_min_z(min_z: Optional[float], chunks: int) -> Optional[float]:
    """The `min_z` to search with: what was asked for, else no gate while the index is small.

    The weak-hit cut-off still sorts the likely results from the rest.
    """
    return 0.0 if min_z is None and chunks < SMALL_INDEX_CHUNKS else min_z


def _resolve_effective_z_gate(z_gate: Optional[float], min_z: Optional[float]) -> Optional[float]:
    raw_gate = min_z if min_z is not None else z_gate
    if raw_gate is None or raw_gate <= 0.0:
        return None
    return float(raw_gate)


def _build_hit(
    *,
    row: _ChunkRow,
    score: float,
    z: float,
    z_dir: float,
    z_eff: float,
    cov: float,
    bm25: Optional[float],
    kind_bonus: float,
    matched_terms: tuple[str, ...],
    is_lookup: bool,
) -> HybridSearchHit:
    return HybridSearchHit(
        file_id=row.file_id,
        file_path=row.file_path,
        scope=row.scope,
        kind=row.kind,
        score=float(score),
        z=float(z),
        z_dir=float(z_dir),
        z_eff=float(z_eff),
        cov=float(cov),
        bm25=bm25,
        kind_bonus=float(kind_bonus),
        weak=False,
        chunk_id=row.chunk_id,
        chunk_index=row.chunk_index,
        chunk_key=row.chunk_key,
        centering_bucket=row.centering_bucket,
        loc_start=row.loc_start,
        loc_end=row.loc_end,
        preview=row.preview,
        metadata=row.parsed_metadata(),
        contexts=(),
        matched_terms=matched_terms,
        is_lookup=is_lookup,
    )


def search_v2(
    store: StoreV2,
    *,
    query_text: Optional[str] = None,
    query_embedding: Optional[np.ndarray] = None,
    query_mode: Optional[str] = None,
    modalities: Optional[Iterable[str]] = None,
    scope: Optional[str] = "personal",
    top_k: int = 10,
    group_by_file: bool = True,
    z_gate: Optional[float] = DEFAULT_Z_GATE,
    cov_gate: float = DEFAULT_COV_GATE,
    min_z: Optional[float] = None,
    languages: Optional[Iterable[str]] = None,
    roles: Optional[Iterable[str]] = None,
    exclude_noise: bool = False,
    confident_only: bool = False,
    include_contexts: bool = True,
) -> list[HybridSearchHit]:
    """Run per-bucket z-score calibration and FTS5 coverage fusion on `StoreV2`."""
    if top_k < 0:
        raise ValueError("top_k must be non-negative.")

    has_text = bool(query_text and query_text.strip())
    has_vec = query_embedding is not None
    mode = _resolve_query_mode(query_mode, has_text, has_vec)
    if mode is None:
        return []
    if mode == "media_only" and not has_vec:
        return []

    if has_vec:
        assert query_embedding is not None
        q = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
        meta = store.get_meta()
        if "dim" in meta and int(meta["dim"]) != int(q.shape[0]):
            raise ValueError(
                f"Query dim={q.shape[0]} does not match index dim={meta['dim']}."
            )
    else:
        q = None

    if top_k == 0:
        return []

    eff_z_gate = _resolve_effective_z_gate(z_gate, min_z)
    bucket_mods, kind_mods = _split_modality_filters(modalities)
    lang_set = _normalize_filter_set(languages)
    role_set = _normalize_filter_set(roles)

    # 1. Query parsing & FTS5 coverage (disabled in `media_only` mode).
    if mode == "media_only":
        parsed = ParsedQuery(raw_query="", terms=(), kind_hints=frozenset(), is_lookup=False)
        fts_chunks: dict[int, _ChunkRow] = {}
        chunk_matched_idx: dict[int, set[int]] = {}
        chunk_best_bm25: dict[int, float] = {}
        file_matched_idx: dict[int, set[int]] = {}
        file_best_bm25: dict[int, float] = {}
    else:
        parsed = parse_query(query_text or "")
        (
            fts_chunks,
            chunk_matched_idx,
            chunk_best_bm25,
            file_matched_idx,
            file_best_bm25,
        ) = _collect_fts_coverage(
            store,
            parsed.terms,
            scope=scope,
            bucket_mods=bucket_mods,
            kind_mods=kind_mods,
            languages=lang_set,
            roles=role_set,
            exclude_noise=exclude_noise,
            confident_only=confident_only,
        )

    # 2. Score exactly, using either the full corpus or the packed-sign shortlist.
    z_by_chunk_id: dict[int, float] = {}
    z_dir_by_dir_id: dict[int, float] = {}
    dir_boost_by_dir_id: dict[int, float] = {}
    semantic_chunks: dict[int, _ChunkRow] = {}

    if q is not None:

        def matches(row: _ChunkRow) -> bool:
            return _matches_filters(
                row,
                scope=scope,
                bucket_mods=bucket_mods,
                kind_mods=kind_mods,
                languages=lang_set,
                roles=role_set,
                exclude_noise=exclude_noise,
                confident_only=confident_only,
            )

        packed = store.uses_one_bit_prefilter()
        reservoir: list[tuple[str, str]] = []
        score_keys: Optional[list[str]] = None
        if packed:
            shortlist = _packed_chunk_rows(store, q, matches, max(ONE_BIT_PREFILTER_CANDIDATES, top_k))
            # Preserve lexical matches and directory boosts even if their vectors did not pass Hamming.
            shortlist.update((cid, row) for cid, row in fts_chunks.items() if row.chunk_key is not None)
            rows = shortlist.values()
            dirs = {} if mode == "media_only" else _directory_keys(
                store, sorted({r.dir_id for r in rows})
            )
            reservoir = store.one_bit_calibration_reservoir()
            score_keys = [r.chunk_key for r in rows if r.chunk_key is not None]
            score_keys.extend(dirs.values())
            score_keys.extend(key for key, _ in reservoir)
        else:
            rows = _iter_vector_chunks(store)
            dirs = {} if mode == "media_only" else _directory_keys(store)

        vec_keys, vec_cosines = store.scan_float16_blocked(q, chunk_keys=score_keys)
        cosine_by_key = dict(zip(vec_keys, vec_cosines.tolist()))
        scored_rows = [r for r in rows if r.chunk_key in cosine_by_key]
        cosines = [cosine_by_key[r.chunk_key] for r in scored_rows]
        buckets = [r.centering_bucket for r in scored_rows]
        if packed:
            # Do not use any shortlist or backfill scores for calibration.
            sample = [(cosine_by_key[key], bucket) for key, bucket in reservoir if key in cosine_by_key]
            offsets = estimate_cold_bucket_offsets(
                store, [(key, bucket) for key, bucket in reservoir if key in cosine_by_key]
            )
            calibration = calibrate_bucket_stats(
                [cos for cos, _ in sample], [bucket for _, bucket in sample], [1] * len(sample),
                cold_bucket_offsets=offsets,
            )
        else:
            offsets = estimate_cold_bucket_offsets(
                store, [(r.chunk_key, r.centering_bucket) for r in scored_rows if r.sets_scale]
            )
            calibration = calibrate_bucket_stats(
                cosines, buckets, [r.sets_scale for r in scored_rows], cold_bucket_offsets=offsets,
            )

        for row, z in zip(scored_rows, score_z_array(cosines, buckets, calibration).tolist()):
            if packed or matches(row):
                semantic_chunks[row.chunk_id] = row
                z_by_chunk_id[row.chunk_id] = z

        if calibration.total_scale_rows > 0:
            for dir_id, dir_ck in dirs.items():
                if dir_ck in cosine_by_key:
                    z_dir = score_z(cosine_by_key[dir_ck], "text", calibration)
                    z_dir_by_dir_id[dir_id] = z_dir
                    dir_boost_by_dir_id[dir_id] = compute_dir_boost(z_dir)

    num_terms = len(parsed.terms)
    all_candidates_by_cid: dict[int, _ChunkRow] = {**fts_chunks, **semantic_chunks}
    if not all_candidates_by_cid:
        return []

    def _score_candidate(
        row_obj: _ChunkRow,
        *,
        has_semantic: bool,
        z_val: float,
        z_dir: float,
        z_eff: float,
        matched_idx: set[int],
        bm25: Optional[float],
    ) -> Optional[HybridSearchHit]:
        if mode == "media_only" and not has_semantic:
            return None
        cov = (len(matched_idx) / num_terms) if num_terms > 0 else 0.0
        kind_match = row_obj.kind.lower() in parsed.kind_hints
        if mode == "media_only":
            if eff_z_gate is not None and z_val < eff_z_gate:
                return None
            score = z_val
            kind_bonus = 0.0
            matched_terms: tuple[str, ...] = ()
        else:
            qualifies = (
                (eff_z_gate is None)
                or (has_semantic and z_eff >= eff_z_gate)
                or (cov >= cov_gate)
            )
            if not qualifies:
                return None
            kind_bonus = KIND_HINT_BONUS if kind_match else 0.0
            score = compute_fused_score(
                z_eff=z_eff,
                cov=cov,
                scope=row_obj.scope,
                is_lookup=parsed.is_lookup,
                kind_match=kind_match,
            )
            matched_terms = tuple(parsed.terms[i] for i in sorted(matched_idx))
        return _build_hit(
            row=row_obj,
            score=score,
            z=z_val,
            z_dir=z_dir,
            z_eff=z_eff,
            cov=cov,
            bm25=bm25,
            kind_bonus=kind_bonus,
            matched_terms=matched_terms,
            is_lookup=parsed.is_lookup,
        )

    raw_hits: list[HybridSearchHit] = []

    if group_by_file:
        chunks_by_file: dict[int, list[_ChunkRow]] = defaultdict(list)
        for row_obj in all_candidates_by_cid.values():
            chunks_by_file[row_obj.file_id].append(row_obj)

        for fid, file_chunks in chunks_by_file.items():
            sem_candidates = [c for c in file_chunks if c.chunk_id in z_by_chunk_id]
            has_semantic = bool(sem_candidates)
            if sem_candidates:
                # §1.1 step 5: keep each file_id's max-z segment (break ties by better BM25 then index).
                rep_chunk = max(
                    sem_candidates,
                    key=lambda c: (
                        z_by_chunk_id[c.chunk_id],
                        -(chunk_best_bm25[c.chunk_id] if c.chunk_id in chunk_best_bm25 else 0.0),
                        -c.chunk_index,
                    ),
                )
                best_z = z_by_chunk_id[rep_chunk.chunk_id]
                z_dir = z_dir_by_dir_id.get(rep_chunk.dir_id, 0.0)
                z_eff = best_z + dir_boost_by_dir_id.get(rep_chunk.dir_id, 0.0)
            else:
                rep_chunk = min(
                    file_chunks,
                    key=lambda c: (
                        chunk_best_bm25.get(c.chunk_id, 0.0),
                        c.chunk_index,
                    ),
                )
                best_z, z_dir, z_eff = 0.0, 0.0, 0.0

            hit = _score_candidate(
                rep_chunk,
                has_semantic=has_semantic,
                z_val=best_z,
                z_dir=z_dir,
                z_eff=z_eff,
                matched_idx=file_matched_idx.get(fid, set()),
                bm25=file_best_bm25.get(fid),
            )
            if hit is not None:
                raw_hits.append(hit)
    else:
        for cid, row_obj in all_candidates_by_cid.items():
            has_semantic = cid in z_by_chunk_id
            if has_semantic:
                z_val = z_by_chunk_id[cid]
                z_dir = z_dir_by_dir_id.get(row_obj.dir_id, 0.0)
                z_eff = z_val + dir_boost_by_dir_id.get(row_obj.dir_id, 0.0)
            else:
                z_val, z_dir, z_eff = 0.0, 0.0, 0.0

            hit = _score_candidate(
                row_obj,
                has_semantic=has_semantic,
                z_val=z_val,
                z_dir=z_dir,
                z_eff=z_eff,
                matched_idx=chunk_matched_idx.get(cid, set()),
                bm25=chunk_best_bm25.get(cid),
            )
            if hit is not None:
                raw_hits.append(hit)

    if not raw_hits:
        return []

    raw_hits.sort(
        key=lambda h: (
            -h.score,
            -h.z_eff,
            -h.cov,
            h.bm25 if h.bm25 is not None else 0.0,
            h.file_path,
            h.chunk_index if h.chunk_index is not None else 0,
        )
    )
    top_hits = raw_hits[:top_k]

    score_top = top_hits[0].score
    final_hits: list[HybridSearchHit] = []
    context_cache: dict[str, tuple[tuple[str, str], ...]] = {}

    for hit in top_hits:
        weak = score_top > 0.0 and hit.score < (WEAK_HIT_RATIO * score_top)
        if include_contexts:
            ctx = context_cache.get(hit.file_path)
            if ctx is None:
                ctx = tuple(store.get_contexts_for_path(hit.file_path))
                context_cache[hit.file_path] = ctx
        else:
            ctx = ()

        final_hits.append(
            HybridSearchHit(
                file_id=hit.file_id,
                file_path=hit.file_path,
                scope=hit.scope,
                kind=hit.kind,
                score=hit.score,
                z=hit.z,
                z_dir=hit.z_dir,
                z_eff=hit.z_eff,
                cov=hit.cov,
                bm25=hit.bm25,
                kind_bonus=hit.kind_bonus,
                weak=weak,
                chunk_id=hit.chunk_id,
                chunk_index=hit.chunk_index,
                chunk_key=hit.chunk_key,
                centering_bucket=hit.centering_bucket,
                loc_start=hit.loc_start,
                loc_end=hit.loc_end,
                preview=hit.preview,
                metadata=hit.metadata,
                contexts=ctx,
                matched_terms=hit.matched_terms,
                is_lookup=hit.is_lookup,
            )
        )

    return final_hits
