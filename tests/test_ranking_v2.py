"""Weight-free unit tests for hybrid per-bucket z-score calibration, FTS5 fusion, and text gates."""

from __future__ import annotations

import numpy as np
import pytest

from evsearch.ranking_v2 import (
    DEFAULT_Z_GATE,
    MIN_GLOBAL_STD,
    calibrate_bucket_stats,
    compute_dir_boost,
    compute_fused_score,
    has_prose,
    has_words,
    parse_query,
    score_z,
    search_v2,
    should_embed_text,
)
from evsearch.store_v2 import ONE_BIT_PREFILTER_CANDIDATES, ONE_BIT_RESERVOIR_SIZE, ChunkInput, StoreV2


def _unit_with_cosine(base: np.ndarray, target_cosine: float, ortho_seed: int) -> np.ndarray:
    """Construct a unit vector with exact dot product `target_cosine` against unit vector `base`."""
    q = np.asarray(base, dtype=np.float64)
    q = q / np.linalg.norm(q)
    rng = np.random.default_rng(ortho_seed)
    noise = rng.normal(size=q.shape).astype(np.float64)
    # Keep index 1 orthogonal too so `_basis(dim, 1)` acts as a clean zero-similarity query.
    if q.shape[0] > 2:
        noise[1] = 0.0
    noise -= np.dot(noise, q) * q
    noise /= np.linalg.norm(noise)
    c = float(np.clip(target_cosine, -0.999999, 0.999999))
    vec = c * q + np.sqrt(max(0.0, 1.0 - c * c)) * noise
    return (vec / np.linalg.norm(vec)).astype(np.float32)


def _basis(dim: int = 64, idx: int = 0) -> np.ndarray:
    v = np.zeros((dim,), dtype=np.float32)
    v[idx] = 1.0
    return v


# ---------------------------------------------------------------------------
# §1.3 Prose & Numeric-Density Gates
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text,expected_words,expected_prose",
    [
        ("", False, False),
        ("   \n\t  ", False, False),
        ("1024, 2048, 4096, 8192", False, False),
        ("12345a", False, False),  # 1/6 = 16.7% < 20%
        ("1234a", True, False),    # 1/5 = 20% == threshold, only 1 word
        ("DEBUG=true", True, False),
        ("x = 1 + 2", True, False),
        ("only three words", True, False),
        ("TRX50 failed at boot.", True, True),
        ("Four plain English words", True, True),
        ("Café résumé naïve über", True, True),
        ("東京 大阪 京都 札幌", True, True),
    ],
)
def test_prose_and_word_gates(text: str, expected_words: bool, expected_prose: bool):
    assert has_words(text) is expected_words
    assert has_prose(text) is expected_prose
    assert should_embed_text(text) is expected_prose


# ---------------------------------------------------------------------------
# §1.1 Per-Bucket Z-Score Calibration Math
# ---------------------------------------------------------------------------


def test_per_bucket_calibration_neutralizes_composite_cone_and_uses_global_std():
    # Simulate 25 text background rows around ~0.57 and 25 composite_vision rows around ~0.64,
    # both with std ~0.04, plus one strong text candidate (0.71) and a mediocre composite one (0.72).
    rng = np.random.default_rng(7)
    text_bg = 0.57 + rng.normal(0.0, 0.04, size=25)
    comp_bg = 0.64 + rng.normal(0.0, 0.04, size=25)

    cosines = np.concatenate([text_bg, comp_bg, [0.71, 0.72]])
    buckets = ["text"] * 25 + ["composite_vision"] * 25 + ["text", "composite_vision"]
    sets_scale = [1] * 50 + [0, 0]

    cal = calibrate_bucket_stats(cosines, buckets, sets_scale)
    assert cal.bucket_counts == {"text": 25, "composite_vision": 25}
    assert cal.bucket_means["text"] == pytest.approx(float(np.mean(text_bg)), abs=1e-9)
    assert cal.bucket_means["composite_vision"] == pytest.approx(float(np.mean(comp_bg)), abs=1e-9)
    assert cal.centered_mean == pytest.approx(0.0, abs=1e-12)

    z_text = score_z(0.71, "text", cal)
    z_comp = score_z(0.72, "composite_vision", cal)
    # Even though 0.71 < 0.72 raw cosine, 0.71 is ~3.5 sigma above text vs ~2.0 sigma above composite.
    assert z_text > z_comp


def test_bucket_calibration_small_bucket_fallback_and_exclusions():
    # text has 20 scale-setting rows around 0.50; audio has only 5 (< 20) around 0.70 -> falls back to global mean.
    # Also inject an exact self-match (> 0.9995) and late backfill rows (sets_scale=0) that must be excluded.
    cosines = (
        [0.48, 0.52] * 10  # 20 text rows, mean=0.50
        + [0.70] * 5       # 5 audio rows (< 20)
        + [0.9999]         # exact self-match -> excluded from stats
        + [0.95, 0.96]     # backfill rows (sets_scale=0) -> excluded from stats
    )
    buckets = ["text"] * 20 + ["audio"] * 5 + ["text", "text", "text"]
    sets_scale = [1] * 25 + [1, 0, 0]

    cal = calibrate_bucket_stats(cosines, buckets, sets_scale)
    assert cal.total_scale_rows == 25
    assert cal.bucket_counts == {"text": 20, "audio": 5}
    expected_global = (0.50 * 20 + 0.70 * 5) / 25.0
    assert cal.global_mean == pytest.approx(expected_global, abs=1e-9)
    assert cal.bucket_means["text"] == pytest.approx(0.50, abs=1e-9)
    assert cal.bucket_means["audio"] == pytest.approx(expected_global, abs=1e-9)

    # Exact self-match was excluded from stats yet still scores highest z.
    assert score_z(0.9999, "text", cal) > score_z(0.70, "audio", cal)


def test_bucket_calibration_std_floor_prevents_zero_division():
    cosines = [0.60] * 25
    buckets = ["image"] * 25
    sets_scale = [1] * 25
    cal = calibrate_bucket_stats(cosines, buckets, sets_scale)
    assert cal.global_std == pytest.approx(MIN_GLOBAL_STD, abs=1e-12)
    assert score_z(0.60, "image", cal) == pytest.approx(0.0, abs=1e-12)
    assert score_z(0.66, "image", cal) == pytest.approx(3.0, abs=1e-9)


# ---------------------------------------------------------------------------
# §1.2 Query Parser & Fusion Formula
# ---------------------------------------------------------------------------


def test_parse_query_stopwords_kind_hints_and_lookup():
    q1 = parse_query("beach photo in Brazil")
    assert q1.terms == ("beach", "Brazil")
    assert q1.kind_hints == frozenset({"image"})
    assert q1.is_lookup is False

    q2 = parse_query("TRX50")
    assert q2.terms == ("TRX50",)
    assert q2.is_lookup is True

    q3 = parse_query("pdf TRX50 K7Q2LM")
    assert q3.terms == ("TRX50", "K7Q2LM")
    assert q3.kind_hints == frozenset({"pdf"})
    assert q3.is_lookup is True

    q4 = parse_query("4815162342")
    assert q4.terms == ("4815162342",)
    assert q4.is_lookup is True

    q5 = parse_query("123")  # < 4 chars and no letter
    assert q5.is_lookup is False

    q6 = parse_query("TRX50 error")
    assert q6.is_lookup is False

    # Lookup flips weights to w_meaning=0.5, w_words=2*base
    assert compute_fused_score(z_eff=2.0, cov=1.0, scope="personal", is_lookup=False) == pytest.approx(4.0)
    assert compute_fused_score(z_eff=2.0, cov=1.0, scope="code", is_lookup=False) == pytest.approx(3.0)
    assert compute_fused_score(z_eff=2.0, cov=1.0, scope="personal", is_lookup=True) == pytest.approx(5.0)
    assert compute_fused_score(z_eff=2.0, cov=1.0, scope="code", is_lookup=True) == pytest.approx(3.0)
    assert compute_dir_boost(2.4) == pytest.approx(0.49)
    assert compute_dir_boost(10.0) == pytest.approx(0.75)
    assert compute_dir_boost(0.8) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# End-to-End StoreV2 Integration
# ---------------------------------------------------------------------------


def _seed_background(
    store: StoreV2,
    q: np.ndarray,
    *,
    bucket: str,
    mean_cos: float,
    count: int = 24,
    std: float = 0.03,
    seed: int = 100,
    dir_id: int,
) -> None:
    # Balanced symmetric +/-std pairs guarantee exact target mean, exact target std, and zero >1σ outliers.
    offsets = np.array([-std, std] * (count // 2) + ([0.0] if count % 2 else []), dtype=np.float64)
    for i, off in enumerate(offsets):
        cos = float(np.clip(mean_cos + off, 0.05, 0.95))
        ck = f"bg_{bucket}_{i}"
        store.upsert_vector(ck, _unit_with_cosine(q, cos, seed * 100 + i), dtype="float16")
        fid = store.upsert_file(
            dir_id=dir_id,
            path=f"/bg/{bucket}/{i}.dat",
            dev=1,
            ino=10_000 + seed * 100 + i,
            mtime=1.0,
            size=100,
            kind="image" if bucket == "image" else "doc",
        )
        store.replace_file_chunks(
            fid,
            [
                ChunkInput(
                    chunk_index=0,
                    chunk_key=ck,
                    centering_bucket=bucket,
                    sets_scale=1,
                    body=f"background item {i}",
                )
            ],
        )


def test_store_v2_cross_modal_calibration_and_directory_boost(tmp_path):
    dim = 64
    q = _basis(dim, 0)

    with StoreV2(tmp_path / "hybrid.db") as store:
        store.ensure_compatible("mlx-community/embeddinggemma-2-8bit", dim)
        store.set_context("/Pictures", "Family photos")
        store.set_context("/Pictures/Rio 2025", "Brazil beach vacation")

        d_bg = store.upsert_directory("/bg", "bg")
        # text mean=0.57, image mean=0.60, composite_vision mean=0.64 (shared std ~0.03)
        _seed_background(store, q, bucket="text", mean_cos=0.57, count=200, std=0.03, seed=1, dir_id=d_bg)
        _seed_background(store, q, bucket="image", mean_cos=0.60, count=200, std=0.03, seed=2, dir_id=d_bg)
        _seed_background(store, q, bucket="composite_vision", mean_cos=0.64, count=200, std=0.03, seed=3, dir_id=d_bg)

        # Directory vector for "Pictures/Rio 2025" at z_dir ≈ +2.4 above text mean (0.57 + 2.4*0.03 = 0.642)
        store.upsert_vector("dir_rio", _unit_with_cosine(q, 0.642, 9001), dtype="float16")
        d_rio = store.upsert_directory("/Pictures/Rio 2025", "Rio 2025 Brazil beach vacation", chunk_key="dir_rio")

        # 1) Beach photo at z ≈ 1.65 (0.60 + 1.65*0.03 = 0.6495) inside Rio 2025 -> z_eff ≈ 1.65 + 0.49 = 2.14 >= 2.0!
        store.upsert_vector("ck_beach", _unit_with_cosine(q, 0.6495, 9002), dtype="float16")
        f_beach = store.upsert_file(
            dir_id=d_rio, path="/Pictures/Rio 2025/IMG_001.jpg", dev=1, ino=501, mtime=1.0, size=100, kind="image"
        )
        store.replace_file_chunks(
            f_beach,
            [
                ChunkInput(
                    chunk_index=0,
                    chunk_key="ck_beach",
                    centering_bucket="image",
                    rel_path="Pictures/Rio 2025/IMG_001.jpg",
                )
            ],
        )

        # 2) Unrelated sibling photo at z ≈ 0.0 (0.60) in same Rio 2025 folder -> z_eff ≈ 0.49 < 2.0 (excluded!).
        store.upsert_vector("ck_sib", _unit_with_cosine(q, 0.60, 9003), dtype="float16")
        f_sib = store.upsert_file(
            dir_id=d_rio, path="/Pictures/Rio 2025/IMG_999.jpg", dev=1, ino=502, mtime=1.0, size=100, kind="image"
        )
        store.replace_file_chunks(
            f_sib,
            [
                ChunkInput(
                    chunk_index=0,
                    chunk_key="ck_sib",
                    centering_bucket="image",
                    rel_path="Pictures/Rio 2025/IMG_999.jpg",
                )
            ],
        )

        # 3) Mediocre composite_vision page at cos=0.720 (z > 2.0 above 0.64) vs strong text doc at cos=0.700 (z > 3.5 above 0.57)
        store.upsert_vector("ck_comp_med", _unit_with_cosine(q, 0.720, 9004), dtype="float16")
        f_comp = store.upsert_file(
            dir_id=d_bg, path="/Notes/slide.pdf", dev=1, ino=503, mtime=1.0, size=100, kind="pdf"
        )
        store.replace_file_chunks(
            f_comp,
            [ChunkInput(chunk_index=0, chunk_key="ck_comp_med", centering_bucket="composite_vision")],
        )

        store.upsert_vector("ck_txt_strong", _unit_with_cosine(q, 0.700, 9005), dtype="float16")
        f_txt = store.upsert_file(
            dir_id=d_bg, path="/Notes/guide.md", dev=1, ino=504, mtime=1.0, size=100, kind="doc"
        )
        store.replace_file_chunks(
            f_txt,
            [ChunkInput(chunk_index=0, chunk_key="ck_txt_strong", centering_bucket="text")],
        )

        hits = search_v2(store, query_text="ocean coast", query_embedding=q, top_k=10)
        paths = [h.file_path for h in hits]
        assert "/Notes/guide.md" in paths
        assert "/Notes/slide.pdf" in paths
        assert "/Pictures/Rio 2025/IMG_001.jpg" in paths
        assert "/Pictures/Rio 2025/IMG_999.jpg" not in paths  # sibling in Rio folder must NOT flood

        # Calibrated z lets guide.md (cos=0.690, z~4.0) beat slide.pdf (cos=0.706, z~2.2)
        assert paths.index("/Notes/guide.md") < paths.index("/Notes/slide.pdf")

        beach_hit = next(h for h in hits if h.file_path == "/Pictures/Rio 2025/IMG_001.jpg")
        assert beach_hit.z < DEFAULT_Z_GATE
        assert beach_hit.z_dir > 2.0
        assert beach_hit.z_eff >= DEFAULT_Z_GATE
        assert beach_hit.contexts == (
            ("/Pictures", "Family photos"),
            ("/Pictures/Rio 2025", "Brazil beach vacation"),
        )


def test_store_v2_honest_nothing_found_fts_coverage_lookup_kind_hints_and_folding(tmp_path):
    dim = 64
    q = _basis(dim, 0)

    with StoreV2(tmp_path / "fts_fusion.db") as store:
        store.ensure_compatible("mlx-community/embeddinggemma-2-8bit", dim)
        d = store.upsert_directory("/docs", "docs")
        _seed_background(store, q, bucket="text", mean_cos=0.57, count=24, std=0.03, seed=5, dir_id=d)

        # Honest "nothing found": query with unrelated noise vector & unmatched FTS terms -> []
        q_unrelated = _basis(dim, 1)
        assert search_v2(store, query_text="quasar nebula", query_embedding=q_unrelated) == []

        # FTS5-only numeric/stub row (chunk_key=None) containing exact lookup code TRX50
        f_stub = store.upsert_file(
            dir_id=d, path="/docs/serials.csv", dev=1, ino=601, mtime=1.0, size=50, kind="doc"
        )
        store.replace_file_chunks(
            f_stub,
            [
                ChunkInput(
                    chunk_index=0,
                    chunk_key=None,
                    centering_bucket="text",
                    rel_path="docs/serials.csv",
                    ocr_text="TRX50",
                    body="100, 200, 300, TRX50",
                )
            ],
        )

        # Semantic doc with decent z=2.3 (cos=0.639) but zero TRX50 lexical match
        store.upsert_vector("ck_sem", _unit_with_cosine(q, 0.639, 9101), dtype="float16")
        f_sem = store.upsert_file(
            dir_id=d, path="/docs/overview.md", dev=1, ino=602, mtime=1.0, size=200, kind="doc"
        )
        store.replace_file_chunks(
            f_sem,
            [
                ChunkInput(
                    chunk_index=0,
                    chunk_key="ck_sem",
                    centering_bucket="text",
                    rel_path="docs/overview.md",
                    body="Preventing hardware crashes during coastal sunrise trips.",
                )
            ],
        )

        # Lookup query "TRX50": FTS5-only stub scores 4.0 (0.5*0 + 4.0*1.0^1.5) > semantic doc (~1.15)
        lookup_hits = search_v2(store, query_text="TRX50", query_embedding=q)
        assert len(lookup_hits) == 2
        assert lookup_hits[0].file_path == "/docs/serials.csv"
        assert lookup_hits[0].is_lookup is True
        assert lookup_hits[0].cov == pytest.approx(1.0)
        assert lookup_hits[0].weak is False
        # Strong-hit folding: overview.md (~1.15 < 0.5 * 4.0 = 2.0) is marked weak=True
        assert lookup_hits[1].file_path == "/docs/overview.md"
        assert lookup_hits[1].weak is True

        # Partial lexical coverage + Porter stemming: "preventing sunrise aurora" -> 2/3 match overview.md (cov=0.667 >= 0.5)
        partial_hits = search_v2(store, query_text="preventing sunrise aurora", query_embedding=q_unrelated)
        assert len(partial_hits) == 1
        assert partial_hits[0].file_path == "/docs/overview.md"
        assert partial_hits[0].cov == pytest.approx(2.0 / 3.0)
        assert partial_hits[0].matched_terms == ("preventing", "sunrise")

        # Kind hints: "sunrise photo" strips "photo" from FTS5 terms and gives +1.0 to kind="image"
        f_img = store.upsert_file(
            dir_id=d, path="/docs/sunrise_01.png", dev=1, ino=603, mtime=1.0, size=300, kind="image"
        )
        store.replace_file_chunks(
            f_img,
            [
                ChunkInput(
                    chunk_index=0,
                    chunk_key=None,
                    centering_bucket="image",
                    rel_path="docs/sunrise_01.png",
                    ocr_text="sunrise",
                )
            ],
        )
        f_unrelated_img = store.upsert_file(
            dir_id=d, path="/docs/moon.png", dev=1, ino=604, mtime=1.0, size=300, kind="image"
        )
        store.replace_file_chunks(
            f_unrelated_img,
            [ChunkInput(chunk_index=0, chunk_key=None, centering_bucket="image", rel_path="docs/moon.png")],
        )
        kind_hits = search_v2(store, query_text="sunrise photo", query_embedding=q_unrelated)
        assert [h.file_path for h in kind_hits] == ["/docs/sunrise_01.png", "/docs/overview.md"]
        assert kind_hits[0].kind_bonus == pytest.approx(1.0)
        assert kind_hits[0].cov == pytest.approx(1.0)
        assert kind_hits[1].kind_bonus == pytest.approx(0.0)


def test_store_v2_media_only_multimodal_grouping_and_filters(tmp_path):
    dim = 64
    q = _basis(dim, 0)

    with StoreV2(tmp_path / "modes.db") as store:
        store.ensure_compatible("mlx-community/embeddinggemma-2-8bit", dim)
        d = store.upsert_directory("/repo", "repo", scope="code")
        _seed_background(store, q, bucket="image", mean_cos=0.60, count=24, std=0.03, seed=9, dir_id=d)

        # Backfill chunk (sets_scale=0) has the highest cosine in a multi-chunk file, plus an FTS5-only chunk.
        store.upsert_vector("ck_c0", _unit_with_cosine(q, 0.645, 9201), dtype="float16")  # 1 < z < 2.0 (above bg, below gate)
        store.upsert_vector("ck_c1", _unit_with_cosine(q, 0.72, 9202), dtype="float16")  # z ≈ +4.0
        f_multi = store.upsert_file(
            dir_id=d, path="/repo/chart.png", dev=1, ino=701, mtime=1.0, size=500, kind="screenshot", scope="personal"
        )
        store.replace_file_chunks(
            f_multi,
            [
                ChunkInput(
                    chunk_index=0,
                    chunk_key="ck_c0",
                    centering_bucket="image",
                    loc_start=0.0,
                    body="chart header",
                    metadata={"text_probe": {"primary_language": "en", "language_confident": True, "content_role": "prose"}},
                ),
                ChunkInput(
                    chunk_index=1,
                    chunk_key="ck_c1",
                    centering_bucket="image",
                    sets_scale=0,
                    loc_start=10.0,
                    body="late backfill match",
                    metadata={"text_probe": {"primary_language": "en", "language_confident": True, "content_role": "prose"}},
                ),
                ChunkInput(
                    chunk_index=2,
                    chunk_key=None,
                    centering_bucket="text",
                    body="chart header noise",
                    metadata={"text_probe": {"label": "noise", "content_role": "noise"}},
                ),
            ],
        )

        # Media-only mode ignores FTS5 terms even if query_text passed via explicit query_mode="media_only",
        # skips chunk_key IS NULL, and qualifies on z >= 2.0.
        media_hits = search_v2(store, query_embedding=q, query_text="chart", query_mode="media_only", scope="personal")
        assert len(media_hits) == 1
        assert media_hits[0].chunk_index == 1  # max-z backfill segment wins group_by_file=True
        assert media_hits[0].cov == 0.0
        assert media_hits[0].score == pytest.approx(media_hits[0].z)

        # min_z=0 returns top-k ranked purely by calibrated z even below z_gate=2.0
        ungrouped_all = search_v2(
            store,
            query_embedding=q,
            query_mode="media_only",
            scope="personal",
            group_by_file=False,
            min_z=0.0,
            top_k=5,
        )
        assert len(ungrouped_all) == 5
        assert [(h.file_path, h.chunk_index) for h in ungrouped_all[:2]] == [
            ("/repo/chart.png", 1),
            ("/repo/chart.png", 0),
        ]
        assert ungrouped_all[1].z < DEFAULT_Z_GATE

        # Multimodal mode combines vector z and FTS5 coverage
        mm_hits = search_v2(
            store,
            query_text="backfill",
            query_embedding=q,
            query_mode="multimodal",
            scope="personal",
        )
        assert len(mm_hits) == 1
        assert mm_hits[0].cov == pytest.approx(1.0)
        assert mm_hits[0].score > mm_hits[0].z_eff

        # Probe filters + modality filters work cleanly
        assert (
            search_v2(
                store,
                query_text="noise",
                query_embedding=q,
                scope="personal",
                exclude_noise=True,
                modalities=["text"],
            )
            == []
        )
        assert (
            len(
                search_v2(
                    store,
                    query_embedding=q,
                    scope="personal",
                    languages=["en"],
                    confident_only=True,
                )
            )
            == 1
        )

        # Special FTS5 tokens and dim mismatch handling
        assert search_v2(store, query_text='NEAR "foo" C++ ???', query_embedding=None, scope="personal") == []
        with pytest.raises(ValueError, match="Query dim="):
            search_v2(store, query_embedding=np.ones((8,), dtype=np.float32))

        # Scope weight check: code scope uses w_words=1.0 (or 2.0 on lookup)
        f_code = store.upsert_file(
            dir_id=d, path="/repo/auth.py", dev=1, ino=702, mtime=1.0, size=100, kind="code", scope="code"
        )
        store.replace_file_chunks(
            f_code,
            [ChunkInput(chunk_index=0, chunk_key=None, centering_bucket="text", rel_path="repo/auth.py", body="def verify_TRX50(): pass")],
        )
        code_hits = search_v2(store, query_text="verify_TRX50", scope="code")
        assert len(code_hits) == 1
        assert code_hits[0].score == pytest.approx(2.0)  # is_lookup=True, code scope => w_words = 2 * 1.0 = 2.0


def test_prefilter_recall_calibration_and_exact_work_bound(tmp_path, monkeypatch):
    dim = 256
    rng = np.random.default_rng(201)
    query = rng.normal(size=dim).astype(np.float32)
    query /= np.linalg.norm(query)
    db_path = tmp_path / "prefilter.db"

    with StoreV2(db_path) as store:
        d = store.upsert_directory("/docs", "docs")
        fid = store.upsert_file(
            dir_id=d, path="/docs/corpus", dev=1, ino=1, mtime=1, size=1, kind="doc"
        )
        chunks = []
        # Distinct background cones; the known matches come from late backfill.
        for i in range(ONE_BIT_RESERVOIR_SIZE + 700):
            bucket = "text" if i % 2 else "composite_vision"
            cosine = rng.normal(0.40 if bucket == "text" else 0.55, 0.04)
            key = f"bg-{i:04}"
            store.upsert_vector(key, _unit_with_cosine(query, cosine, i))
            chunks.append(ChunkInput(i, key, bucket))
        for i, cosine in enumerate(np.linspace(0.84, 0.96, 10)):
            key = f"match-{i}"
            store.upsert_vector(key, _unit_with_cosine(query, cosine, 10_000 + i))
            chunks.append(ChunkInput(len(chunks), key, "text", sets_scale=0))
        store.replace_file_chunks(fid, chunks)

        search_kwargs = dict(query_embedding=query, group_by_file=False, top_k=10)
        exact_hits = search_v2(store, **search_kwargs)
        keys, cosines = store.scan_float16_blocked(query)
        matrix = np.vstack([
            np.frombuffer(blob, dtype=np.float16)
            for (blob,) in store._conn.execute("SELECT embedding FROM vectors ORDER BY chunk_key")
        ]).astype(np.float32)
        int8_scores = (np.rint(matrix * 127).astype(np.int8).astype(np.float32) / 127) @ query
        cosine_by_key = dict(zip(keys, cosines))
        bucket_by_key = {c.chunk_key: c.centering_bucket for c in chunks}
        int8_cal = calibrate_bucket_stats(
            int8_scores, [bucket_by_key[k] for k in keys], [int(k.startswith("bg-")) for k in keys]
        )
        int8_by_key = dict(zip(keys, int8_scores))
        int8_top = set(sorted(keys, key=lambda k: -score_z(int8_by_key[k], bucket_by_key[k], int8_cal))[:10])

    with StoreV2(db_path, one_bit_prefilter_threshold=100) as store:
        sample = store.one_bit_calibration_reservoir()
        assert len(sample) == ONE_BIT_RESERVOIR_SIZE
        expected_cal = calibrate_bucket_stats(
            [cosine_by_key[k] for k, _ in sample],
            [bucket for _, bucket in sample],
            [1] * len(sample),
        )
        scanned_keys = set()
        scan = store.scan_float16_blocked

        def count_exact_candidates(vector, *, chunk_keys=None, **kwargs):
            assert chunk_keys is not None  # no full-precision scan on the packed path
            scanned_keys.update(chunk_keys)
            return scan(vector, chunk_keys=chunk_keys, **kwargs)

        monkeypatch.setattr(store, "scan_float16_blocked", count_exact_candidates)
        approx_hits = search_v2(store, **search_kwargs)
        assert len(scanned_keys) <= ONE_BIT_RESERVOIR_SIZE + ONE_BIT_PREFILTER_CANDIDATES
        assert len(approx_hits) == len(exact_hits) == 10
        assert [h.chunk_key for h in approx_hits] == [h.chunk_key for h in exact_hits]
        assert {h.chunk_key for h in approx_hits} == int8_top
        for hit, exact_hit in zip(approx_hits, exact_hits):
            assert hit.z == pytest.approx(
                score_z(cosine_by_key[hit.chunk_key], hit.centering_bucket, expected_cal), abs=1e-5
            )
            assert hit.z == pytest.approx(exact_hit.z, rel=0.03)  # finite-sample std differs slightly


def test_prefilter_preserves_filter_fts_and_directory_paths(tmp_path):
    q = np.ones(32, dtype=np.float32) / np.sqrt(32)
    with StoreV2(tmp_path / "hybrid-packed.db", one_bit_prefilter_threshold=2) as store:
        store.upsert_vector("dir", q)
        d = store.upsert_directory("/docs", "docs", chunk_key="dir")
        wrong_scope = store.upsert_file(
            dir_id=d, path="/docs/code", dev=1, ino=1, mtime=1, size=1, kind="code", scope="code"
        )
        user_file = store.upsert_file(
            dir_id=d, path="/docs/personal", dev=1, ino=2, mtime=1, size=1, kind="doc"
        )
        wrong_chunks = []
        decoy = np.full_like(q, 0.04)
        decoy[0] = 1.0  # identical signs, but cosine below the semantic gate
        for i in range(ONE_BIT_PREFILTER_CANDIDATES + 10):
            key = f"closest-{i:04}"
            store.upsert_vector(key, decoy)
            wrong_chunks.append(ChunkInput(i, key, "text", sets_scale=0))
        store.replace_file_chunks(wrong_scope, wrong_chunks)

        # The eligible key would be crowded out if filters only ran after taking the first 500.
        store.upsert_vector("filtered-match", _unit_with_cosine(q, 0.8, 31))
        store.upsert_vector("lexical-match", _unit_with_cosine(q, 0.7, 32))
        store.upsert_vector("scale", _unit_with_cosine(q, 0.4, 33))
        store.replace_file_chunks(user_file, [
            ChunkInput(0, "filtered-match", "text", sets_scale=0),
            ChunkInput(1, "lexical-match", "text", body="uniqueidentifier", sets_scale=0),
            ChunkInput(2, "scale", "text"),
        ])
        semantic = search_v2(store, query_embedding=q)
        assert [hit.chunk_key for hit in semantic] == ["filtered-match"]

        # Search across scopes so the 500 nearest sign codes crowd out lexical-match.
        hits = search_v2(
            store, query_text="uniqueidentifier", query_embedding=q, scope=None, group_by_file=False, top_k=1
        )
        assert [hit.chunk_key for hit in hits] == ["lexical-match"]
        assert hits[0].cov == 1.0
        assert hits[0].z == pytest.approx(15.0, abs=0.01)
        assert hits[0].z_eff - hits[0].z == pytest.approx(0.75)


def test_small_media_bucket_is_centred_by_the_modality_gap(tmp_path) -> None:
    # A tiny index: a few notes and two photos. Text and image vectors sit around
    # different means (the modality gap), so a text query's cosine with the right
    # photo is far below its cosines with unrelated notes.
    from evsearch.ranking_v2 import estimate_cold_bucket_offsets

    dim = 64
    rng = np.random.default_rng(7)
    text_mean, image_mean = np.eye(dim)[0], np.eye(dim)[1]

    def unit(v):
        return (v / np.linalg.norm(v)).astype(np.float32)

    def residual():
        r = rng.normal(size=dim)
        r[:2] = 0.0
        return r / np.linalg.norm(r)

    photo_residual = residual()
    with StoreV2(tmp_path / "v2.db") as store:
        d = store.upsert_directory("/Users/me/Notes", "Notes")
        samples = []
        for i in range(8):
            key = f"note{i}"
            store.upsert_vector(key, unit(0.7 * text_mean + 0.7 * residual()), dtype="float32")
            fid = store.upsert_file(dir_id=d, path=f"/Users/me/Notes/n{i}.md", dev=1, ino=i + 1, mtime=1.0,
                                    size=10, kind="doc")
            store.replace_file_chunks(fid, [ChunkInput(chunk_index=0, chunk_key=key, centering_bucket="text")])
            samples.append((key, "text"))
        for name, res in (("meadow", photo_residual), ("drawing", residual())):
            store.upsert_vector(name, unit(0.7 * image_mean + 0.7 * res), dtype="float32")
            fid = store.upsert_file(dir_id=d, path=f"/Users/me/Notes/{name}.jpg", dev=1, ino=100 + len(name),
                                    mtime=1.0, size=10, kind="image")
            store.replace_file_chunks(fid, [ChunkInput(chunk_index=0, chunk_key=name, centering_bucket="image")])
            samples.append((name, "image"))

        offsets = estimate_cold_bucket_offsets(store, samples)
        assert set(offsets) == {"image"} and offsets["image"] < -0.2

        q = unit(0.7 * text_mean + 0.45 * photo_residual + 0.3 * residual())
        hits = search_v2(store, query_text="green hill blue sky", query_embedding=q, top_k=5)
        assert [h.file_path for h in hits][:1] == ["/Users/me/Notes/meadow.jpg"]
        assert "/Users/me/Notes/drawing.jpg" not in [h.file_path for h in hits]
