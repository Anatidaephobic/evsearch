"""Unit tests for text probe window pooling, prefix masking, aggregation, and tag-probe schema."""

from __future__ import annotations

try:  # The probes run on MLX arrays on Apple Silicon and NumPy arrays under the PyTorch backend.
    import mlx.core as mx
except ImportError:
    mx = None
import numpy as np
import pytest

from evsearch.text_probe import (
    BAYESIAN_PRIOR_TOKENS,
    MIN_PROSE_TOKENS,
    TEXT_LID_CLASSES,
    TEXT_ROLE_CLASSES,
    TextLinearProbe,
    apply_social_wrapper_mask,
    bayesian_shrink_probabilities,
    build_body_token_mask,
    find_social_wrapper_spans,
    is_empty_text,
    normalize_text_nfc,
    pool_text_windows,
    prefix_token_count,
    split_task_prefix,
)

ARRAY_KINDS = ["numpy"] + (["mlx"] if mx is not None else [])


def as_array(kind, x):
    return mx.array(x) if kind == "mlx" else x



@pytest.fixture(scope="module")
def lid_probe(tmp_path_factory):
    rng = np.random.default_rng(123)
    path = tmp_path_factory.mktemp("head") / "text_lid_fixture.npz"
    w = rng.normal(0, 0.05, (len(TEXT_LID_CLASSES), 512)).astype(np.float32)
    b = np.linspace(-0.05, 0.05, len(TEXT_LID_CLASSES), dtype=np.float32)
    thresholds = np.full(len(TEXT_LID_CLASSES), 0.65, dtype=np.float32)
    thresholds[1] = 0.85  # pt peak rule uses its own threshold
    np.savez_compressed(
        path,
        format_version="1",
        probe_kind="lid",
        tap_point="layer_02",
        tap_layer=np.array(2, dtype=np.int32),
        pooling="body_mean_l2",
        window_tokens=np.array(64, dtype=np.int32),
        hop_tokens=np.array(32, dtype=np.int32),
        single_window_max=np.array(80, dtype=np.int32),
        classes=np.array(TEXT_LID_CLASSES),
        class_thresholds=thresholds,
        en_threshold=np.array(0.65, dtype=np.float32),
        W_eff=w,
        b_eff=b,
        metadata_json="{}",
    )
    return TextLinearProbe.from_npz(path)


@pytest.fixture(scope="module")
def role_probe(tmp_path_factory):
    rng = np.random.default_rng(456)
    path = tmp_path_factory.mktemp("role_head") / "text_role_fixture.npz"
    w = rng.normal(0, 0.05, (len(TEXT_ROLE_CLASSES), 512)).astype(np.float32)
    b = np.zeros(len(TEXT_ROLE_CLASSES), dtype=np.float32)
    np.savez_compressed(
        path,
        format_version="1",
        probe_kind="role",
        tap_point="layer_02",
        tap_layer=np.array(2, dtype=np.int32),
        pooling="body_mean_l2",
        classes=np.array(TEXT_ROLE_CLASSES),
        W_eff=w,
        b_eff=b,
        metadata_json="{}",
    )
    return TextLinearProbe.from_npz(path)


def row(**values: float) -> np.ndarray:
    """Place remaining posterior mass on `noise`."""
    p = np.zeros(len(TEXT_LID_CLASSES), dtype=np.float32)
    for cls, mass in values.items():
        p[TEXT_LID_CLASSES.index(cls)] = mass
    rem = 1.0 - float(p[:-1].sum())
    assert rem >= -1e-6
    p[-1] = max(0.0, rem)
    return p


@pytest.mark.parametrize(
    ("n", "starts"),
    [
        (1, [0]),
        (80, [0]),
        (81, [0, 17]),
        (96, [0, 32]),
        (120, [0, 32, 56]),
    ],
)
@pytest.mark.parametrize("kind", ARRAY_KINDS)
def test_pool_text_windows_and_posteriors(lid_probe: TextLinearProbe, n: int, starts: list[int], kind: str):
    x = np.random.default_rng(789).normal(size=(n, 512)).astype(np.float32)
    slices = [x] if n <= 80 else [x[s : s + 64] for s in starts]
    means = np.stack([s.mean(axis=0) for s in slices])
    means /= np.maximum(np.linalg.norm(means, axis=-1, keepdims=True), 1e-12)
    pooled_mx = pool_text_windows(as_array(kind, x))
    np.testing.assert_allclose(np.asarray(pooled_mx), means, atol=1e-6, rtol=1e-5)

    logits = means @ lid_probe.w_eff.T + lid_probe.b_eff
    logits -= logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs_ref = exp / exp.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(
        np.asarray(lid_probe.window_probabilities(as_array(kind, x))),
        probs_ref,
        atol=1e-6,
        rtol=1e-5,
    )


def test_prefix_and_body_mask_helpers():
    assert is_empty_text(None) and is_empty_text("") and is_empty_text("  \n\t ")
    assert not is_empty_text("Olá")

    assert split_task_prefix("Plain text") == ("", "Plain text")
    assert split_task_prefix("task: search result | query: Olá mundo") == (
        "task: search result | query: ",
        "Olá mundo",
    )
    assert split_task_prefix("title: notes_2026.md | text: Body line") == (
        "title: notes_2026.md | text: ",
        "Body line",
    )

    class _StubTok:
        eos_token_id = 1

        def __call__(self, s: str, add_special_tokens: bool = True):
            assert not s.endswith(" ")
            return {"input_ids": [2, 10, 11, 12, 1]}

    assert prefix_token_count(_StubTok(), "title: a.md | text: ") == 4
    assert prefix_token_count(_StubTok(), "") == 0

    ids = np.array([[2, 10, 11, 12, 50, 51, 258880, 1, 0]], dtype=np.int64)
    attn = np.array([[1, 1, 1, 1, 1, 1, 1, 1, 0]], dtype=np.int64)
    mask = build_body_token_mask(
        ids,
        attn,
        bos_id=2,
        eos_id=1,
        pad_id=0,
        media_token_ids=(258880,),
        prefix_lens=[4],
    )
    assert mask.tolist() == [[False, False, False, False, True, True, False, False, False]]


def test_isolated_english_and_sparse_prose_in_noise(lid_probe: TextLinearProbe):
    clean = lid_probe.aggregate_windows(np.stack([row(en=0.95)] * 3), token_count=120)
    assert clean.has_prose and clean.has_english_prose and clean.is_pure_english_prose
    assert clean.primary_language == clean.label == "en"
    assert clean.detected_languages == ["en"] and not clean.is_bilingual
    assert clean.prose_ratio == pytest.approx(1.0)
    assert clean.p_en == pytest.approx(0.95)
    assert clean.language_confident

    # Sparse English inside dominant noise keeps has_english_prose/primary_language but labels noise
    sparse = lid_probe.aggregate_windows(np.stack([row()] * 5 + [row(en=0.95)]), token_count=120)
    assert sparse.has_prose and sparse.has_english_prose
    assert sparse.primary_language == "en" and sparse.label == "noise"
    assert not sparse.is_pure_english_prose and not sparse.language_confident
    assert sparse.prose_ratio == pytest.approx(1 / 6)

    empty = lid_probe.empty_result()
    assert empty.is_empty and empty.label == "noise" and not empty.has_prose
    assert not empty.language_confident and empty.content_role == "noise"


def test_bilingual_and_threshold_gate(lid_probe: TextLinearProbe):
    p = np.stack([row(en=0.96)] * 4 + [row(pt=0.88)])
    res = lid_probe.aggregate_windows(p, token_count=200)
    assert res.detected_languages == ["en", "pt"]
    assert res.is_bilingual and res.has_english_prose and not res.is_pure_english_prose

    for tau, strict in [(0.65, True), (0.85, False)]:
        r2 = lid_probe.aggregate_windows(np.stack([row(en=0.72)]), en_threshold=tau, token_count=20)
        assert r2.has_english_prose and r2.is_pure_english_prose == strict


def test_code_dominance_vs_prose_with_code(lid_probe: TextLinearProbe, role_probe: TextLinearProbe):
    # Mostly code with 1 comment/prose window -> overall label is `code`
    p_code = np.stack([row(code=0.95)] * 4 + [row(en=0.85)])
    r_code = lid_probe.aggregate_windows(
        p_code,
        token_count=300,
        role_probabilities=np.tile([0.05, 0.90, 0.01, 0.01, 0.01, 0.01, 0.01], (5, 1)),
        role_probe=role_probe,
    )
    assert r_code.label == "code" and r_code.has_code and not r_code.language_confident
    assert r_code.p_code > 0.70
    assert r_code.content_role == "source_code" and r_code.role_confidence == pytest.approx(0.90)

    # Mostly English README with 1 fenced code window -> overall label is `en`
    p_readme = np.stack([row(en=0.94)] * 4 + [row(code=0.92)])
    r_readme = lid_probe.aggregate_windows(p_readme, token_count=300)
    assert r_readme.label == "en" and r_readme.has_code and r_readme.language_confident


def test_open_set_and_min_prose_tokens(lid_probe: TextLinearProbe):
    res_oth = lid_probe.aggregate_windows(np.stack([row(other_lang=0.98)]), token_count=30)
    assert res_oth.label == "other_lang" and not res_oth.language_confident

    res_tiny = lid_probe.aggregate_windows(
        np.stack([row(en=0.98)]), token_count=MIN_PROSE_TOKENS - 1
    )
    assert res_tiny.primary_language == "en" and not res_tiny.language_confident

    res_ok = lid_probe.aggregate_windows(np.stack([row(en=0.98)]), token_count=MIN_PROSE_TOKENS)
    assert res_ok.language_confident


def test_custom_tag_probe_npz_roundtrip(tmp_path):
    path = tmp_path / "custom_tag_probe.npz"
    w = np.ones((2, 768), dtype=np.float32) * 0.01
    b = np.array([0.1, -0.1], dtype=np.float32)
    np.savez_compressed(
        path,
        format_version="1",
        probe_kind="tag",
        tap_point="text_embeds",
        tap_layer=np.array(-1, dtype=np.int32),
        pooling="text_embeds",
        classes=np.array(["invoice", "other"]),
        W_eff=w,
        b_eff=b,
    )
    loaded = TextLinearProbe.from_npz(path)
    assert loaded.probe_kind == "tag" and loaded.tap_point == "text_embeds" and loaded.input_dim == 768


def test_normalize_text_nfc():
    nfd_vi = "t\u0103\u0301t ca\u0301c bo\u0301ng \u0111e\u0300n"
    nfc_vi = "t\u1eaft c\u00e1c b\u00f3ng \u0111\u00e8n"
    assert nfd_vi != nfc_vi
    assert normalize_text_nfc(nfd_vi) == nfc_vi

    code = "def f(x): return x**2"
    assert normalize_text_nfc(code) == code


def test_bayesian_length_shrinkage(lid_probe: TextLinearProbe):
    p_border = row(es=0.70, pt=0.30)
    assert np.allclose(bayesian_shrink_probabilities(p_border, None), p_border)

    # 5-token borderline posterior shrinks below 0.65 -> abstains on confidence
    shrunk_5 = bayesian_shrink_probabilities(p_border, 5)
    assert shrunk_5[2] < 0.65
    res_short = lid_probe.aggregate_windows(np.stack([p_border]), token_count=5)
    assert res_short.primary_language == "es"
    assert not res_short.language_confident

    # Same 0.70 posterior at 64 tokens remains confident; 0.98 stays confident at 5 tokens
    res_long = lid_probe.aggregate_windows(np.stack([p_border]), token_count=64)
    assert res_long.language_confident
    res_strong = lid_probe.aggregate_windows(np.stack([row(pt=0.98, es=0.02)]), token_count=5)
    assert res_strong.language_confident and BAYESIAN_PRIOR_TOKENS == 6.0


def test_social_wrapper_spans_and_mask():
    wrapped = "RT @dev_user99: aumentar a luminosidade #update https://t.co/a1b2c3d4"
    spans = find_social_wrapper_spans(wrapped)
    assert spans
    kept = "".join(ch for i, ch in enumerate(wrapped) if not any(a <= i < b for a, b in spans))
    assert "aumentar a luminosidade" in kept
    assert "@dev_user99" not in kept and "https://t.co" not in kept and "#update" not in kept

    # Pure URL / email / C preprocessor should not be stripped
    assert find_social_wrapper_spans("https://api.example.com/v2/items/abc?token=123") == []
    assert find_social_wrapper_spans("contact user@example.com for details") == []
    assert find_social_wrapper_spans("#include <stdio.h>\nint main(void) { return 0; }") == []

    # Fallback keeps original mask if <3 body tokens would remain after masking
    txt = "@user hi ok"
    offsets = [[(0, 0), (0, 5), (5, 8), (8, 11)]]
    base = np.array([[False, True, True, True]], dtype=bool)
    res_mask = apply_social_wrapper_mask(base, [txt], offsets)
    assert np.array_equal(res_mask, base)


def test_build_body_token_mask_strips_media_adjacent_whitespace():
    ws_id = 236743
    img_id = 258880
    aud_id = 258881
    ids = np.array(
        [
            # Row 0: whitespace before img, multi-ws sandwiched between img & aud, internal ws kept, ws after aud
            [2, 50, ws_id, img_id, ws_id, ws_id, aud_id, ws_id, 60, ws_id, 61, 1],
            # Row 1: pure text (no media tokens) keeps all whitespace tokens
            [2, 50, ws_id, 60, ws_id, 61, 1, 0, 0, 0, 0, 0],
        ],
        dtype=np.int64,
    )
    attn = np.array(
        [
            [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0],
        ],
        dtype=np.int64,
    )
    mask = build_body_token_mask(
        ids,
        attn,
        bos_id=2,
        eos_id=1,
        pad_id=0,
        media_token_ids=(img_id, aud_id),
        whitespace_token_ids=(ws_id,),
    )
    assert mask[0].tolist() == [
        False,  # BOS
        True,   # 50
        False,  # ws before img
        False,  # img
        False,  # ws sandwiched 1
        False,  # ws sandwiched 2
        False,  # aud
        False,  # ws after aud
        True,   # 60
        True,   # internal ws (not touching media)
        True,   # 61
        False,  # EOS
    ]
    assert mask[1].tolist() == [
        False, True, True, True, True, True, False, False, False, False, False, False
    ]
