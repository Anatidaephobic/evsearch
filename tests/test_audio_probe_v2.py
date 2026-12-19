"""Window pooling and gate policy tests independent of the trained weights."""

try:  # The probes run on MLX arrays on Apple Silicon and NumPy arrays under the PyTorch backend.
    import mlx.core as mx
except ImportError:
    mx = None
import numpy as np
import pytest

from evsearch.audio_probe import AudioLinearProbe, V2_CLASSES, V3_CLASSES, trim_silence_and_chunk

ARRAY_KINDS = ["numpy"] + (["mlx"] if mx is not None else [])


def as_array(kind, x):
    return mx.array(x) if kind == "mlx" else x


@pytest.fixture(scope="module")
def probe(tmp_path_factory):
    rng = np.random.default_rng(123)
    path = tmp_path_factory.mktemp("head") / "fixture.npz"
    w = rng.normal(0, 0.015, (20, 3072)).astype(np.float32)
    w[0, 1536] = 200  # expose missing epsilon on a constant first channel
    thresholds = np.full(20, 0.75, dtype=np.float32)
    thresholds[1] = 0.90  # PT peak rule must use its own threshold
    np.savez_compressed(
        path, format_version="2", classes=V2_CLASSES, W_eff=w,
        b_eff=np.linspace(-0.1, 0.1, 20, dtype=np.float32), class_thresholds=thresholds,
        window_seconds=5.0, hop_seconds=2.5, metadata_json="{}",
    )
    return AudioLinearProbe.from_npz(path)


@pytest.mark.parametrize(("n", "starts"), [
    (1, [0]), (150, [0]), (151, [0, 26]), (187, [0, 62]), (200, [0, 62, 75]),
])
@pytest.mark.parametrize("kind", ARRAY_KINDS)
def test_window_posteriors(probe, n, starts, kind):
    x = np.random.default_rng(456).normal(size=(n, 1536)).astype(np.float32)
    x[:, 0] = 0
    slices = [x] if n <= 150 else [x[s:s + 125] for s in starts]
    stats = np.stack([np.r_[s.mean(0), np.sqrt(s.var(0) + 1e-6)] for s in slices])
    logits = stats @ probe.w_eff.T + probe.b_eff
    exp = np.exp(logits - logits.max(1, keepdims=True))
    np.testing.assert_allclose(
        np.asarray(probe.window_probabilities(as_array(kind, x))),
        exp / exp.sum(1, keepdims=True), atol=1e-6, rtol=1e-5,
    )


def row(**values):
    """Put remaining posterior mass in non_speech."""
    p = np.zeros(20, dtype=np.float32)
    for cls, mass in values.items():
        p[V2_CLASSES.index(cls)] = mass
    p[-1] = 1 - p[:-1].sum()
    return p


def test_isolated_english(probe):
    result = probe.aggregate_windows([row()] * 10 + [row(en=0.95)])
    assert result.has_speech and result.has_english_speech and result.is_pure_english_speech
    assert result.primary_language == result.label == "en"
    assert result.detected_languages == ["en"] and not result.is_bilingual
    assert result.speech_ratio == pytest.approx(1 / 11)
    assert result.p_en_speech == pytest.approx(0.95)


@pytest.mark.parametrize(("pt", "bilingual"), [(0.89, False), (0.91, True)])
def test_minority_language_peak_and_boundary_weight(probe, pt, bilingual):
    # PT is below 20% of the aggregate, but one confident PT window suffices.
    p = [row(en=0.98)] * 9 + [row(en=0.45, pt=0.45), row(pt=pt)]
    result = probe.aggregate_windows(p)
    expected_en = (9 * 0.98**4 + 0.9 * 0.45**3) / (9 * 0.98**3 + 0.9 * 0.45**2 + pt**3)
    assert result.p_en_speech == pytest.approx(expected_en)
    assert result.detected_languages == (["en", "pt"] if bilingual else ["en"])
    assert result.is_bilingual == bilingual and result.has_english_speech
    assert result.is_pure_english_speech != bilingual
    assert result.to_dict()["is_english_speech"] == result.is_pure_english_speech


def test_inclusive_gate_independent_of_strict_threshold(probe):
    result = probe.aggregate_windows([row(en=0.7, pt=0.3)])
    assert result.detected_languages == ["en", "pt"]
    assert result.has_english_speech and not result.is_pure_english_speech
    for tau, strict in [(0.65, True), (0.85, False)]:
        result = probe.aggregate_windows([row(en=0.7)], en_threshold=tau)
        assert result.has_english_speech and result.is_pure_english_speech == strict


def test_exact_speech_boundary_and_open_set(probe):
    result = probe.aggregate_windows([row(other_speech=0.5), row(en=0.49)])
    assert result.label == "other_speech" and result.has_speech
    assert result.speech_ratio == 0.5 and not result.has_english_speech


@pytest.mark.parametrize(("music", "label", "ratio"), [
    (0.5, "music", 0.25), (0.49, "non_speech", 0.0),
])
def test_empty_speech_set(probe, music, label, ratio):
    result = probe.aggregate_windows([row()] * 3 + [row(music_vocals=music)])
    assert result.label == label and result.music_ratio == ratio
    assert result.has_music == (ratio > 0)
    assert result.speech_ratio == 0 and not result.is_silence and not result.has_speech
    assert not result.has_english_speech and not result.is_pure_english_speech
    assert result.primary_language is None and not result.detected_languages
    assert not result.language_confident
    silence = probe.silence_result()
    assert silence.is_silence and silence.format_version == "2" and not silence.has_speech
    assert not silence.language_confident and not silence.has_music


def test_borrowed_words_read_as_the_dominant_language(probe):
    # A short smattering of another language must not change the answer.
    result = probe.aggregate_windows([row(es=0.97)] * 6 + [row(en=0.9)], duration_seconds=20)
    assert result.primary_language == result.label == "es"
    assert result.language_confident


@pytest.mark.parametrize(("duration", "confident"), [(1.99, False), (2.0, True), (None, True)])
def test_language_confident_needs_two_seconds_of_speech(probe, duration, confident):
    result = probe.aggregate_windows([row(en=0.97)], duration_seconds=duration)
    assert result.primary_language == "en"  # the label itself never changes
    assert result.language_confident == confident
    assert result.speech_seconds == (None if duration is None else pytest.approx(duration))


def test_language_confident_counts_speech_seconds_not_clip_length(probe):
    # 1 of 10 windows is speech: a 30 s clip holds 3 s of it, a 15 s clip only 1.5 s.
    windows = [row()] * 9 + [row(en=0.97)]
    assert probe.aggregate_windows(windows, duration_seconds=30).language_confident
    assert not probe.aggregate_windows(windows, duration_seconds=15).language_confident


@pytest.mark.parametrize(("lang", "mass", "confident"), [
    ("en", 0.74, False), ("en", 0.76, True),   # English uses its own threshold (0.75)
    ("pt", 0.89, False), ("pt", 0.91, True),   # Portuguese uses its own threshold (0.90)
])
def test_language_confident_uses_the_language_calibrated_threshold(probe, lang, mass, confident):
    result = probe.aggregate_windows([row(**{lang: mass})])
    assert result.primary_language == lang and result.has_speech
    assert result.language_confident == confident


def test_language_confident_is_false_for_unnamed_languages(probe):
    result = probe.aggregate_windows([row(other_speech=0.99)])
    assert result.label == "other_speech" and result.has_speech
    assert not result.language_confident


@pytest.mark.parametrize(("speech", "music", "confident"), [(1, 3, False), (2, 2, True), (3, 1, True)])
def test_language_confident_requires_music_not_to_outweigh_speech(probe, speech, music, confident):
    windows = [row(en=0.97)] * speech + [row(music_vocals=0.9)] * music
    result = probe.aggregate_windows(windows, duration_seconds=30)
    assert result.has_music and result.primary_language == "en"
    assert result.language_confident == confident


def test_to_dict_exposes_simplified_music_and_confidence_fields(probe):
    out = probe.aggregate_windows([row(en=0.97)] * 2 + [row(music_vocals=0.9)], duration_seconds=10).to_dict()
    assert {"language_confident", "has_music", "music_ratio", "p_music", "speech_seconds"} <= out.keys()
    assert not {"vocal_music_ratio", "p_music_vocals"} & out.keys()
    assert out["label"] == "en" and out["has_music"] and out["language_confident"]


def test_v3_taxonomy_loads_and_labels_music_directly(probe, tmp_path):
    p3_path = tmp_path / "probe_v3_fixture.npz"
    np.savez_compressed(
        p3_path, format_version="3", classes=V3_CLASSES, W_eff=probe.w_eff,
        b_eff=probe.b_eff, class_thresholds=probe.class_thresholds,
        window_seconds=5.0, hop_seconds=2.5, metadata_json="{}",
    )
    p3 = AudioLinearProbe.from_npz(p3_path)
    assert p3.format_version == "3" and p3.classes[-2:] == ("music", "non_speech")
    res = p3.aggregate_windows([row(music_vocals=0.92)], duration_seconds=5.0)
    assert res.format_version == "3" and res.label == "music" and res.has_music and not res.language_confident
    sil = p3.silence_result()
    assert sil.format_version == "3" and sil.is_silence and not sil.has_music


def test_trim_silence_and_chunk_behavior():
    sr = 16000
    assert trim_silence_and_chunk(np.zeros(sr * 5, dtype=np.float32), sr=sr) == ([], 0.0)

    active = np.full(sr * 2, 0.1, dtype=np.float32)
    short_pause = np.zeros(sr * 1, dtype=np.float32)
    long_pause = np.zeros(sr * 3, dtype=np.float32)
    # Lead/tail 2 s silence + 3 s internal gap dropped; 1 s internal pause kept -> 2 + 1 + 2 + 2 = 7 s
    signal = np.concatenate([np.zeros(sr * 2, dtype=np.float32), active, short_pause, active, long_pause, active, np.zeros(sr * 2, dtype=np.float32)])
    chunks, active_s = trim_silence_and_chunk(signal, sr=sr)
    assert len(chunks) == 1
    assert active_s == pytest.approx(7.0, abs=1e-4)

    # 75 s continuous active audio splits cleanly into 30 s, 30 s, 15 s chunks
    chunks_75, active_75 = trim_silence_and_chunk(np.full(sr * 75, 0.1, dtype=np.float32), sr=sr)
    assert [len(c) / sr for c in chunks_75] == [30.0, 30.0, 15.0]
    assert active_75 == pytest.approx(75.0, abs=1e-4)


def test_multi_chunk_posterior_aggregation(probe):
    # Simulating two 30 s chunks (11 windows each) stacked from separate languages
    chunk_pt = np.vstack([row(pt=0.96)] * 11)
    chunk_en = np.vstack([row(en=0.96)] * 11)
    stacked = np.vstack([chunk_pt, chunk_en])
    res = probe.aggregate_windows(stacked, duration_seconds=60.0)
    assert set(res.detected_languages) == {"pt", "en"}
    assert res.is_bilingual and res.has_english_speech and not res.is_pure_english_speech
