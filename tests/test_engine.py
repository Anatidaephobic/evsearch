"""End-to-end real hardware tests for evsearch on Apple Silicon MLX."""

from __future__ import annotations

import base64
import math
import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest

# Real weights on Apple Silicon MLX. Skip the module cleanly elsewhere, where the
# MLX-only names below don't exist; CI deselects it with -m "not weights".
pytest.importorskip("mlx.core", reason="requires Apple Silicon MLX")
pytestmark = pytest.mark.weights

from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image, ImageDraw

from evsearch import EmbeddingEngine, MultimodalItem, VectorStore
from evsearch.audio_probe import V1_PROBE_PATH, V2_PROBE_PATH, V3_PROBE_PATH
from evsearch.cli import main as cli_main
from evsearch.engine import _gather_vision_position_embeddings, load_audio_input
from evsearch.server import create_app
from evsearch.text_probe import DEFAULT_TEXT_LID_PROBE_PATH, DEFAULT_TEXT_ROLE_PROBE_PATH


def test_vision_position_lookup_matches_upstream():
    import mlx.core as mx
    from mlx_vlm.models.gemma4.config import VisionConfig
    from mlx_vlm.models.gemma4.vision import VisionPatchEmbedder

    patch_embedder = VisionPatchEmbedder(VisionConfig(hidden_size=4, position_embedding_size=7))
    positions = mx.array([[[0, 2], [6, 6], [-1, -1]], [[3, 4], [7, 1], [2, -1]]])
    padding = mx.all(positions == -1, axis=-1)
    for dtype in (mx.float32, mx.bfloat16):
        table = (mx.arange(56).reshape(2, 7, 4) / 3 - 8).astype(dtype)
        patch_embedder.position_embedding_table = table
        expected = patch_embedder._position_embeddings(positions, padding)
        actual = _gather_vision_position_embeddings(table, positions, padding)
        assert actual.dtype == expected.dtype
        assert mx.array_equal(actual, expected).item()


def _make_sunny_image(path: Path) -> Path:
    img = Image.new("RGB", (320, 320), (100, 180, 255))
    draw = ImageDraw.Draw(img)
    # Green grass at bottom
    draw.rectangle([0, 210, 320, 320], fill=(45, 165, 65))
    # Bright yellow sun
    draw.ellipse([210, 30, 290, 110], fill=(255, 225, 40))
    # Simple red house with brown roof
    draw.rectangle([50, 150, 150, 220], fill=(210, 50, 50))
    draw.polygon([(40, 150), (100, 95), (160, 150)], fill=(120, 60, 30))
    img.save(path)
    return path


def _make_night_image(path: Path) -> Path:
    img = Image.new("RGB", (320, 320), (10, 14, 35))
    draw = ImageDraw.Draw(img)
    # Crescent moon
    draw.ellipse([210, 35, 280, 105], fill=(245, 245, 220))
    draw.ellipse([230, 30, 295, 95], fill=(10, 14, 35))
    # Stars
    for x, y in [(40, 40), (90, 70), (140, 30), (60, 140), (170, 120), (260, 180), (110, 210)]:
        draw.ellipse([x - 3, y - 3, x + 3, y + 3], fill=(255, 255, 255))
    img.save(path)
    return path


def _make_sine_wav(path: Path, freq: float = 440.0, duration_s: float = 2.0, sr: int = 16000) -> Path:
    n = int(sr * duration_s)
    t = np.arange(n, dtype=np.float32) / sr
    samples = (0.3 * np.sin(2 * math.pi * freq * t) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())
    return path


def _make_speech_audio(tmp_dir: Path) -> tuple[Path, Path]:
    """Generate a real spoken-voice WAV + M4A using macOS `say` + `ffmpeg`."""
    wav_path = tmp_dir / "fox_speech.wav"
    m4a_path = tmp_dir / "fox_speech.m4a"
    aiff_path = tmp_dir / "fox_speech.aiff"

    say_bin = shutil.which("say")
    ffmpeg_bin = shutil.which("ffmpeg")
    if say_bin and ffmpeg_bin:
        subprocess.run(
            [say_bin, "-o", str(aiff_path), "The quick brown fox jumps over the lazy dog in the forest."],
            check=True,
            capture_output=True,
        )
        subprocess.run(
            [ffmpeg_bin, "-y", "-v", "error", "-i", str(aiff_path), "-ac", "1", "-ar", "16000", str(wav_path)],
            check=True,
            capture_output=True,
        )
        subprocess.run(
            [ffmpeg_bin, "-y", "-v", "error", "-i", str(wav_path), "-c:a", "aac", str(m4a_path)],
            check=True,
            capture_output=True,
        )
        aiff_path.unlink(missing_ok=True)
        return wav_path, m4a_path

    # Fallback if `say` unavailable
    _make_sine_wav(wav_path, freq=660.0)
    if ffmpeg_bin:
        subprocess.run(
            [ffmpeg_bin, "-y", "-v", "error", "-i", str(wav_path), "-c:a", "aac", str(m4a_path)],
            check=True,
            capture_output=True,
        )
    else:
        m4a_path = wav_path
    return wav_path, m4a_path


def _make_video_mp4(img_path: Path, wav_path: Path, out_path: Path) -> Path:
    ffmpeg_bin = shutil.which("ffmpeg")
    assert ffmpeg_bin, "ffmpeg required for video test"
    subprocess.run(
        [
            ffmpeg_bin, "-y", "-v", "error",
            "-loop", "1", "-i", str(img_path),
            "-i", str(wav_path),
            "-t", "2.5",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", "2",
            "-c:a", "aac", "-shortest",
            str(out_path),
        ],
        check=True,
        capture_output=True,
    )
    return out_path


@pytest.fixture(scope="module")
def media_fixtures(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    d = tmp_path_factory.mktemp("evsearch_media")
    sunny = _make_sunny_image(d / "sunny_house.png")
    night = _make_night_image(d / "night_stars.png")
    tone = _make_sine_wav(d / "tone_440hz.wav", freq=440.0)
    speech_wav, speech_m4a = _make_speech_audio(d)
    video = _make_video_mp4(sunny, speech_wav, d / "sunny_clip.mp4")

    md = d / "mars.md"
    md.write_text(
        "# Mars\nMars, known for its iron-oxide reddish appearance, is called the Red Planet.\n",
        encoding="utf-8",
    )
    code = d / "binary_search.py"
    code.write_text(
        "def binary_search(nums: list[int], target: int) -> int:\n"
        "    lo, hi = 0, len(nums) - 1\n"
        "    while lo <= hi:\n"
        "        mid = (lo + hi) // 2\n"
        "        if nums[mid] == target:\n"
        "            return mid\n"
        "        if nums[mid] < target:\n"
        "            lo = mid + 1\n"
        "        else:\n"
        "            hi = mid - 1\n"
        "    return -1\n",
        encoding="utf-8",
    )
    return {
        "dir": d,
        "sunny": sunny,
        "night": night,
        "tone": tone,
        "speech_wav": speech_wav,
        "speech_m4a": speech_m4a,
        "video": video,
        "md": md,
        "code": code,
    }


def _assert_unit_vectors(arr: np.ndarray, expected_rows: int, expected_dim: int) -> None:
    assert arr.shape == (expected_rows, expected_dim)
    assert np.all(np.isfinite(arr))
    norms = np.linalg.norm(arr, axis=-1)
    assert np.allclose(norms, 1.0, atol=1e-4)


def test_selective_loading_and_text_mrl():
    engine = EmbeddingEngine(mode="text")
    try:
        text_mem = engine.memory_stats()
        assert text_mem["active_mode"] == "text"
        assert text_mem["mlx_active_mb"] < 650.0  # Text-only 8-bit must stay ultralight

        q = engine.embed_texts(["Which planet is known as the Red Planet?"], task="SearchQuery")
        docs = engine.embed_texts(
            [
                "Mars, known for its reddish appearance, is often referred to as the Red Planet.",
                "Venus is often called Earth's twin because of its similar size.",
                "Saturn is famous for its prominent ring system.",
            ],
            task="Document",
        )
        _assert_unit_vectors(q, 1, 768)
        _assert_unit_vectors(docs, 3, 768)
        scores = (q @ docs.T)[0]
        assert scores[0] > scores[1] and scores[0] > scores[2]

        # Matryoshka truncation check across 512, 256, 128
        for dim in (512, 256, 128):
            q_d = engine.embed_texts(["Which planet is known as the Red Planet?"], task="SearchQuery", dim=dim)
            d_d = engine.embed_texts(
                [
                    "Mars is known as the Red Planet.",
                    "Venus is often called Earth's twin.",
                ],
                task="Document",
                dim=dim,
            )
            _assert_unit_vectors(q_d, 1, dim)
            _assert_unit_vectors(d_d, 2, dim)
            assert float(q_d[0] @ d_d[0]) > float(q_d[0] @ d_d[1])
    finally:
        engine.unload()
        assert not engine.is_loaded


def test_all_modalities_and_interleaved(media_fixtures: dict[str, Path]):
    engine = EmbeddingEngine(mode="all")
    try:
        all_mem = engine.memory_stats()
        assert all_mem["active_mode"] == "all"

        # 1. Image + Cross-modal text-to-image ranking
        img_vecs = engine.embed_images([media_fixtures["sunny"], media_fixtures["night"]])
        _assert_unit_vectors(img_vecs, 2, 768)

        q_imgs = engine.embed_texts(
            [
                "a bright yellow sun and red house on green grass under a blue sky",
                "a dark night sky with white stars and a crescent moon",
            ],
            task="SearchQuery",
        )
        img_scores = q_imgs @ img_vecs.T
        assert img_scores[0, 0] > img_scores[0, 1]
        assert img_scores[1, 1] > img_scores[1, 0]

        # 2. Audio (WAV via miniaudio + M4A via ffmpeg fallback) + text-to-audio
        aud_vecs = engine.embed_audio(
            [media_fixtures["speech_wav"], media_fixtures["speech_m4a"], media_fixtures["tone"]]
        )
        _assert_unit_vectors(aud_vecs, 3, 768)
        # Same spoken clip in WAV vs M4A should be very close
        assert float(aud_vecs[0] @ aud_vecs[1]) > 0.90

        if shutil.which("say"):
            q_aud = engine.embed_texts(["a human voice speaking about a brown fox and a dog"], task="SearchQuery")
            assert float(q_aud[0] @ aud_vecs[0]) > float(q_aud[0] @ aud_vecs[2])

        # 3. Video + Video-with-Audio
        vid_vec = engine.embed_videos([media_fixtures["video"]], fps=1, max_frames=4)
        _assert_unit_vectors(vid_vec, 1, 768)

        vid_aud_vec = engine.embed_videos([media_fixtures["video"]], fps=1, max_frames=4, with_audio=True)
        _assert_unit_vectors(vid_aud_vec, 1, 768)

        # 4. Interleaved text + image + audio in one vector
        interleaved = engine.embed_items(
            [
                MultimodalItem(
                    text="Outdoor daytime scene <|image|> with narration <|audio|>",
                    images=[media_fixtures["sunny"]],
                    audio=[media_fixtures["speech_wav"]],
                )
            ],
            dim=256,
        )
        _assert_unit_vectors(interleaved, 1, 256)
    finally:
        engine.unload()


def test_sqlite_index_and_cross_modal_search(media_fixtures: dict[str, Path], tmp_path: Path):
    db_path = tmp_path / "test_index.db"
    engine = EmbeddingEngine(mode="all")
    try:
        with VectorStore(db_path) as store:
            store.ensure_compatible(engine.model_id, 256)
            for key in ("md", "code", "sunny", "night", "speech_wav", "video"):
                p = media_fixtures[key]
                vec, modality, preview = engine.embed_file(p, dim=256, fps=1, max_frames=4)
                store.upsert(
                    item_id=str(p),
                    embedding=vec,
                    modality=modality,
                    source_path=str(p),
                    title=p.name,
                    preview=preview,
                )

            stats = store.stats()
            assert stats["total_items"] == 6
            assert stats["dim"] == 256

            # Text query -> code file
            q_code = engine.embed_texts(["binary search algorithm over sorted integers"], task="CodeRetrieval", dim=256)[0]
            code_hits = store.search(q_code, top_k=3)
            assert code_hits[0].title == "binary_search.py"

            # Text query -> markdown file
            q_mars = engine.embed_texts(["Which planet is called the Red Planet?"], task="SearchQuery", dim=256)[0]
            mars_hits = store.search(q_mars, top_k=3)
            assert mars_hits[0].title == "mars.md"

            # Text query filtered to images -> night stars image
            q_night = engine.embed_texts(["stars and crescent moon at night"], task="SearchQuery", dim=256)[0]
            img_hits = store.search(q_night, top_k=2, modalities=["image"])
            assert img_hits[0].title == "night_stars.png"
    finally:
        engine.unload()


def test_http_server_openai_and_multimodal(media_fixtures: dict[str, Path]):
    app = create_app(idle_timeout=0)
    with TestClient(app, base_url="http://127.0.0.1:8174") as client:
        # Lazy startup: model not yet loaded
        health0 = client.get("/health").json()
        assert health0["status"] == "ok"
        assert health0["loaded"] is False

        # OpenAI /v1/embeddings (text-only loads minimal text tower!)
        resp = client.post(
            "/v1/embeddings",
            json={
                "input": [
                    "Which planet is known as the Red Planet?",
                    "Mars is known as the Red Planet.",
                ],
                "dimensions": 256,
                "task": "SearchQuery",
            },
        )
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["dimensions"] == 256
        assert data["active_mode"] == "text"
        assert len(data["data"]) == 2
        assert len(data["data"][0]["embedding"]) == 256

        # Base64 encoding format check
        resp_b64 = client.post(
            "/v1/embeddings",
            json={"input": "hello world", "dimensions": 128, "encoding_format": "base64"},
        )
        assert resp_b64.status_code == 200
        raw_bytes = base64.b64decode(resp_b64.json()["data"][0]["embedding"])
        assert len(raw_bytes) == 128 * 4  # float32

        # Multimodal endpoint with data-URI image triggers auto-upgrade to vision
        img_b64 = base64.b64encode(media_fixtures["sunny"].read_bytes()).decode("ascii")
        resp_mm = client.post(
            "/v1/embeddings/multimodal",
            json={
                "items": [
                    {"text": "A sunny house", "images": [f"data:image/png;base64,{img_b64}"]},
                ],
                "dimensions": 256,
            },
        )
        assert resp_mm.status_code == 200, resp_mm.text
        mm_data = resp_mm.json()
        assert mm_data["active_mode"] == "vision"
        assert len(mm_data["data"][0]["embedding"]) == 256

        # Explicit unload releases memory cleanly
        unload_resp = client.post("/v1/unload").json()
        assert unload_resp["loaded"] is False


def _find_say_voice(locale_prefix: str) -> str | None:
    say_bin = shutil.which("say")
    if not say_bin:
        return None
    proc = subprocess.run([say_bin, "-v", "?"], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return None
    import re

    # Prefer natural Siri/Eddy/Flo/Reed voices when installed
    candidates: list[str] = []
    for line in proc.stdout.splitlines():
        m = re.match(r"^(.+?)\s+([a-z]{2}_[A-Z]{2})\s+#", line)
        if not m:
            continue
        voice_name = m.group(1).strip()
        loc = m.group(2).strip()
        if loc.startswith(locale_prefix):
            candidates.append(voice_name)
    for pref in ("Eddy", "Flo", "Reed", "Samantha", "Luciana", "Monica", "Paulina", "Thomas"):
        for c in candidates:
            if c.startswith(pref):
                return c
    return candidates[0] if candidates else None


def _synth_say_wav(voice: str, text: str, out_wav: Path) -> Path:
    say_bin = shutil.which("say")
    ffmpeg_bin = shutil.which("ffmpeg")
    assert say_bin and ffmpeg_bin
    aiff = out_wav.with_suffix(".aiff")
    subprocess.run([say_bin, "-v", voice, "-o", str(aiff), text], check=True, capture_output=True)
    subprocess.run(
        [ffmpeg_bin, "-y", "-v", "error", "-i", str(aiff), "-ac", "1", "-ar", "16000", str(out_wav)],
        check=True,
        capture_output=True,
    )
    aiff.unlink(missing_ok=True)
    return out_wav


def test_audio_linear_probe(media_fixtures: dict[str, Path], tmp_path: Path):
    silent_wav = tmp_path / "silence.wav"
    with wave.open(str(silent_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(np.zeros(16000 * 2, dtype=np.int16).tobytes())

    # Explicit v1 artifacts retain their original labels and threshold semantics.
    engine = EmbeddingEngine(probe_path=V1_PROBE_PATH)
    try:
        # 1. Pure-CPU silence short-circuit must not even load model weights
        sil_only = engine.classify_audio([silent_wav])
        assert len(sil_only) == 1
        assert sil_only[0].is_silence is True
        assert sil_only[0].label == "non_speech"
        assert sil_only[0].is_english_speech is False
        assert engine.is_loaded is False

        en_voice = _find_say_voice("en_")
        pt_voice = _find_say_voice("pt_")
        es_voice = _find_say_voice("es_")
        if not (en_voice and pt_voice and es_voice and shutil.which("ffmpeg")):
            pytest.skip("macOS multilingual `say` voices or `ffmpeg` not available")

        en_wav = _synth_say_wav(
            en_voice,
            "Please review the architecture diagram and send your detailed feedback before Friday afternoon.",
            tmp_path / "probe_en.wav",
        )
        pt_wav = _synth_say_wav(
            pt_voice,
            "Por favor revise o diagrama da arquitetura e envie suas observações antes de sexta-feira à tarde.",
            tmp_path / "probe_pt.wav",
        )
        es_wav = _synth_say_wav(
            es_voice,
            "Por favor revisa el diagrama de la arquitectura y envía tus comentarios antes del viernes por la tarde.",
            tmp_path / "probe_es.wav",
        )

        # 2. Tower-only classification (skips 24-layer language backbone)
        probes = engine.classify_audio(
            [en_wav, pt_wav, es_wav, media_fixtures["tone"], silent_wav]
        )
        assert engine.active_mode == "audio_only"
        assert not hasattr(engine._model, "language_model")
        assert probes[0].label == "en_speech"
        assert probes[0].is_english_speech is True
        assert probes[0].p_en_speech > 0.80

        assert probes[1].label == "other_speech"
        assert probes[1].is_english_speech is False

        assert probes[2].label == "other_speech"
        assert probes[2].is_english_speech is False

        assert probes[3].label == "non_speech"
        assert probes[3].is_english_speech is False

        assert probes[4].is_silence is True
        assert probes[4].label == "non_speech"

        # 3. Zero-overhead mid-pass capture during embed_audio & embed_file
        vecs = engine.embed_audio([en_wav, pt_wav, media_fixtures["tone"]], dim=256)
        _assert_unit_vectors(vecs, 3, 256)
        mid_probes = engine.last_audio_probes
        assert len(mid_probes) == 3
        assert [p.label for p in mid_probes] == ["en_speech", "other_speech", "non_speech"]
        assert engine.active_mode == "audio"
        for p_direct, p_mid in zip((probes[0], probes[1], probes[3]), mid_probes, strict=True):
            assert np.isclose(p_direct.p_en_speech, p_mid.p_en_speech, atol=2e-3)

        vec_f, mod_f, preview_f = engine.embed_file(en_wav, dim=256)
        _assert_unit_vectors(vec_f[None, :], 1, 256)
        assert mod_f == "audio"
        assert "en_speech" in preview_f
    finally:
        engine.unload()


@pytest.mark.skipif(
    not (V2_PROBE_PATH.exists() or V3_PROBE_PATH.exists()),
    reason="neither trained v2 nor v3 artifact is installed",
)
def test_v2_audio_probe_capture(media_fixtures: dict[str, Path]):
    # Mix short, silent, and multi-window inputs. Both entry points should
    # report the same gates in input order, including multiple clips per item.
    speech = load_audio_input(media_fixtures["speech_wav"])
    long_clip = np.tile(speech, 1 + 16000 * 10 // len(speech))
    silent = np.zeros(16000, dtype=np.float32)
    clips = [media_fixtures["tone"], silent, long_clip]
    expected_version = "3" if V3_PROBE_PATH.exists() else "2"
    engine = EmbeddingEngine()
    try:
        direct = engine.classify_audio(clips)
        assert all(p.format_version == expected_version for p in direct)
        assert direct[1].is_silence and not direct[1].has_speech
        if shutil.which("say"):
            assert direct[2].has_english_speech
        items = [
            MultimodalItem(text="Compare <|audio|> and <|audio|>", audio=clips[:2]),
            MultimodalItem(audio=clips[2:]),
        ]
        _assert_unit_vectors(engine.embed_items(items, dim=128), 2, 128)
        assert [len(ps) for ps in engine.last_item_audio_probes] == [2, 1]
        for a, b in zip(direct, engine.last_audio_probes, strict=True):
            assert a.label == b.label and a.is_silence == b.is_silence
            assert a.detected_languages == b.detected_languages
            assert a.is_pure_english_speech == b.is_pure_english_speech
            assert a.p_en_speech == pytest.approx(b.p_en_speech, abs=2e-3)
    finally:
        engine.unload()


@pytest.mark.skipif(
    not (DEFAULT_TEXT_LID_PROBE_PATH.exists() and DEFAULT_TEXT_ROLE_PROBE_PATH.exists()),
    reason="trained text v1 probe artifacts not installed",
)
def test_text_linear_probe(media_fixtures: dict[str, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    import json

    engine = EmbeddingEngine()
    try:
        # 1. Pure-CPU empty short-circuit must not load weights
        empty_out = engine.classify_text(["", "   \n\t "])
        assert len(empty_out) == 2
        assert all(p.is_empty and p.label == "noise" and not p.has_prose for p in empty_out)
        assert engine.is_loaded is False

        # 2. Standalone early-exit L02 mode (~158 MB, 3/24 layers)
        bilingual_doc = (
            "EmbeddingGemma 2 runs locally on Apple Silicon unified memory with selective modality towers "
            "and a compact early-exit linear probe for fast language identification across files on disk. "
            "The semantic retriever preserves cross-lingual meaning in the final projection layers while "
            "keeping surface orthographic signal cleanly separated in early transformer blocks.\n\n"
            "Além disso, o motor executa a indexação local diretamente em um único arquivo SQLite no MacBook Air, "
            "permitindo consultas híbridas rápidas sem depender de servidores externos ou GPUs dedicadas, "
            "mantendo baixo consumo de memória unificada durante longas varreduras em segundo plano."
        )
        samples = [
            "Please review the architecture diagram and send your detailed feedback before Friday afternoon.",
            "Por favor revise o diagrama da arquitetura e envie suas observações antes de sexta-feira à tarde.",
            "こんにちは、今日はいい天気ですね。図書館で新しい本を読みましょう。",
            "def add(a: int, b: int) -> int:\n    return a + b",
            '[project]\nname = "evsearch"\nversion = "0.1.0"\n[tool.pytest.ini_options]\ntestpaths = ["tests"]',
            "2026-12-01T12:00:01Z ERROR [db.pool] timeout after 3000ms req_id=a9f3c210 status=503",
            bilingual_doc,
        ]
        direct = engine.classify_text(samples)
        assert engine.active_mode == "text_probe_only"
        assert len(engine._model.language_model.layers) == 3

        assert direct[0].label == "en" and direct[0].content_role == "prose" and direct[0].is_pure_english_prose
        assert direct[1].label == "pt" and direct[1].content_role == "prose" and direct[1].language_confident
        assert direct[2].label == "ja" and direct[2].content_role == "prose" and direct[2].language_confident
        assert direct[3].label == "code" and direct[3].content_role == "source_code"
        assert direct[4].label == "code" and direct[4].content_role == "config"
        assert direct[5].label == "noise" and direct[5].content_role == "logs"
        assert direct[6].is_bilingual and {"en", "pt"}.issubset(set(direct[6].detected_languages))

        # 3. Mid-pass parity during embed_texts (auto-upgrades text_probe_only -> text)
        vecs = engine.embed_texts(samples, dim=256)
        _assert_unit_vectors(vecs, len(samples), 256)
        assert engine.active_mode == "text"
        mid = engine.last_text_probes
        assert len(mid) == len(samples)
        for a, b in zip(direct, mid, strict=True):
            assert a.label == b.label and a.content_role == b.content_role
            assert a.p_en == pytest.approx(b.p_en, abs=5e-3)
            assert a.p_code == pytest.approx(b.p_code, abs=5e-3)
            assert a.p_noise == pytest.approx(b.p_noise, abs=5e-3)

        # 4. embed_items (pure text + mixed multimodal) and embed_file
        items = [
            MultimodalItem(text="A sunny house in the park", images=[media_fixtures["sunny"]]),
            MultimodalItem(images=[media_fixtures["night"]]),
            MultimodalItem(text="Este documento está escrito em português."),
        ]
        _assert_unit_vectors(engine.embed_items(items, dim=128), 3, 128)
        assert len(engine.last_item_text_probes) == 3
        assert engine.last_item_text_probes[0] is not None and engine.last_item_text_probes[0].label == "en"
        assert engine.last_item_text_probes[1] is None
        assert engine.last_item_text_probes[2] is not None and engine.last_item_text_probes[2].label == "pt"

        # 4b. Interleaved media-adjacent whitespace must not inflate token_count or leak audio bleed
        t_ax = np.linspace(0, 3.0, 48000, endpoint=False, dtype=np.float32)
        tone_wav = 0.2 * np.sin(2 * np.pi * 440.0 * t_ax)
        short_texts = ["Trail running shoes review", "OK done."]
        _ = engine.embed_texts(short_texts, task=None, dim=128)
        base_short = engine.last_text_probes

        mm_checks = [
            MultimodalItem(text=short_texts[0], images=[media_fixtures["sunny"]]),
            MultimodalItem(text=short_texts[1], audio=[tone_wav]),
            MultimodalItem(text="<|image|> <|audio|>", images=[media_fixtures["sunny"]], audio=[tone_wav]),
        ]
        _assert_unit_vectors(engine.embed_items(mm_checks, dim=128), 3, 128)
        mm_probes = engine.last_item_text_probes
        assert mm_probes[0] is not None
        assert mm_probes[0].token_count == base_short[0].token_count == 4
        assert mm_probes[0].language_confident is False

        assert mm_probes[1] is not None
        assert mm_probes[1].token_count == base_short[1].token_count == 3
        assert mm_probes[1].detected_languages == ["en"]
        assert mm_probes[1].is_pure_english_prose is True
        assert abs(mm_probes[1].p_en - base_short[1].p_en) < 0.15

        assert mm_probes[2] is not None
        assert mm_probes[2].is_empty is True and mm_probes[2].token_count == 0

        vec_md, mod_md, _ = engine.embed_file(media_fixtures["md"], dim=128)
        _assert_unit_vectors(vec_md[None, :], 1, 128)
        assert mod_md == "text" and engine.last_text_probes[0].label == "en"

        vec_py, mod_py, _ = engine.embed_file(media_fixtures["code"], dim=128)
        _assert_unit_vectors(vec_py[None, :], 1, 128)
        assert mod_py == "code" and engine.last_text_probes[0].label == "code"
        assert engine.last_text_probes[0].content_role == "source_code"
    finally:
        engine.unload()

    # 5. CLI `probe-text` & `index` persisting `text_probe` into SQLite metadata_json
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    md_file = docs_dir / "nota.md"
    md_file.write_text("# Resumo\nEste texto em português descreve o projeto local.\n", encoding="utf-8")
    py_file = docs_dir / "helper.py"
    py_file.write_text("def square(x: int) -> int:\n    return x * x\n", encoding="utf-8")
    db_path = tmp_path / "idx.db"

    rc_probe = cli_main(["probe-text", "--file", str(md_file), "--file", str(py_file), "--json"])
    assert rc_probe == 0
    probe_payload = json.loads(capsys.readouterr().out)
    assert [it["label"] for it in probe_payload["items"]] == ["pt", "code"]

    rc_idx = cli_main(["index", str(docs_dir), "--db", str(db_path), "--dim", "128", "--quiet"])
    assert rc_idx == 0
    capsys.readouterr()
    with VectorStore(db_path) as store:
        rows = store._conn.execute("SELECT title, metadata_json FROM items ORDER BY title").fetchall()
        meta_by_title = {t: json.loads(m) for t, m in rows}
        assert meta_by_title["nota.md"]["text_probe"]["label"] == "pt"
        assert meta_by_title["helper.py"]["text_probe"]["label"] == "code"
        assert meta_by_title["helper.py"]["text_probe"]["content_role"] == "source_code"

    # 6. FastAPI /v1/text/probe and /v1/embeddings/multimodal text_probe field
    app = create_app(idle_timeout=0)
    with TestClient(app, base_url="http://127.0.0.1:8174") as client:
        r_tp = client.post(
            "/v1/text/probe",
            json={"text": ["This is a short English sentence.", "Este texto está em português."]},
        )
        assert r_tp.status_code == 200, r_tp.text
        tp_data = r_tp.json()
        assert tp_data["active_mode"] == "text_probe_only"
        assert [row["label"] for row in tp_data["data"]] == ["en", "pt"]

        img_b64 = base64.b64encode(media_fixtures["sunny"].read_bytes()).decode("ascii")
        r_mm = client.post(
            "/v1/embeddings/multimodal",
            json={
                "items": [{"text": "A sunny house", "images": [f"data:image/png;base64,{img_b64}"]}],
                "dimensions": 128,
            },
        )
        assert r_mm.status_code == 200, r_mm.text
        assert r_mm.json()["data"][0]["text_probe"]["label"] == "en"
        assert client.post("/v1/unload").json()["loaded"] is False

