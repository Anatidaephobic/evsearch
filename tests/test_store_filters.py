"""Unit tests for VectorStore probe metadata filtering and CLI search flags."""

from __future__ import annotations

import numpy as np

from evsearch.cli import build_parser
from evsearch.store import VectorStore


def _unit(seed: int, dim: int = 8) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(dim,)).astype(np.float32)
    return v / np.linalg.norm(v)


def _populate_store(tmp_path) -> tuple[VectorStore, np.ndarray]:
    db = tmp_path / "filter_test.db"
    store = VectorStore(db)
    store.ensure_compatible("mlx-community/embeddinggemma-2-8bit", 8)
    q = _unit(0)

    items = [
        ("en_doc", "text", 1.0, {
            "text_probe": {
                "label": "en", "primary_language": "en", "detected_languages": ["en"],
                "language_confident": True, "content_role": "prose", "is_empty": False,
            }
        }),
        ("pt_doc", "text", 0.9, {
            "text_probe": {
                "label": "pt", "primary_language": "pt", "detected_languages": ["pt"],
                "language_confident": True, "content_role": "prose", "is_empty": False,
            }
        }),
        ("bilingual_en_pt", "text", 0.85, {
            "text_probe": {
                "label": "en", "primary_language": "en", "detected_languages": ["en", "pt"],
                "language_confident": True, "content_role": "prose", "is_empty": False,
            }
        }),
        ("pt_low_conf", "text", 0.88, {
            "text_probe": {
                "label": "pt", "primary_language": "pt", "detected_languages": ["pt"],
                "language_confident": False, "content_role": "prose", "is_empty": False,
            }
        }),
        ("py_code", "code", 0.8, {
            "text_probe": {
                "label": "code", "primary_language": None, "detected_languages": [],
                "language_confident": False, "content_role": "source_code", "is_empty": False,
            }
        }),
        ("toml_cfg", "code", 0.75, {
            "text_probe": {
                "label": "code", "primary_language": None, "detected_languages": [],
                "language_confident": False, "content_role": "config", "is_empty": False,
            }
        }),
        ("txt_noise", "text", 0.99, {
            "text_probe": {
                "label": "noise", "primary_language": None, "detected_languages": [],
                "language_confident": False, "content_role": "noise", "is_empty": False,
            }
        }),
        ("pt_audio", "audio", 0.7, {
            "audio_probe": {
                "label": "pt", "primary_language": "pt", "detected_languages": ["pt"],
                "language_confident": True, "is_silence": False,
            }
        }),
        ("sil_audio", "audio", 0.98, {
            "audio_probe": {
                "label": "non_speech", "primary_language": None, "detected_languages": [],
                "language_confident": False, "is_silence": True,
            }
        }),
        ("photo_img", "image", 0.6, {"size_bytes": 1024}),
    ]

    ortho = _unit(99)
    ortho = ortho - np.dot(ortho, q) * q
    ortho = ortho / np.linalg.norm(ortho)

    for idx, (item_id, mod, sim, meta) in enumerate(items):
        vec = sim * q + np.sqrt(max(0.0, 1.0 - sim * sim)) * ortho
        store.upsert(
            item_id=item_id,
            embedding=vec,
            modality=mod,
            source_path=f"/tmp/{item_id}",
            title=item_id,
            preview=item_id,
            metadata=meta,
        )
    return store, q


def test_store_probe_filters(tmp_path):
    store, q = _populate_store(tmp_path)
    try:
        # 1. Language filter across text + audio (includes bilingual detected_languages & low-conf)
        pt_hits = store.search(q, top_k=10, languages=["pt"])
        assert [h.id for h in pt_hits] == ["pt_doc", "pt_low_conf", "bilingual_en_pt", "pt_audio"]

        # 2. confident_only narrows to confident primary match
        pt_conf_hits = store.search(q, top_k=10, languages=["pt"], confident_only=True)
        assert [h.id for h in pt_conf_hits] == ["pt_doc", "pt_audio"]

        # 3. Role filter
        code_hits = store.search(q, top_k=10, roles=["source_code", "config"])
        assert {h.id for h in code_hits} == {"py_code", "toml_cfg"}

        # 4. exclude_noise drops text noise + audio non_speech while keeping image & valid items
        clean_hits = store.search(q, top_k=15, exclude_noise=True)
        clean_ids = {h.id for h in clean_hits}
        assert "txt_noise" not in clean_ids and "sil_audio" not in clean_ids
        assert {"en_doc", "pt_doc", "py_code", "pt_audio", "photo_img"} <= clean_ids

        # 5. Combined modalities + exclude_noise + roles
        prose_hits = store.search(q, top_k=10, modalities=["text", "code"], exclude_noise=True, roles=["prose"])
        assert {h.id for h in prose_hits} == {"en_doc", "pt_doc", "bilingual_en_pt", "pt_low_conf"}

        # 6. Empty result after filtering returns [] cleanly
        assert store.search(q, top_k=10, languages=["ja"]) == []
    finally:
        store.close()


def test_cli_search_filter_args():
    parser = build_parser()
    args = parser.parse_args([
        "search", "arquitetura", "--lang", "pt,en", "--role", "prose,source_code",
        "--exclude-noise", "--confident-only", "--json",
    ])
    assert args.lang == "pt,en"
    assert args.role == "prose,source_code"
    assert args.exclude_noise is True
    assert args.confident_only is True
    assert args.json is True

    args_def = parser.parse_args(["probe-text", "RT @u: hello https://t.co/x"])
    assert args_def.mask_social is False
    args_p = parser.parse_args(["probe-text", "RT @u: hello https://t.co/x", "--mask-social"])
    assert args_p.mask_social is True
