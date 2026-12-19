"""Comprehensive Out-of-Distribution (OOD) stress evaluation for text_lid_probe_v1 & text_role_probe_v1.

Evaluates four independent OOD stress suites on frozen weights (`mlx-community/embeddinggemma-2-8bit`):
  Suite A: Unseen social media (`cardiffnlp/tweet_sentiment_multilingual`) & short commands
           (`mteb/massive_scenario`) + body-token length calibration curve
  Suite B: Controlled text corruption & channel stress (diacritics stripped, 8% OCR noise,
           social wrapper with @user/URL/hashtag/emoji, ALL CAPS, stripped punctuation)
  Suite C: 14 brand-new unseen open-set `other_lang` languages from `Davlan/sib200`
  Suite D: Bilingual 64-token windowing, mixed code+prose, adversarial prefix mid-pass parity,
           and whole-disk repo scan (`src/`, `tests/`, `scripts/`, root files)

Run:
  uv run --with pyarrow python scripts/eval_text_probe_ood.py
"""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import argparse
import csv
import hashlib
import json
import random
import re
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import huggingface_hub.utils._auth as _hf_auth
import mlx.core as mx
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from evsearch.engine import EmbeddingEngine, resolve_local_model_path
from evsearch.text_probe import (
    DEFAULT_TEXT_LID_PROBE_PATH,
    DEFAULT_TEXT_ROLE_PROBE_PATH,
    TextProbeResult,
)

_hf_auth.get_token = lambda *a, **kw: None

ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = ROOT / "reports" / "evals" / "v1" / "text_probe_v1_ood.json"

TWEET_LANGS = [
    ("en", "english"),
    ("pt", "portuguese"),
    ("es", "spanish"),
    ("fr", "french"),
    ("de", "german"),
    ("it", "italian"),
    ("hi", "hindi"),
    ("ar", "arabic"),
]

MASSIVE_TARGETS = [
    ("en", "en"), ("pt", "pt"), ("es", "es"), ("fr", "fr"),
    ("de", "de"), ("it", "it"), ("nl", "nl"), ("pl", "pl"),
    ("ru", "ru"), ("tr", "tr"), ("ar", "ar"), ("hi", "hi"),
    ("zh", "zh-CN"), ("zh", "zh-TW"), ("ja", "ja"), ("ko", "ko"), ("vi", "vi"),
]

MASSIVE_UNSEEN = ["da", "hu", "ro", "sv", "fi", "cy", "af", "el", "he", "id", "th"]

# 14 languages never seen in text_lid_probe_v1 train, val, or release test!
SIB_14_UNSEEN = [
    "nno_Latn", "bos_Latn", "mkd_Cyrl", "als_Latn", "mlt_Latn",
    "cym_Latn", "gle_Latn", "est_Latn", "lao_Laoo", "mya_Mymr",
    "sin_Sinh", "ibo_Latn", "yor_Latn", "zul_Latn",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_tweets(lang_name: str, limit: int = 60) -> list[str]:
    p = hf_hub_download("cardiffnlp/tweet_sentiment_multilingual", f"data/{lang_name}/test.jsonl", repo_type="dataset")
    rows: list[str] = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            txt = json.loads(line)["text"].strip()
            if txt:
                rows.append(txt)
            if len(rows) >= limit:
                break
    return rows


def load_massive(lang_dir: str, start: int = 0, limit: int = 40) -> list[str]:
    p = hf_hub_download("mteb/massive_scenario", f"{lang_dir}/test-00000-of-00001.parquet", repo_type="dataset")
    tbl = pq.read_table(p, columns=["text"])
    texts = [str(x).strip() for x in tbl["text"].to_pylist() if str(x).strip()]
    return texts[start : start + limit]


def load_sib_test(lang_dir: str, limit: int = 30) -> list[str]:
    p = hf_hub_download("Davlan/sib200", f"data/{lang_dir}/test.tsv", repo_type="dataset")
    with open(p, encoding="utf-8") as f:
        rows = [r["text"].strip() for r in csv.DictReader(f, delimiter="\t") if r.get("text", "").strip()]
    rows.sort(key=lambda t: hashlib.blake2b(t.encode("utf-8"), digest_size=4).hexdigest())
    return rows[:limit]


def summarize_predictions(preds: list[TextProbeResult], expected_labels: list[str]) -> dict[str, Any]:
    n = len(preds)
    assert n == len(expected_labels) and n > 0
    primary_hits = sum(r.label == exp for r, exp in zip(preds, expected_labels))
    detected_hits = sum(exp in r.detected_languages for r, exp in zip(preds, expected_labels))
    conf_mask = [r.language_confident for r in preds]
    conf_n = sum(conf_mask)
    conf_hits = sum(r.label == exp for r, exp, c in zip(preds, expected_labels, conf_mask) if c)
    non_prose_fp = sum(r.label in ("code", "noise") for r in preds)
    return {
        "n": n,
        "primary_acc": round(primary_hits / n, 4),
        "detected_recall": round(detected_hits / n, 4),
        "lang_conf_cov": round(conf_n / n, 4),
        "lang_conf_n": conf_n,
        "lang_conf_prec": round(conf_hits / conf_n, 4) if conf_n else None,
        "code_or_noise_fp": non_prose_fp,
        "code_or_noise_fp_rate": round(non_prose_fp / n, 4),
    }


def strip_diacritics(text: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFD", text) if unicodedata.category(ch) != "Mn")


def inject_ocr_noise(text: str, seed: int, rate: float = 0.08) -> str:
    rng = random.Random(seed)
    subs = {"o": "0", "O": "0", "l": "1", "I": "1", "a": "e", "e": "a", "s": "5"}
    out: list[str] = []
    i = 0
    while i < len(text):
        ch = text[i]
        if ch.isalpha() and rng.random() < rate:
            act = rng.random()
            if act < 0.45 and ch in subs:
                out.append(subs[ch])
            elif act < 0.70 and len(text) > 12:
                # drop char
                pass
            elif act < 0.88:
                out.append(ch + ch)
            else:
                out.append(" " if ch != " " else "")
        else:
            out.append(ch)
        i += 1
    res = "".join(out).strip()
    return res if len(res) >= 3 else text


def run_suite_a(engine: EmbeddingEngine) -> dict[str, Any]:
    print("\n=== Suite A: Social Media (cardiffnlp) & Short Commands (massive_scenario) ===", flush=True)
    # 1. Tweets
    tw_texts: list[str] = []
    tw_expected: list[str] = []
    tw_lang_slices: list[tuple[str, int, int]] = []
    for code, tw_dir in TWEET_LANGS:
        rows = load_tweets(tw_dir, limit=60)
        s0 = len(tw_texts)
        tw_texts.extend(rows)
        tw_expected.extend([code] * len(rows))
        tw_lang_slices.append((code, s0, len(tw_texts)))

    tw_preds = engine.classify_text(tw_texts)
    tw_overall = summarize_predictions(tw_preds, tw_expected)
    tw_by_lang = {
        code: summarize_predictions(tw_preds[s0:s1], tw_expected[s0:s1])
        for code, s0, s1 in tw_lang_slices
    }
    print(f"  Tweets (n={tw_overall['n']}): acc={tw_overall['primary_acc']:.4f} conf_cov={tw_overall['lang_conf_cov']:.4f} conf_prec={tw_overall['lang_conf_prec']} code/noise_fp={tw_overall['code_or_noise_fp']}", flush=True)

    # 2. Massive scenario targets + unseen + length curve
    ms_texts: list[str] = []
    ms_expected: list[str] = []
    ms_slices: list[tuple[str, int, int]] = []
    for code, ms_dir in MASSIVE_TARGETS:
        rows = load_massive(ms_dir, start=0, limit=40)
        s0 = len(ms_texts)
        ms_texts.extend(rows)
        ms_expected.extend([code] * len(rows))
        ms_slices.append((f"{code}({ms_dir})", s0, len(ms_texts)))

    ms_preds = engine.classify_text(ms_texts)
    ms_overall = summarize_predictions(ms_preds, ms_expected)
    ms_by_lang = {
        lbl: summarize_predictions(ms_preds[s0:s1], ms_expected[s0:s1])
        for lbl, s0, s1 in ms_slices
    }

    # Body-token length calibration curve across MASSIVE target commands + tweets combined
    all_target_preds = tw_preds + ms_preds
    all_target_exp = tw_expected + ms_expected
    buckets = [
        ("1-2 tokens", 1, 2),
        ("3-4 tokens", 3, 4),
        ("5-8 tokens", 5, 8),
        ("9-16 tokens", 9, 16),
        ("17+ tokens", 17, 100000),
    ]
    length_curve: dict[str, Any] = {}
    for bname, lo, hi in buckets:
        b_preds = [r for r in all_target_preds if r.token_count is not None and lo <= r.token_count <= hi]
        b_exp = [e for r, e in zip(all_target_preds, all_target_exp) if r.token_count is not None and lo <= r.token_count <= hi]
        if b_preds:
            length_curve[bname] = summarize_predictions(b_preds, b_exp)

    # Unseen languages in MASSIVE
    ms_u_texts: list[str] = []
    ms_u_langs: list[str] = []
    ms_u_slices: list[tuple[str, int, int]] = []
    for udir in MASSIVE_UNSEEN:
        rows = load_massive(udir, start=0, limit=40)
        s0 = len(ms_u_texts)
        ms_u_texts.extend(rows)
        ms_u_langs.extend([udir] * len(rows))
        ms_u_slices.append((udir, s0, len(ms_u_texts)))
    ms_u_preds = engine.classify_text(ms_u_texts)
    ms_u_overall = {
        "n": len(ms_u_preds),
        "other_lang_acc": round(sum(r.label == "other_lang" for r in ms_u_preds) / len(ms_u_preds), 4),
        "named_lang_conf_fp": sum(r.language_confident for r in ms_u_preds),
        "named_lang_conf_fp_rate": round(sum(r.language_confident for r in ms_u_preds) / len(ms_u_preds), 4),
    }
    ms_u_by_lang = {}
    for udir, s0, s1 in ms_u_slices:
        sub = ms_u_preds[s0:s1]
        ms_u_by_lang[udir] = {
            "n": len(sub),
            "other_lang_acc": round(sum(r.label == "other_lang" for r in sub) / len(sub), 4),
            "named_lang_conf_fp": sum(r.language_confident for r in sub),
            "top_labels": dict(Counter(r.label for r in sub).most_common(3)),
        }

    print(f"  Massive targets (n={ms_overall['n']}): acc={ms_overall['primary_acc']:.4f} conf_cov={ms_overall['lang_conf_cov']:.4f} conf_prec={ms_overall['lang_conf_prec']}", flush=True)
    print(f"  Massive unseen 11 langs (n={ms_u_overall['n']}): other_lang_acc={ms_u_overall['other_lang_acc']:.4f} named_conf_fp={ms_u_overall['named_lang_conf_fp']}", flush=True)
    return {
        "tweets_overall": tw_overall,
        "tweets_by_lang": tw_by_lang,
        "massive_targets_overall": ms_overall,
        "massive_targets_by_lang": ms_by_lang,
        "massive_unseen_overall": ms_u_overall,
        "massive_unseen_by_lang": ms_u_by_lang,
        "token_length_calibration": length_curve,
    }


def run_suite_b(engine: EmbeddingEngine) -> dict[str, Any]:
    print("\n=== Suite B: Controlled Corruption & Channel Stress (400 clean -> 6 variants) ===", flush=True)
    langs = ["en", "pt", "es", "fr", "de", "pl", "tr", "vi", "ru", "ar"]
    clean_texts: list[str] = []
    expected: list[str] = []
    lang_slices: list[tuple[str, int, int]] = []
    for code in langs:
        rows = load_massive(code, start=40, limit=40)
        s0 = len(clean_texts)
        clean_texts.extend(rows)
        expected.extend([code] * len(rows))
        lang_slices.append((code, s0, len(clean_texts)))

    variants: dict[str, list[str]] = {
        "clean_ref": clean_texts,
        "diacritic_stripped": [strip_diacritics(t) for t in clean_texts],
        "ocr_noise_8pct": [inject_ocr_noise(t, seed=2026 + i, rate=0.08) for i, t in enumerate(clean_texts)],
        "social_wrapper": [f"RT @dev_user99: {t} #update https://t.co/a1b2c3d4 🔥" for t in clean_texts],
        "all_caps": [t.upper() for t in clean_texts],
        "no_punct_lower": [re.sub(r"[^\w\s]", "", t.lower()).strip() or t.lower() for t in clean_texts],
    }

    out: dict[str, Any] = {}
    for vname, vtexts in variants.items():
        preds = engine.classify_text(vtexts)
        summary = summarize_predictions(preds, expected)
        if vname == "diacritic_stripped":
            summary["by_lang"] = {
                code: summarize_predictions(preds[s0:s1], expected[s0:s1])
                for code, s0, s1 in lang_slices
            }
        out[vname] = summary
        print(f"  {vname:20s}: acc={summary['primary_acc']:.4f} conf_cov={summary['lang_conf_cov']:.4f} conf_prec={summary['lang_conf_prec']} code/noise_fp={summary['code_or_noise_fp']}", flush=True)

    sw_opt_preds = engine.classify_text(variants["social_wrapper"], mask_social_wrappers=True)
    sw_opt = summarize_predictions(sw_opt_preds, expected)
    out["social_wrapper_opt_in_mask"] = sw_opt
    print(f"  {'social_wrapper_opt':20s}: acc={sw_opt['primary_acc']:.4f} conf_cov={sw_opt['lang_conf_cov']:.4f} conf_prec={sw_opt['lang_conf_prec']} code/noise_fp={sw_opt['code_or_noise_fp']}", flush=True)
    return out


def run_suite_c(engine: EmbeddingEngine) -> dict[str, Any]:
    print("\n=== Suite C: 14 Brand-New Unseen Open-Set Languages (Davlan/sib200 test) ===", flush=True)
    texts: list[str] = []
    slices: list[tuple[str, int, int]] = []
    for ldir in SIB_14_UNSEEN:
        rows = load_sib_test(ldir, limit=30)
        s0 = len(texts)
        texts.extend(rows)
        slices.append((ldir, s0, len(texts)))

    preds = engine.classify_text(texts)
    by_lang: dict[str, Any] = {}
    for ldir, s0, s1 in slices:
        sub = preds[s0:s1]
        acc = sum(r.label == "other_lang" for r in sub) / len(sub)
        conf_fp = sum(r.language_confident for r in sub)
        by_lang[ldir] = {
            "n": len(sub),
            "other_lang_acc": round(acc, 4),
            "named_lang_conf_fp": conf_fp,
            "top_labels": dict(Counter(r.label for r in sub).most_common(3)),
        }
        print(f"  {ldir:10s}: other_lang={acc:.4f} conf_fp={conf_fp}/{len(sub)} top={by_lang[ldir]['top_labels']}", flush=True)

    n = len(preds)
    overall = {
        "n": n,
        "other_lang_acc": round(sum(r.label == "other_lang" for r in preds) / n, 4),
        "named_lang_conf_fp": sum(r.language_confident for r in preds),
        "named_lang_conf_fp_rate": round(sum(r.language_confident for r in preds) / n, 4),
        "by_lang": by_lang,
    }
    return overall


def run_suite_d(engine: EmbeddingEngine) -> dict[str, Any]:
    print("\n=== Suite D: Bilingual Windows, Mixed Code+Prose, Prefix Parity & Whole-Disk Repo ===", flush=True)
    # 1. Bilingual multi-sentence constructions (~200-300 tokens)
    sib_pools: dict[str, list[str]] = {}
    for code, sdir in [("en", "eng_Latn"), ("pt", "por_Latn"), ("es", "spa_Latn"), ("fr", "fra_Latn"), ("de", "deu_Latn"), ("ja", "jpn_Jpan"), ("zh", "zho_Hans")]:
        sib_pools[code] = load_sib_test(sdir, limit=25)

    pairs = [("en", "pt"), ("en", "es"), ("en", "ja"), ("fr", "de"), ("es", "pt"), ("en", "zh")]
    bi_cases: list[dict[str, Any]] = []
    for l1, l2 in pairs:
        for ratio_name, n1, n2 in [("50_50", 6, 6), ("80_20", 10, 2)]:
            p1 = " ".join(sib_pools[l1][:n1])
            p2 = " ".join(sib_pools[l2][n1 : n1 + n2])
            bi_cases.append({"pair": f"{l1}+{l2}", "ratio": ratio_name, "expected": {l1, l2}, "text": f"{p1}\n\n{p2}"})

    bi_preds = engine.classify_text([c["text"] for c in bi_cases])
    bi_rows = []
    exact_set_hits = 0
    both_detected_hits = 0
    pure_en_fp = 0
    for c, r in zip(bi_cases, bi_preds):
        det = set(r.detected_languages)
        exact = det == c["expected"]
        both = c["expected"].issubset(det)
        exact_set_hits += int(exact)
        both_detected_hits += int(both)
        pure_en_fp += int(r.is_pure_english_prose)
        bi_rows.append({
            "pair": c["pair"], "ratio": c["ratio"], "label": r.label,
            "detected_languages": r.detected_languages, "is_bilingual": r.is_bilingual,
            "is_pure_english_prose": r.is_pure_english_prose, "tokens": r.token_count,
        })
    print(f"  Bilingual ({len(bi_cases)} cases): both_detected={both_detected_hits}/{len(bi_cases)} exact_set={exact_set_hits}/{len(bi_cases)} pure_en_fp={pure_en_fp}", flush=True)

    # 2. Mixed code + non-English comments & Markdown + fenced code
    pt_prose_block = " ".join(sib_pools["pt"][:8])
    en_prose_block = " ".join(sib_pools["en"][:8])
    py_block = "\n".join([
        "def compute_cosine_scores(matrix: np.ndarray, query: np.ndarray) -> np.ndarray:",
        "    norms = np.linalg.norm(matrix, axis=1, keepdims=True)",
        "    normalized = matrix / np.maximum(norms, 1e-12)",
        "    return normalized @ query",
        "",
        "def top_k_indices(scores: np.ndarray, k: int = 10) -> list[int]:",
        "    order = np.argpartition(-scores, min(k, len(scores)) - 1)[:k]",
        "    return [int(i) for i in order[np.argsort(-scores[order])]]",
    ])
    mixed_cases = [
        ("md_mostly_en_20pct_code", f"# Retrieval Pipeline\n\n{en_prose_block}\n\n```python\n{py_block}\n```\n"),
        ("md_50_50_pt_and_code", f"# Guia Técnico\n\n{pt_prose_block}\n\n```python\n{py_block}\n```\n"),
        ("py_mostly_code_pt_comments", f'"""Módulo de busca vetorial em memória."""\n\n{py_block}\n\n# Executa a normalização vetorial em lotes.\n{py_block}\n'),
    ]
    mixed_preds = engine.classify_text([t for _, t in mixed_cases])
    mixed_out = [
        {
            "case": name,
            "label": r.label,
            "content_role": r.content_role,
            "has_code": r.has_code,
            "detected_languages": r.detected_languages,
            "prose_ratio": round(r.prose_ratio, 3),
            "code_ratio": round(r.code_ratio, 3),
        }
        for (name, _), r in zip(mixed_cases, mixed_preds)
    ]

    # 3. Adversarial prefix + mid-pass parity (20 OOD texts)
    raw_20 = (
        load_tweets("portuguese", 5)
        + load_tweets("english", 5)
        + load_tweets("arabic", 5)
        + [
            "def f(x: int) -> int:\n    return x * 2 + 1",
            "SELECT id, user_id FROM events WHERE status = 'ok' LIMIT 20;",
            "[server]\nhost = '127.0.0.1'\nport = 8174",
            "2026-12-01T10:00:00Z ERROR [worker] OOM killed pid=412",
            "dGhpcyBpcyBhIGJhc2U2NCBzdHJpbmcgd2l0aCBub3RoaW5nIGluIGl0",
        ]
    )
    adv_titles = ["main.py", "notas.md", "config.json", "server.log"]
    prefixed_20 = [f"title: {adv_titles[i % len(adv_titles)]} | text: {t}" for i, t in enumerate(raw_20)]

    stand_raw = engine.classify_text(raw_20)
    stand_pref = engine.classify_text(prefixed_20)
    _ = engine.embed_texts(prefixed_20, dim=128)
    mid_pref = engine.last_text_probes

    max_delta = 0.0
    parity_matches = 0
    adv_label_matches = 0
    for sr, sp, mp in zip(stand_raw, stand_pref, mid_pref):
        adv_label_matches += int(sr.label == sp.label)
        parity_matches += int(sp.label == mp.label and sp.content_role == mp.content_role)
        max_delta = max(
            max_delta,
            abs(sp.p_en - mp.p_en),
            abs(sp.p_code - mp.p_code),
            abs(sp.p_noise - mp.p_noise),
            abs(sp.p_other_lang - mp.p_other_lang),
        )
    print(f"  Adversarial prefix invariance: {adv_label_matches}/{len(raw_20)} | mid-pass parity: {parity_matches}/{len(raw_20)} max_delta={max_delta:.6f}", flush=True)

    # 4. Whole-disk scan of evsearch repo
    repo_files: list[tuple[str, Path]] = []
    for p in sorted(
        list((ROOT / "src").rglob("*.py"))
        + list((ROOT / "tests").rglob("*.py"))
        + list((ROOT / "scripts").rglob("*.py"))
        + [ROOT / "README.md", ROOT / "pyproject.toml"]
    ):
        if p.is_file() and "__pycache__" not in p.parts:
            repo_files.append((p.suffix.lower(), p))

    repo_texts = [p.read_text(encoding="utf-8", errors="replace")[:8000] for _, p in repo_files]
    t_repo = time.perf_counter()
    repo_preds = engine.classify_text(repo_texts)
    repo_ms = round((time.perf_counter() - t_repo) * 1000, 1)

    by_ext: dict[str, dict[str, Any]] = {}
    for ext in sorted({e for e, _ in repo_files}):
        sub = [(p.name, r) for (e, p), r in zip(repo_files, repo_preds) if e == ext]
        by_ext[ext] = {
            "n": len(sub),
            "lid_counts": dict(Counter(r.label for _, r in sub)),
            "role_counts": dict(Counter(r.content_role for _, r in sub)),
            "sample_mismatches": [
                {"file": fn, "lid": r.label, "role": r.content_role}
                for fn, r in sub
                if (ext == ".py" and r.label != "code")
                or (ext == ".md" and r.label != "en")
                or (ext in (".json", ".toml") and r.label != "code")
            ][:5],
        }
    print(f"  Repo scan ({len(repo_files)} files in {repo_ms} ms): { {e: v['lid_counts'] for e, v in by_ext.items()} }", flush=True)

    return {
        "bilingual": {
            "n": len(bi_cases),
            "both_detected": both_detected_hits,
            "exact_set": exact_set_hits,
            "pure_en_false_pass": pure_en_fp,
            "rows": bi_rows,
        },
        "mixed_code_prose": mixed_out,
        "prefix_and_parity": {
            "n": len(raw_20),
            "adv_prefix_label_match": adv_label_matches,
            "midpass_parity_match": parity_matches,
            "max_prob_delta": round(max_delta, 6),
        },
        "repo_scan": {
            "n_files": len(repo_files),
            "elapsed_ms": repo_ms,
            "by_extension": by_ext,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(OUT_JSON))
    args = parser.parse_args()

    t0 = time.perf_counter()
    mx.reset_peak_memory()
    lid_sha = sha256_file(DEFAULT_TEXT_LID_PROBE_PATH)
    role_sha = sha256_file(DEFAULT_TEXT_ROLE_PROBE_PATH)
    model_path = resolve_local_model_path("mlx-community/embeddinggemma-2-8bit")

    engine = EmbeddingEngine()
    try:
        suite_a = run_suite_a(engine)
        suite_b = run_suite_b(engine)
        suite_c = run_suite_c(engine)
        suite_d = run_suite_d(engine)
        mem = engine.memory_stats()
    finally:
        engine.unload()

    report = {
        "model_id": engine.model_id,
        "model_revision": model_path.name,
        "lid_probe_sha256": lid_sha,
        "role_probe_sha256": role_sha,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "mlx_peak_mb": mem["mlx_peak_mb"],
        "suite_a": suite_a,
        "suite_b": suite_b,
        "suite_c": suite_c,
        "suite_d": suite_d,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} | elapsed={report['elapsed_seconds']}s | peak={report['mlx_peak_mb']} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
