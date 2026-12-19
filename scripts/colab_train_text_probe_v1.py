"""Train the release-grade v1 20-class text LID & 7-class content-role probes on Google EmbeddingGemma 2.

Taps `language_model.layers[2]` (`L02`, 512-d) with `body_mean_l2` pooling (excluding `<bos>`,
`<eos>`, `<pad>`, and any `task:` / `title:` prefix tokens), matching the layer/pooling sweep
where `L02` achieved ~98.1–99.7% LID accuracy (vs 86.3% on final `text_embeds`) and 10.7x faster
standalone early-exit inference (~158 MB RAM in 8-bit MLX).

Supports both:
- `--backend mlx`: native Apple Silicon (`mlx-community/embeddinggemma-2-8bit`, zero quantization drift)
- `--backend torch`: Google Colab / CUDA (`google/embeddinggemma-2`, standalone)

Usage:
  uv run python scripts/colab_train_text_probe_v1.py --smoke-preflight
  uv run python scripts/colab_train_text_probe_v1.py --backend mlx
"""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import argparse
import csv
import gc
import hashlib
import json
import random
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import huggingface_hub.utils._auth as _hf_auth
import numpy as np
import requests
import scipy.optimize
from datasets import load_dataset
from huggingface_hub import hf_hub_download

_hf_auth.get_token = lambda *a, **kw: None

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

RNG = np.random.default_rng(20261201)

LID_CLASSES = (
    "en", "pt", "es", "fr", "de", "it", "nl", "pl", "ru", "uk", "tr", "ar",
    "hi", "zh", "ja", "ko", "vi", "other_lang", "code", "noise",
)
ROLE_CLASSES = (
    "prose", "source_code", "config", "markup", "logs", "tabular", "noise",
)
LID_TO_ID = {c: i for i, c in enumerate(LID_CLASSES)}
ROLE_TO_ID = {c: i for i, c in enumerate(ROLE_CLASSES)}

TARGET_17: list[tuple[str, str, str, str | None]] = [
    ("en", "eng_Latn", "en_us", "en"),
    ("pt", "por_Latn", "pt_br", "pt"),
    ("es", "spa_Latn", "es_419", "es"),
    ("fr", "fra_Latn", "fr_fr", "fr"),
    ("de", "deu_Latn", "de_de", "de"),
    ("it", "ita_Latn", "it_it", "it"),
    ("nl", "nld_Latn", "nl_nl", "nl"),
    ("pl", "pol_Latn", "pl_pl", "pl"),
    ("ru", "rus_Cyrl", "ru_ru", "ru"),
    ("uk", "ukr_Cyrl", "uk_ua", None),
    ("tr", "tur_Latn", "tr_tr", "tr"),
    ("ar", "arb_Arab", "ar_eg", "ar"),
    ("hi", "hin_Deva", "hi_in", "hi"),
    ("zh", "zho_Hans", "cmn_hans_cn", "zh"),
    ("ja", "jpn_Jpan", "ja_jp", "ja"),
    ("ko", "kor_Hang", "ko_kr", None),
    ("vi", "vie_Latn", "vi_vn", "vi"),
]

# Diverse open-set languages for training/val; 8 languages below stay 100% unseen OOD test.
# Exclude Galician (`glg_Latn`/`gl_es`) and Azerbaijani (`az_az`) from `other_lang` training:
# Galician-Portuguese collides with European Portuguese (`pt-PT`), and Azerbaijani is an Oghuz Turkic
# sister language of Turkish (`tr`) that pulls short Turkish phrases into `other_lang`
# (same rationale as excluding `yue_Hant` for `zh`).
OTHER_SIB = [
    "swe_Latn", "fin_Latn", "ces_Latn", "ell_Grek", "heb_Hebr", "ind_Latn",
    "tha_Thai", "ben_Beng", "pes_Arab", "swh_Latn", "tam_Taml", "tgl_Latn",
    "afr_Latn", "amh_Ethi", "bel_Cyrl", "eus_Latn", "guj_Gujr",
    "hau_Latn", "hye_Armn", "isl_Latn", "kat_Geor", "kaz_Cyrl", "khm_Khmr",
    "lit_Latn", "lvs_Latn", "mal_Mlym", "mar_Deva", "zsm_Latn", "pan_Guru",
    "slv_Latn", "srp_Cyrl", "tel_Telu", "urd_Arab",
]
OTHER_FLEURS = [
    "sv_se", "fi_fi", "cs_cz", "el_gr", "he_il", "id_id", "th_th", "bn_in",
    "fa_ir", "sw_ke", "ta_in", "fil_ph", "af_za", "am_et", "be_by",
    "gu_in", "ha_ng", "hy_am", "is_is", "ka_ge", "kk_kz", "km_kh",
    "lt_lt", "lv_lv", "ml_in", "mr_in", "ms_my", "ne_np", "pa_in", "sl_si",
    "sr_rs", "te_in", "ur_pk", "uz_uz",
]
UNSEEN_SIB = [
    "hun_Latn", "ron_Latn", "dan_Latn", "bul_Cyrl",
    "cat_Latn", "nob_Latn", "slk_Latn", "hrv_Latn",
]
UNSEEN_FLEURS = ["hu_hu", "ro_ro", "da_dk", "bg_bg", "ca_es", "nb_no", "sk_sk", "hr_hr"]

PERMISSIVE_LICENSES = {
    "mit", "bsd-2-clause", "bsd-3-clause", "apache-2.0", "isc", "unlicense", "cc0-1.0",
}
TAP_LAYER = 2
HIDDEN_DIM = 512
WINDOW_TOKENS = 64
HOP_TOKENS = 32
SINGLE_WINDOW_MAX = 80
C_GRID = [0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0]

_PREFIX_RE = re.compile(r"^\s*(?:task: [^\n|]{1,64} \| query: |title: [^\n|]{0,256} \| text: )")


def split_task_prefix(text: str) -> tuple[str, str]:
    m = _PREFIX_RE.match(text)
    if not m:
        return "", text
    return text[: m.end()], text[m.end() :]


def prefix_token_count(tokenizer: Any, prefix: str) -> int:
    if not prefix:
        return 0
    ids = tokenizer(prefix.rstrip(), add_special_tokens=True)["input_ids"]
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is not None and ids and ids[-1] == eos_id:
        return max(0, len(ids) - 1)
    return len(ids)


def stable_hash_int(key: str) -> int:
    return int(hashlib.blake2b(key.encode("utf-8"), digest_size=4).hexdigest(), 16)


def split_bucket(key: str) -> str:
    h = stable_hash_int(key) % 100
    if h < 65:
        return "train"
    if h < 82:
        return "val"
    return "test"


def read_sib200(lang_folder: str, split: str) -> list[dict[str, str]]:
    p = hf_hub_download("Davlan/sib200", f"data/{lang_folder}/{split}.tsv", repo_type="dataset")
    with open(p, encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    rows.sort(key=lambda r: hashlib.blake2b(r["index_id"].encode(), digest_size=4).hexdigest())
    return rows


def read_fleurs_tsv(lang_folder: str, split: str) -> list[tuple[str, str, str]]:
    p = hf_hub_download("google/fleurs", f"data/{lang_folder}/{split}.tsv", repo_type="dataset")
    out: list[tuple[str, str, str]] = []
    with open(p, encoding="utf-8", errors="replace") as f:
        for line in f:
            row = line.rstrip("\r\n").split("\t")
            if len(row) >= 4 and row[2].strip():
                out.append((row[0], row[2].strip(), row[3].strip()))
    return out


def read_ud_pt_bosque_cp(split: str) -> list[tuple[str, str]]:
    """Read European Portuguese (`CP` CETEMPúblico) sentences from `commul/universal_dependencies`."""
    import pyarrow.parquet as pq

    p = hf_hub_download("commul/universal_dependencies", f"parquet/pt_bosque/{split}.parquet", repo_type="dataset")
    tbl = pq.read_table(p, columns=["sent_id", "text"])
    rows: list[tuple[str, str]] = []
    for sid, txt in zip(tbl.column("sent_id").to_pylist(), tbl.column("text").to_pylist()):
        sid_s = str(sid or "").strip()
        txt_s = str(txt or "").strip()
        if sid_s.startswith("CP") and 15 <= len(txt_s) <= 160:
            rows.append((sid_s, txt_s))
    rows.sort(key=lambda r: hashlib.blake2b(r[0].encode("utf-8"), digest_size=4).hexdigest())
    return rows


def stream_commitpackft(lang: str, limit: int) -> list[dict[str, str]]:
    url = f"https://huggingface.co/datasets/bigcode/commitpackft/resolve/main/data/{lang}/data.jsonl"
    rows: list[dict[str, str]] = []
    with requests.get(url, stream=True, timeout=45) as r:
        r.raise_for_status()
        for line in r.iter_lines(decode_unicode=True):
            if not line:
                continue
            obj = json.loads(line)
            lic = str(obj.get("license", "")).lower().strip()
            if lic and lic not in PERMISSIVE_LICENSES:
                continue
            txt = (obj.get("new_contents") or "").strip()
            if len(txt) < 40:
                continue
            repo = str(obj.get("repos") or obj.get("commit") or f"{lang}_{len(rows)}")
            rows.append({"text": txt[:2400], "repo": repo, "lang": lang})
            if len(rows) >= limit:
                break
    return rows


def extract_short_code_snippets(text: str, lang: str, max_snippets: int = 2) -> list[str]:
    """Extract clean comment-free 1-4 line code statements/signatures."""
    lines = text.splitlines()
    clean: list[str] = []
    in_block = False
    for raw in lines:
        s = raw.strip()
        if not s:
            continue
        if s.startswith(('"""', "'''")):
            if s.count('"""') == 1 or s.count("'''") == 1:
                in_block = not in_block
            continue
        if in_block:
            continue
        if s.startswith(("/*", "<!--")):
            if not (s.endswith("*/") or s.endswith("-->")):
                in_block = True
            continue
        if s.endswith(("*/", "-->")):
            in_block = False
            continue
        if s.startswith(("#", "//", "--", "*", "import ", "from ", "package ", "using ")):
            # Allow `#include` in C
            if not s.startswith("#include"):
                continue
        if len(s) < 6 or s in ("{", "}", ");", "];"):
            continue
        clean.append(raw.rstrip())

    snippets: list[str] = []
    if len(clean) >= 2:
        snippets.append("\n".join(clean[:3]))
    if len(clean) >= 6:
        mid = len(clean) // 2
        snippets.append("\n".join(clean[mid : mid + 2]))
    return [sn for sn in snippets[:max_snippets] if 16 <= len(sn.strip()) <= 320]


def make_synthetic_non_prose(split: str, n_per_kind: int) -> list[dict[str, str]]:
    seed_off = {"train": 101, "val": 202, "test": 303}[split]
    r = random.Random(20261201 + seed_off)
    out: list[dict[str, str]] = []
    chars_hex = "0123456789abcdef"
    chars_b64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
    levels = ["INFO", "WARN", "ERROR", "DEBUG", "FATAL"]
    mods = ["auth.jwt", "db.pool", "mlx.metal", "http.router", "worker.queue", "grpc.tls", "fs.watch"]
    methods = ["GET", "POST", "PUT", "DELETE"]
    paths = ["/v1/embeddings", "/v1/text/probe", "/healthz", "/api/items/42", "/oauth/token"]

    for i in range(n_per_kind):
        # 1. Logs / stack traces / HTTP access logs
        ts = f"2026-{r.randint(1,12):02d}-{r.randint(1,28):02d}T{r.randint(0,23):02d}:{r.randint(0,59):02d}:{r.randint(0,59):02d}.{r.randint(100,999)}Z"
        kind_l = i % 3
        if kind_l == 0:
            lines = [
                f"{ts} {r.choice(levels)} [{r.choice(mods)}] req={''.join(r.choice(chars_hex) for _ in range(12))} status={r.choice([200,401,404,500,503])} dt_ms={r.uniform(0.8,950.0):.2f}",
                f"{ts} {r.choice(levels)} [{r.choice(mods)}] retry={r.randint(1,5)} err=Timeout(10.{r.randint(0,255)}.{r.randint(0,255)}.{r.randint(1,254)}:{r.randint(3000,9000)})",
            ]
        elif kind_l == 1:
            lines = [
                f'Traceback (most recent call last):',
                f'  File "/app/src/{r.choice(["engine","store","server","cli"])}.py", line {r.randint(10,500)}, in run_batch',
                f'    raise RuntimeError("broken pipe fd={r.randint(3,99)}")',
            ]
        else:
            lines = [
                f'127.0.0.1 - - [{r.randint(10,28)}/Nov/2026:{r.randint(10,23)}:14:05 +0000] "{r.choice(methods)} {r.choice(paths)} HTTP/1.1" {r.choice([200,201,400,429,502])} {r.randint(120,9800)}',
                f'10.0.0.{r.randint(2,90)} - - [{r.randint(10,28)}/Nov/2026:{r.randint(10,23)}:14:06 +0000] "{r.choice(methods)} {r.choice(paths)} HTTP/1.1" {r.choice([200,404,500])} {r.randint(60,4200)}',
            ]
        out.append({"text": "\n".join(lines), "lid": "noise", "role": "logs", "group": f"syn_log_{split}_{i}"})

        # 2. Tabular CSV / TSV / numeric pipe tables
        sep = "\t" if i % 3 == 0 else ("," if i % 3 == 1 else " | ")
        hdr = sep.join(["row_id", "date", "val_x", "val_y", "pct", "tag"])
        body = [
            sep.join([
                str(r.randint(1000, 999999)),
                f"2026-{r.randint(1,12):02d}-{r.randint(1,28):02d}",
                f"{r.uniform(0, 1000):.4f}",
                f"{r.uniform(-99, 99):.3f}",
                f"{r.uniform(0, 100):.2f}%",
                f"g_{r.randint(1,32):02d}",
            ])
            for _ in range(r.randint(4, 9))
        ]
        out.append({"text": "\n".join([hdr, *body]), "lid": "noise", "role": "tabular", "group": f"syn_tab_{split}_{i}"})

        # 3. Noise: base64, JWT, SHA-256 hex, UUIDs, URLs, digits, symbols
        kind_n = i % 6
        if kind_n == 0:
            txt = "\n".join("".join(r.choice(chars_b64) for _ in range(r.randint(36, 76))) + "==" for _ in range(3))
        elif kind_n == 1:
            p1 = "".join(r.choice(chars_b64[:62] + "-_") for _ in range(28))
            p2 = "".join(r.choice(chars_b64[:62] + "-_") for _ in range(64))
            p3 = "".join(r.choice(chars_b64[:62] + "-_") for _ in range(43))
            txt = f"{p1}.{p2}.{p3}"
        elif kind_n == 2:
            txt = "\n".join("".join(r.choice(chars_hex) for _ in range(64)) for _ in range(2))
        elif kind_n == 3:
            txt = " ".join(
                f"{''.join(r.choice(chars_hex) for _ in range(8))}-{''.join(r.choice(chars_hex) for _ in range(4))}-4{''.join(r.choice(chars_hex) for _ in range(3))}-a{''.join(r.choice(chars_hex) for _ in range(3))}-{''.join(r.choice(chars_hex) for _ in range(12))}"
                for _ in range(4)
            )
        elif kind_n == 4:
            txt = f"https://api.example.com/v2/items/{''.join(r.choice(chars_hex) for _ in range(16))}?token={''.join(r.choice(chars_hex) for _ in range(24))}&ref=12345"
        else:
            txt = " ".join(str(r.randint(100000, 99999999)) for _ in range(r.randint(4, 10)))
        out.append({"text": txt, "lid": "noise", "role": "noise", "group": f"syn_noi_{split}_{i}"})
    return out


def is_clean_english_markdown(text: str) -> bool:
    if len(text) < 100:
        return False
    ascii_alpha = sum(c.isascii() and c.isalpha() for c in text)
    if ascii_alpha / max(len(text), 1) < 0.45:
        return False
    low = text.lower()
    if any(tok in low for tok in ("the ", "and ", "for ", "with ", "this ")):
        return True
    return False


def build_dataset(smoke: bool = False) -> dict[str, list[dict[str, Any]]]:
    records: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    pap = load_dataset("papluca/language-identification")
    pap_by_split: dict[str, dict[str, list[str]]] = {s: defaultdict(list) for s in ("train", "validation", "test")}
    for s in ("train", "validation", "test"):
        for row in pap[s]:
            pap_by_split[s][row["labels"]].append(row["text"])

    sib_lim = {"train": 10, "val": 4, "test": 6} if smoke else {"train": 160, "val": 50, "test": 90}
    fl_lim = {"train": 8, "val": 4, "test": 6} if smoke else {"train": 110, "val": 35, "test": 60}
    pap_lim = {"train": 8, "val": 4, "test": 6} if smoke else {"train": 110, "val": 35, "test": 60}
    ud_pt_lim = {"train": 6, "val": 2, "test": 3} if smoke else {"train": 150, "val": 40, "test": 60}
    sib_sp = {"train": "train", "val": "dev", "test": "test"}
    pap_sp = {"train": "train", "val": "validation", "test": "test"}

    # 1. 17 named languages
    for code, sib_dir, fl_dir, pap_code in TARGET_17:
        for sp in ("train", "val", "test"):
            for r in read_sib200(sib_dir, sib_sp[sp])[: sib_lim[sp]]:
                records[sp].append({
                    "text": r["text"], "lid": code, "role": "prose",
                    "source": "sib200", "group": f"sib_{sp}_{r['index_id']}",
                })
            if code == "zh":
                for r in read_sib200("zho_Hant", sib_sp[sp])[: max(3, sib_lim[sp] // 3)]:
                    records[sp].append({
                        "text": r["text"], "lid": "zh", "role": "prose",
                        "source": "sib200_hant", "group": f"sibhant_{sp}_{r['index_id']}",
                    })
            if code == "pt":
                for sid, txt in read_ud_pt_bosque_cp(sib_sp[sp])[: ud_pt_lim[sp]]:
                    records[sp].append({
                        "text": txt, "lid": "pt", "role": "prose",
                        "source": "ud_pt_bosque_cp", "group": f"ud_pt_cp_{sp}_{sid.split('-')[0]}",
                    })
            for idx_f, (fid, raw_t, norm_t) in enumerate(read_fleurs_tsv(fl_dir, sib_sp[sp])[: fl_lim[sp]]):
                txt = raw_t if (idx_f % 2 == 0 or not norm_t) else norm_t
                records[sp].append({
                    "text": txt, "lid": code, "role": "prose",
                    "source": "fleurs", "group": f"fl_{sp}_{fid}",
                })
            if pap_code and pap_code in pap_by_split[pap_sp[sp]]:
                pool = list(pap_by_split[pap_sp[sp]][pap_code])
                random.Random(f"pap_{sp}_{code}").shuffle(pool)
                for idx_p, txt in enumerate(pool[: pap_lim[sp]]):
                    records[sp].append({
                        "text": txt, "lid": code, "role": "prose",
                        "source": "papluca", "group": f"pap_{sp}_{code}_{idx_p}",
                    })

    # 2. Open-set `other_lang` (train/val vs strictly unseen OOD languages in test)
    sib_other_n = {"train": 2, "val": 1} if smoke else {"train": 24, "val": 8}
    fl_other_n = {"train": 2, "val": 1} if smoke else {"train": 16, "val": 6}
    for sib_dir in (OTHER_SIB[:6] if smoke else OTHER_SIB):
        for sp in ("train", "val"):
            n_take = 45 if (not smoke and sp == "train" and sib_dir == "afr_Latn") else sib_other_n[sp]
            for r in read_sib200(sib_dir, sib_sp[sp])[:n_take]:
                records[sp].append({
                    "text": r["text"], "lid": "other_lang", "role": "prose",
                    "source": f"sib200_other_{sib_dir}", "group": f"sib_oth_{sp}_{r['index_id']}",
                })
    for fl_dir in (OTHER_FLEURS[:6] if smoke else OTHER_FLEURS):
        for sp in ("train", "val"):
            n_take = 35 if (not smoke and sp == "train" and fl_dir == "af_za") else fl_other_n[sp]
            for idx_f, (fid, raw_t, norm_t) in enumerate(read_fleurs_tsv(fl_dir, sib_sp[sp])[:n_take]):
                records[sp].append({
                    "text": raw_t if idx_f % 2 == 0 else (norm_t or raw_t),
                    "lid": "other_lang", "role": "prose",
                    "source": f"fleurs_other_{fl_dir}", "group": f"fl_oth_{sp}_{fid}",
                })
    for pap_oth in ("el", "ur", "sw", "th"):
        for sp in ("train", "val"):
            pool = list(pap_by_split[pap_sp[sp]][pap_oth])
            random.Random(f"pap_{sp}_{pap_oth}").shuffle(pool)
            n_take = 4 if smoke else (45 if sp == "train" else 15)
            for idx_p, txt in enumerate(pool[:n_take]):
                records[sp].append({
                    "text": txt, "lid": "other_lang", "role": "prose",
                    "source": f"papluca_other_{pap_oth}", "group": f"pap_oth_{sp}_{pap_oth}_{idx_p}",
                })

    # Strictly unseen OOD `other_lang` test set
    unseen_n = 4 if smoke else 40
    for sib_dir in UNSEEN_SIB:
        for r in read_sib200(sib_dir, "test")[:unseen_n]:
            records["test"].append({
                "text": r["text"], "lid": "other_lang", "role": "prose",
                "source": f"unseen_sib_{sib_dir}", "group": f"unseen_sib_{r['index_id']}",
            })
    for fl_dir in UNSEEN_FLEURS:
        for idx_f, (fid, raw_t, _) in enumerate(read_fleurs_tsv(fl_dir, "test")[: (3 if smoke else 25)]):
            records["test"].append({
                "text": raw_t, "lid": "other_lang", "role": "prose",
                "source": f"unseen_fl_{fl_dir}", "group": f"unseen_fl_{fid}",
            })
    pool_bg = list(pap_by_split["test"]["bg"])
    random.Random("pap_unseen_bg").shuffle(pool_bg)
    for idx_p, txt in enumerate(pool_bg[: (4 if smoke else 50)]):
        records["test"].append({
            "text": txt, "lid": "other_lang", "role": "prose",
            "source": "unseen_pap_bg", "group": f"unseen_pap_bg_{idx_p}",
        })

    # 3. `bigcode/commitpackft` (permissive licenses only, repo-hash split)
    md_rows = stream_commitpackft("markdown", limit=40 if smoke else 360)
    md_kept = {"train": 0, "val": 0, "test": 0}
    md_lim = {"train": 6, "val": 2, "test": 3} if smoke else {"train": 140, "val": 40, "test": 50}
    for row in md_rows:
        if not is_clean_english_markdown(row["text"]):
            continue
        sp = split_bucket(row["repo"])
        if md_kept[sp] < md_lim[sp]:
            records[sp].append({
                "text": row["text"], "lid": "en", "role": "prose",
                "source": "commitpackft_markdown", "group": f"cp_md_{row['repo']}",
            })
            md_kept[sp] += 1

    role_specs = [
        ("source_code", ["python", "javascript", "typescript", "rust", "go", "c", "java", "sql", "shell"], 12 if smoke else 120),
        ("config", ["json", "yaml", "toml", "ini"], 12 if smoke else 150),
        ("markup", ["html", "css", "xml"], 12 if smoke else 160),
    ]
    for role_name, langs, per_lang in role_specs:
        for lg in langs:
            rows = stream_commitpackft(lg, limit=per_lang * 2)
            kept = {"train": 0, "val": 0, "test": 0}
            limits = {
                "train": max(2, int(per_lang * 0.55)),
                "val": max(1, int(per_lang * 0.20)),
                "test": max(1, int(per_lang * 0.25)),
            }
            for row in rows:
                sp = split_bucket(row["repo"])
                if kept[sp] >= limits[sp]:
                    continue
                grp = f"cp_{lg}_{row['repo']}"
                records[sp].append({
                    "text": row["text"], "lid": "code", "role": role_name,
                    "source": f"commitpackft_{lg}", "group": grp,
                })
                if role_name == "source_code":
                    for sn in extract_short_code_snippets(row["text"], lg, max_snippets=1 if sp != "train" else 2):
                        records[sp].append({
                            "text": sn, "lid": "code", "role": "source_code",
                            "source": f"commitpackft_{lg}_short", "group": grp,
                        })
                kept[sp] += 1

    # 4. Structured non-prose (logs, tabular, noise)
    n_syn = {"train": 6, "val": 3, "test": 4} if smoke else {"train": 160, "val": 55, "test": 75}
    for sp in ("train", "val", "test"):
        for row in make_synthetic_non_prose(sp, n_per_kind=n_syn[sp]):
            records[sp].append({
                "text": row["text"], "lid": row["lid"], "role": row["role"],
                "source": f"synth_{row['role']}", "group": row["group"],
            })

    # 5. Train-only augmentations (sharing group_id so CV never leaks!)
    if not smoke:
        rng_aug = random.Random(20261202)
        aug_rows: list[dict[str, Any]] = []
        adv_titles = ["main.py", "notas_2026.md", "config.json", "README.md", "server.log", "data.csv"]
        diacritic_lids = {"pt", "es", "fr", "de", "it", "pl", "tr", "vi", "other_lang"}
        ocr_subs = {"o": "0", "O": "0", "l": "1", "I": "1", "a": "e", "e": "a", "s": "5"}

        def _strip_diacritics(s: str) -> str:
            return "".join(ch for ch in unicodedata.normalize("NFD", s) if unicodedata.category(ch) != "Mn")

        def _inject_ocr(s: str, rate: float = 0.05) -> str:
            buf: list[str] = []
            for ch in s:
                if ch.isalpha() and rng_aug.random() < rate:
                    act = rng_aug.random()
                    if act < 0.45 and ch in ocr_subs:
                        buf.append(ocr_subs[ch])
                    elif act < 0.70 and len(s) > 16:
                        pass
                    elif act < 0.88:
                        buf.append(ch + ch)
                    else:
                        buf.append(" " if ch != " " else "")
                else:
                    buf.append(ch)
            out_s = "".join(buf).strip()
            return out_s if len(out_s) >= 6 else s

        for r in records["train"]:
            # Short prose crops (~14%)
            if r["role"] == "prose" and len(r["text"]) > 55 and rng_aug.random() < 0.14:
                cut = r["text"][: rng_aug.randint(22, 52)]
                if " " in cut and len(cut) > 16:
                    cut = cut.rsplit(" ", 1)[0]
                if len(cut.strip()) >= 12:
                    aug_rows.append({**r, "text": cut.strip(), "source": f"{r['source']}_shortaug"})
            # Markdown header/bullet formatting augmentation on non-EN prose (~6%)
            elif r["role"] == "prose" and r["lid"] not in ("en", "other_lang") and rng_aug.random() < 0.06:
                md_txt = f"## Nota\n\n- {r['text']}"
                aug_rows.append({**r, "text": md_txt, "source": f"{r['source']}_mdaug"})
            # ALL CAPS prose (~8%)
            if r["role"] == "prose" and r["text"] != r["text"].upper() and rng_aug.random() < 0.08:
                aug_rows.append({**r, "text": r["text"].upper(), "source": f"{r['source']}_capsaug"})
            # Diacritic-stripped Latin prose (20% for pt/es boundary, ~10% otherwise)
            diac_prob = 0.20 if r["lid"] in ("pt", "es") else 0.10
            if r["role"] == "prose" and r["lid"] in diacritic_lids and rng_aug.random() < diac_prob:
                stripped = _strip_diacritics(r["text"])
                if stripped != r["text"]:
                    aug_rows.append({**r, "text": stripped, "source": f"{r['source']}_nodiacaug"})
            # Paired short + diacritic-stripped crop augmentation for pt/es
            if r["role"] == "prose" and r["lid"] in ("pt", "es") and len(r["text"]) > 40 and rng_aug.random() < 0.12:
                cut = r["text"][: rng_aug.randint(18, 48)]
                if " " in cut and len(cut) > 14:
                    cut = cut.rsplit(" ", 1)[0]
                stripped = _strip_diacritics(cut.strip())
                if len(stripped) >= 12:
                    aug_rows.append({**r, "text": stripped, "source": f"{r['source']}_shortnodiacaug"})
            # Light OCR / typo noise (~6%)
            if r["role"] == "prose" and len(r["text"]) >= 20 and rng_aug.random() < 0.06:
                noisy = _inject_ocr(r["text"], rate=0.05)
                if noisy != r["text"]:
                    aug_rows.append({**r, "text": noisy, "source": f"{r['source']}_ocraug"})
            # Adversarial task/title prefixes (~14%, masked at pooling via split_task_prefix!)
            if rng_aug.random() < 0.14:
                if rng_aug.random() < 0.65:
                    tname = rng_aug.choice(adv_titles)
                    pref_txt = f"title: {tname} | text: {r['text']}"
                else:
                    pref_txt = f"task: search result | query: {r['text']}"
                aug_rows.append({**r, "text": pref_txt, "source": f"{r['source']}_prefaug"})
        records["train"].extend(aug_rows)

    return records


def extract_l02_mlx(texts: list[str], *, batch_size: int = 16) -> np.ndarray:
    """Extract L02 body_mean_l2 features natively on Apple Silicon 8-bit MLX."""
    import mlx.core as mx
    from mlx_vlm.embedding_loader import load_embedding_model
    from mlx_vlm.utils import load_config
    from transformers import AutoTokenizer
    from evsearch.engine import resolve_local_model_path

    texts = [unicodedata.normalize("NFC", t) for t in texts]

    path = resolve_local_model_path("mlx-community/embeddinggemma-2-8bit")
    cfg = load_config(path)
    cfg["vision_config"] = None
    cfg["audio_config"] = None
    model = load_embedding_model(path, config=cfg, lazy=True)
    lm = model.language_model
    lm.layers = lm.layers[: TAP_LAYER + 1]
    lm.norm = None
    lm.embedding_projection = None
    mx.eval(lm.parameters())
    tok = AutoTokenizer.from_pretrained(path)

    hidden_scale = float(lm.config.hidden_size) ** 0.5
    bos_id = getattr(tok, "bos_token_id", None)
    eos_id = getattr(tok, "eos_token_id", None)
    pad_id = lm.config.pad_token_id

    pref_lens = [prefix_token_count(tok, split_task_prefix(t)[0]) for t in texts]
    lengths = [len(tok.encode(t, truncation=True, max_length=512)) for t in texts]
    order = sorted(range(len(texts)), key=lambda i: lengths[i])

    out = np.empty((len(texts), HIDDEN_DIM), dtype=np.float32)
    for start in range(0, len(order), batch_size):
        idxs = order[start : start + batch_size]
        chunk = [texts[i] for i in idxs]
        enc = tok(chunk, padding=True, truncation=True, max_length=512, return_tensors="np")
        ids_np = enc["input_ids"]
        attn_np = enc["attention_mask"]

        body_np = attn_np.astype(bool, copy=True)
        if pad_id is not None:
            body_np &= ids_np != pad_id
        if bos_id is not None:
            body_np &= ids_np != bos_id
        if eos_id is not None:
            body_np &= ids_np != eos_id
        for bi, orig_i in enumerate(idxs):
            pl = pref_lens[orig_i]
            if pl > 0:
                body_np[bi, : min(pl, ids_np.shape[1])] = False
            if not body_np[bi].any():
                body_np[bi] = attn_np[bi].astype(bool)

        ids = mx.array(ids_np)
        attn = mx.array(attn_np)
        body_mx = mx.array(body_np.astype(np.float32))[..., None]
        cnt_mx = mx.maximum(body_mx.sum(axis=1), 1.0)

        emb = lm.embed_tokens(ids) * hidden_scale
        ple = lm.ple(emb) if lm.ple is not None else None
        L = emb.shape[1]
        full_mask = attn[:, None, None, :].astype(mx.bool_)
        pos = mx.arange(L)
        sliding_mask = full_mask & (mx.abs(pos[:, None] - pos[None, :]) <= lm.config.sliding_window)
        h = emb
        for li in range(TAP_LAYER + 1):
            m = sliding_mask if lm.config.layer_types[li] == "sliding_attention" else full_mask
            h = lm.layers[li](h, m, pos[None], None if ple is None else ple[:, :, li])

        mean = (h.astype(mx.float32) * body_mx).sum(axis=1) / cnt_mx
        mean_l2 = mean / mx.maximum(mx.linalg.norm(mean, axis=-1, keepdims=True), 1e-12)
        mx.eval(mean_l2)
        out[idxs] = np.asarray(mean_l2, dtype=np.float32)
        mx.clear_cache()
        if (start // batch_size) % 80 == 0:
            print(f"  [mlx] extracted {min(start + batch_size, len(order))}/{len(order)}", flush=True)

    del model, lm
    gc.collect()
    mx.clear_cache()
    return out


def extract_l02_torch(texts: list[str], *, batch_size: int = 32) -> np.ndarray:
    """Extract L02 body_mean_l2 features on PyTorch CUDA/CPU (Colab path)."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    texts = [unicodedata.normalize("NFC", t) for t in texts]

    model_id = "google/embeddinggemma-2"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id, torch_dtype=dtype).to(device).eval()

    bos_id = getattr(tok, "bos_token_id", None)
    eos_id = getattr(tok, "eos_token_id", None)
    pad_id = getattr(tok, "pad_token_id", None)
    pref_lens = [prefix_token_count(tok, split_task_prefix(t)[0]) for t in texts]
    lengths = [len(tok.encode(t, truncation=True, max_length=512)) for t in texts]
    order = sorted(range(len(texts)), key=lambda i: lengths[i])

    captured: list[torch.Tensor] = []

    def _hook(_mod: Any, _inp: Any, outp: Any) -> None:
        h = outp[0] if isinstance(outp, tuple) else outp
        captured.append(h.detach())

    # Locate layer 2 cleanly across Gemma2/EmbeddingGemma2 layouts
    lm = getattr(model, "language_model", model)
    handle = lm.layers[TAP_LAYER].register_forward_hook(_hook)
    out = np.empty((len(texts), HIDDEN_DIM), dtype=np.float32)
    try:
        with torch.no_grad():
            for start in range(0, len(order), batch_size):
                idxs = order[start : start + batch_size]
                chunk = [texts[i] for i in idxs]
                enc = tok(chunk, padding=True, truncation=True, max_length=512, return_tensors="pt")
                ids_np = enc["input_ids"].numpy()
                attn_np = enc["attention_mask"].numpy()
                body_np = attn_np.astype(bool, copy=True)
                if pad_id is not None:
                    body_np &= ids_np != pad_id
                if bos_id is not None:
                    body_np &= ids_np != bos_id
                if eos_id is not None:
                    body_np &= ids_np != eos_id
                for bi, orig_i in enumerate(idxs):
                    pl = pref_lens[orig_i]
                    if pl > 0:
                        body_np[bi, : min(pl, ids_np.shape[1])] = False
                    if not body_np[bi].any():
                        body_np[bi] = attn_np[bi].astype(bool)

                captured.clear()
                model(
                    input_ids=enc["input_ids"].to(device),
                    attention_mask=enc["attention_mask"].to(device),
                )
                h2 = captured[0].float()
                b_t = torch.from_numpy(body_np.astype(np.float32)).to(device).unsqueeze(-1)
                mean = (h2 * b_t).sum(dim=1) / b_t.sum(dim=1).clamp_min(1.0)
                mean_l2 = mean / mean.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                out[idxs] = mean_l2.cpu().numpy()
                if (start // batch_size) % 40 == 0:
                    print(f"  [torch] extracted {min(start + batch_size, len(order))}/{len(order)}", flush=True)
    finally:
        handle.remove()
    return out


def compute_balanced_weights(y: np.ndarray, n_classes: int) -> np.ndarray:
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    med = float(np.median(counts[counts > 0]))
    per_cls = np.where(counts > 0, med / np.maximum(counts, 1.0), 0.0)
    w = per_cls[y]
    return w / np.mean(w)


def fit_weighted_logreg(
    X_s: np.ndarray,
    y: np.ndarray,
    sw: np.ndarray,
    n_classes: int,
    C: float,
) -> tuple[np.ndarray, np.ndarray]:
    N, D = X_s.shape
    Y = np.eye(n_classes, dtype=np.float64)[y]
    sw_col = (sw / np.sum(sw))[:, None]
    reg = 1.0 / (C * N)

    def loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        W = params[: n_classes * D].reshape(n_classes, D)
        b = params[n_classes * D :]
        logits = X_s @ W.T + b
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        nll = -np.sum(sw_col * Y * np.log(np.maximum(probs, 1e-12)))
        loss = nll + 0.5 * reg * np.sum(W * W)
        diff = sw_col * (probs - Y)
        gW = diff.T @ X_s + reg * W
        gb = diff.sum(axis=0)
        return float(loss), np.concatenate([gW.ravel(), gb])

    x0 = np.zeros(n_classes * D + n_classes, dtype=np.float64)
    res = scipy.optimize.minimize(
        loss_and_grad, x0, jac=True, method="L-BFGS-B", options={"maxiter": 300, "ftol": 1e-10}
    )
    W = res.x[: n_classes * D].reshape(n_classes, D)
    b = res.x[n_classes * D :]
    return W, b


def stratified_group_folds(y: np.ndarray, groups: list[str], n_splits: int = 5) -> list[np.ndarray]:
    grp_to_idxs: dict[str, list[int]] = defaultdict(list)
    for i, g in enumerate(groups):
        grp_to_idxs[g].append(i)
    grp_items = sorted(grp_to_idxs.items(), key=lambda kv: stable_hash_int(kv[0]))
    folds: list[list[int]] = [[] for _ in range(n_splits)]
    fold_cls = [Counter() for _ in range(n_splits)]
    for _, idxs in grp_items:
        cls_counts = Counter(int(y[i]) for i in idxs)
        best_f = min(
            range(n_splits),
            key=lambda f: (sum(fold_cls[f][c] for c in cls_counts), len(folds[f])),
        )
        folds[best_f].extend(idxs)
        fold_cls[best_f].update(cls_counts)
    return [np.array(sorted(f), dtype=np.int64) for f in folds]


def log_loss_np(y: np.ndarray, probs: np.ndarray, sw: np.ndarray) -> float:
    w = sw / np.sum(sw)
    p = np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0)
    return float(-np.sum(w * np.log(p)))


def macro_f1_np(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    f1s = []
    for c in range(n_classes):
        tp = float(((y_pred == c) & (y_true == c)).sum())
        fp = float(((y_pred == c) & (y_true != c)).sum())
        fn = float(((y_pred != c) & (y_true == c)).sum())
        if tp + fp + fn == 0:
            continue
        f1s.append((2.0 * tp) / max(2.0 * tp + fp + fn, 1e-12))
    return float(np.mean(f1s))


def per_class_report(y_true: np.ndarray, y_pred: np.ndarray, classes: tuple[str, ...]) -> dict[str, Any]:
    rep: dict[str, Any] = {}
    for c, name in enumerate(classes):
        tp = int(((y_pred == c) & (y_true == c)).sum())
        fp = int(((y_pred == c) & (y_true != c)).sum())
        fn = int(((y_pred != c) & (y_true == c)).sum())
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = (2 * prec * rec) / max(prec + rec, 1e-12)
        rep[name] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": int((y_true == c).sum()),
        }
    return rep


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    conf = probs.max(axis=1)
    acc = (probs.argmax(axis=1) == y_true).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b0, b1 in zip(bins[:-1], bins[1:]):
        m = (conf > b0) & (conf <= b1)
        if m.any():
            ece += float(m.mean() * abs(acc[m].mean() - conf[m].mean()))
    return float(ece)


def binary_pr_auc(y_bin: np.ndarray, scores: np.ndarray) -> float:
    order = np.argsort(-scores, kind="mergesort")
    y_sorted = y_bin[order]
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(1 - y_sorted)
    total_pos = max(int(y_bin.sum()), 1)
    prec = tp / np.maximum(tp + fp, 1)
    rec = tp / total_pos
    rec_prev = np.concatenate([[0.0], rec[:-1]])
    return float(np.sum((rec - rec_prev) * prec))


def pr98_threshold(y_bin: np.ndarray, scores: np.ndarray) -> float:
    order = np.argsort(-scores, kind="mergesort")
    y_s = y_bin[order]
    sc_s = scores[order]
    tp = np.cumsum(y_s)
    prec = tp / np.arange(1, len(y_s) + 1)
    valid = sc_s[prec >= 0.98]
    tau = float(valid.min()) if len(valid) else 0.80
    return float(np.clip(tau, 0.65, 0.95))


def train_and_export_head(
    *,
    name: str,
    probe_kind: str,
    classes: tuple[str, ...],
    X_dev: np.ndarray,
    y_dev: np.ndarray,
    groups_dev: list[str],
    X_te: np.ndarray,
    y_te: np.ndarray,
    test_recs: list[dict[str, Any]],
    X_te_short: np.ndarray | None,
    X_te_pref: np.ndarray | None,
    out_npz: Path,
    out_report: Path,
) -> dict[str, Any]:
    print(f"\n=== Training {name} ({len(classes)} classes, dev={len(y_dev)}, test={len(y_te)}) ===", flush=True)
    n_cls = len(classes)
    sw_dev = compute_balanced_weights(y_dev, n_cls)
    folds = stratified_group_folds(y_dev, groups_dev, n_splits=5)

    oof_logits_by_c: dict[float, np.ndarray] = {}
    for c_val in C_GRID:
        oof = np.zeros((len(y_dev), n_cls), dtype=np.float64)
        for va_idx in folds:
            tr_mask = np.ones(len(y_dev), dtype=bool)
            tr_mask[va_idx] = False
            X_tr = X_dev[tr_mask].astype(np.float64)
            X_va = X_dev[va_idx].astype(np.float64)
            mu = X_tr.mean(axis=0)
            sd = np.maximum(X_tr.std(axis=0), 1e-6)
            W, b = fit_weighted_logreg((X_tr - mu) / sd, y_dev[tr_mask], sw_dev[tr_mask], n_cls, c_val)
            oof[va_idx] = ((X_va - mu) / sd) @ W.T + b
        oof_logits_by_c[c_val] = oof

    best_c, best_ll, best_oof = C_GRID[0], float("inf"), oof_logits_by_c[C_GRID[0]]
    for c_val in C_GRID:
        lg = oof_logits_by_c[c_val]
        sh = lg - lg.max(axis=1, keepdims=True)
        pr = np.exp(sh) / np.exp(sh).sum(axis=1, keepdims=True)
        ll = log_loss_np(y_dev, pr, sw_dev)
        mf1 = macro_f1_np(y_dev, pr.argmax(axis=1), n_cls)
        print(f"  C={c_val:<5g} | group5_logloss={ll:.4f} | group5_macro_F1={mf1:.4f}", flush=True)
        if ll < best_ll:
            best_ll, best_c, best_oof = ll, c_val, lg

    def oof_nll(t_arr: np.ndarray) -> float:
        s = best_oof / float(t_arr[0])
        s -= s.max(axis=1, keepdims=True)
        p = np.exp(s)
        p /= p.sum(axis=1, keepdims=True)
        return log_loss_np(y_dev, p, sw_dev)

    temp = float(scipy.optimize.minimize(oof_nll, x0=[1.0], bounds=[(0.5, 5.0)], method="L-BFGS-B").x[0])
    oof_s = best_oof / temp
    oof_s -= oof_s.max(axis=1, keepdims=True)
    oof_probs = np.exp(oof_s) / np.exp(oof_s).sum(axis=1, keepdims=True)
    oof_pr98 = np.array([pr98_threshold((y_dev == i).astype(int), oof_probs[:, i]) for i in range(n_cls)], dtype=np.float32)
    class_thresholds = np.full(n_cls, 0.65, dtype=np.float32)

    X_d64 = X_dev.astype(np.float64)
    mu_full = X_d64.mean(axis=0)
    sd_full = np.maximum(X_d64.std(axis=0), 1e-6)
    W_final, b_final = fit_weighted_logreg((X_d64 - mu_full) / sd_full, y_dev, sw_dev, n_cls, best_c)
    W_eff = ((W_final / sd_full[None, :]) / temp).astype(np.float32)
    b_eff = ((b_final - (W_final / sd_full[None, :]) @ mu_full) / temp).astype(np.float32)

    def predict(X_in: np.ndarray) -> np.ndarray:
        lg = X_in.astype(np.float32) @ W_eff.T + b_eff
        lg -= lg.max(axis=1, keepdims=True)
        ex = np.exp(lg)
        return ex / ex.sum(axis=1, keepdims=True)

    p_te = predict(X_te)
    pred_te = p_te.argmax(axis=1)
    test_acc = float((pred_te == y_te).mean())
    test_mf1 = macro_f1_np(y_te, pred_te, n_cls)
    test_ece = compute_ece(p_te, y_te)
    boot_f1 = [
        macro_f1_np(y_te[bi], pred_te[bi], n_cls)
        for bi in (RNG.integers(0, len(y_te), size=len(y_te)) for _ in range(1000))
    ]

    domain_slices: dict[str, Any] = {}
    for src_name in sorted({r["source"] for r in test_recs}):
        m = np.array([r["source"] == src_name for r in test_recs])
        domain_slices[src_name] = {"n": int(m.sum()), "accuracy": round(float((pred_te[m] == y_te[m]).mean()), 4)}

    extra_evals: dict[str, Any] = {}
    if X_te_short is not None:
        ps = predict(X_te_short).argmax(axis=1)
        extra_evals["short_crop_acc"] = round(float((ps == y_te).mean()), 4)
        extra_evals["short_crop_macro_f1"] = round(macro_f1_np(y_te, ps, n_cls), 4)
    if X_te_pref is not None:
        pp = predict(X_te_pref).argmax(axis=1)
        extra_evals["adversarial_prefix_acc"] = round(float((pp == y_te).mean()), 4)
        extra_evals["adversarial_prefix_macro_f1"] = round(macro_f1_np(y_te, pp, n_cls), 4)

    if "en" in classes:
        en_idx = classes.index("en")
        extra_evals["test_en_pr_auc"] = round(binary_pr_auc((y_te == en_idx).astype(int), p_te[:, en_idx]), 4)

    unseen_m = np.array([r["source"].startswith("unseen_") for r in test_recs])
    if unseen_m.any():
        extra_evals["unseen_other_lang_n"] = int(unseen_m.sum())
        extra_evals["unseen_other_lang_acc"] = round(float((pred_te[unseen_m] == y_te[unseen_m]).mean()), 4)

    print(
        f"  [{name}] TestAcc={test_acc:.4f} MacroF1={test_mf1:.4f} "
        f"95%CI=[{np.percentile(boot_f1, 2.5):.4f}, {np.percentile(boot_f1, 97.5):.4f}] ECE={test_ece:.4f} "
        f"T={temp:.4f} extra={extra_evals}",
        flush=True,
    )

    report = {
        "format_version": "1",
        "probe_kind": probe_kind,
        "tap_point": f"layer_{TAP_LAYER:02d}",
        "tap_layer": TAP_LAYER,
        "pooling": "body_mean_l2",
        "feature_dim": HIDDEN_DIM,
        "window_tokens": WINDOW_TOKENS,
        "hop_tokens": HOP_TOKENS,
        "single_window_max": SINGLE_WINDOW_MAX,
        "classes": list(classes),
        "selected_C": best_c,
        "temperature": round(temp, 5),
        "threshold_policy": "uniform_calibrated_0.65",
        "class_thresholds": {c: round(float(class_thresholds[i]), 4) for i, c in enumerate(classes)},
        "oof_pr98_thresholds": {c: round(float(oof_pr98[i]), 4) for i, c in enumerate(classes)},
        "n_dev": int(len(y_dev)),
        "n_test": int(len(y_te)),
        "test_accuracy": round(test_acc, 4),
        "test_macro_f1": round(test_mf1, 4),
        "test_macro_f1_ci95": [
            round(float(np.percentile(boot_f1, 2.5)), 4),
            round(float(np.percentile(boot_f1, 97.5)), 4),
        ],
        "test_ece": round(test_ece, 4),
        "per_class_test": per_class_report(y_te, pred_te, classes),
        "domain_slices_test": domain_slices,
        **extra_evals,
    }

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    out_report.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        format_version=np.array("1"),
        probe_kind=np.array(probe_kind),
        tap_point=np.array(f"layer_{TAP_LAYER:02d}"),
        tap_layer=np.array(TAP_LAYER, dtype=np.int32),
        pooling=np.array("body_mean_l2"),
        window_tokens=np.array(WINDOW_TOKENS, dtype=np.int32),
        hop_tokens=np.array(HOP_TOKENS, dtype=np.int32),
        single_window_max=np.array(SINGLE_WINDOW_MAX, dtype=np.int32),
        classes=np.array(list(classes)),
        class_thresholds=class_thresholds,
        en_threshold=np.array(float(class_thresholds[0]), dtype=np.float32),
        W_eff=W_eff,
        b_eff=b_eff,
        metadata_json=np.array(json.dumps(report)),
    )
    out_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"  Saved {out_npz} ({out_npz.stat().st_size} bytes) & {out_report}", flush=True)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend",
        choices=["mlx", "torch"],
        default="mlx" if sys.platform == "darwin" else "torch",
    )
    parser.add_argument("--smoke-preflight", action="store_true")
    parser.add_argument("--preflight-json", default=None)
    parser.add_argument("--out-dir", default=str(SRC_DIR / "evsearch" / "assets"))
    parser.add_argument("--report-dir", default=str(ROOT / "reports"))
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    t0 = time.perf_counter()
    print(f"Building dataset (smoke={args.smoke_preflight})...", flush=True)
    records = build_dataset(smoke=args.smoke_preflight)

    split_lid_counts = {sp: dict(Counter(r["lid"] for r in records[sp])) for sp in ("train", "val", "test")}
    split_role_counts = {sp: dict(Counter(r["role"] for r in records[sp])) for sp in ("train", "val", "test")}
    for sp in ("train", "val", "test"):
        assert set(split_lid_counts[sp]) == set(LID_CLASSES), f"Missing LID classes in {sp}: {set(LID_CLASSES) - set(split_lid_counts[sp])}"
        assert set(split_role_counts[sp]) == set(ROLE_CLASSES), f"Missing role classes in {sp}: {set(ROLE_CLASSES) - set(split_role_counts[sp])}"
        print(f"  split={sp:5s} total={len(records[sp]):5d} lid_classes=20 role_classes=7", flush=True)

    if args.smoke_preflight:
        summary = {
            "smoke": True,
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
            "split_lid_counts": split_lid_counts,
            "split_role_counts": split_role_counts,
        }
        if args.preflight_json:
            Path(args.preflight_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("Smoke preflight PASSED.")
        return 0

    dev_recs = records["train"] + records["val"]
    test_recs = records["test"]

    # Build auxiliary stress copies of test split
    test_short_texts = []
    test_pref_texts = []
    adv_titles = ["main.py", "notas_2026.md", "config.json", "server.log"]
    for i, r in enumerate(test_recs):
        t = r["text"].strip()
        if r["role"] == "prose":
            cut = t[:34]
            if " " in cut and len(cut) > 16:
                cut = cut.rsplit(" ", 1)[0]
            test_short_texts.append(cut if len(cut) >= 10 else t[:30])
        else:
            test_short_texts.append(t[:48])
        if i % 3 == 0:
            test_pref_texts.append(f"task: search result | query: {r['text']}")
        else:
            test_pref_texts.append(f"title: {adv_titles[i % len(adv_titles)]} | text: {r['text']}")

    extractor = extract_l02_mlx if args.backend == "mlx" else extract_l02_torch
    print(f"\nExtracting L02 body_mean_l2 features via backend={args.backend}...", flush=True)
    X_dev = extractor([r["text"] for r in dev_recs], batch_size=args.batch_size)
    X_te = extractor([r["text"] for r in test_recs], batch_size=args.batch_size)
    X_te_short = extractor(test_short_texts, batch_size=args.batch_size)
    X_te_pref = extractor(test_pref_texts, batch_size=args.batch_size)

    y_lid_dev = np.array([LID_TO_ID[r["lid"]] for r in dev_recs], dtype=np.int64)
    y_lid_te = np.array([LID_TO_ID[r["lid"]] for r in test_recs], dtype=np.int64)
    y_role_dev = np.array([ROLE_TO_ID[r["role"]] for r in dev_recs], dtype=np.int64)
    y_role_te = np.array([ROLE_TO_ID[r["role"]] for r in test_recs], dtype=np.int64)
    groups_dev = [r["group"] for r in dev_recs]

    out_dir = Path(args.out_dir)
    rep_dir = Path(args.report_dir)

    train_and_export_head(
        name="text_lid_probe_v1",
        probe_kind="lid",
        classes=LID_CLASSES,
        X_dev=X_dev,
        y_dev=y_lid_dev,
        groups_dev=groups_dev,
        X_te=X_te,
        y_te=y_lid_te,
        test_recs=test_recs,
        X_te_short=X_te_short,
        X_te_pref=X_te_pref,
        out_npz=out_dir / "text_lid_probe_v1.npz",
        out_report=rep_dir / "text_lid_report_v1.json",
    )

    train_and_export_head(
        name="text_role_probe_v1",
        probe_kind="role",
        classes=ROLE_CLASSES,
        X_dev=X_dev,
        y_dev=y_role_dev,
        groups_dev=groups_dev,
        X_te=X_te,
        y_te=y_role_te,
        test_recs=test_recs,
        X_te_short=X_te_short,
        X_te_pref=X_te_pref,
        out_npz=out_dir / "text_role_probe_v1.npz",
        out_report=rep_dir / "text_role_report_v1.json",
    )
    print(f"\nAll done in {time.perf_counter() - t0:.1f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
