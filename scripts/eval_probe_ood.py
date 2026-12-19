"""Head-to-head out-of-distribution (OOD) voice evaluation on Apple Silicon MLX (v3 vs v2).

Evaluates three unseen OOD stress-test suites on frozen weights:
  Suite A: Heavy accents & spontaneous conversational speech (EDACC, Earnings-22, MLS)
  Suite B: Noisy, reverberant, & low-bitrate channel audio (URGENT-2024, AMI, Opus/8k/Reverb+Noise)
  Suite C: Minutes-long recordings comparing naive 30s truncation vs silence-trimmed chunking

Run:
  uv run --with pyarrow --with fsspec --with aiohttp --with requests --with soundfile --with scipy \
    python scripts/eval_probe_ood.py
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gc
import io
import json
import math
from pathlib import Path
import subprocess
import tempfile
import time
import urllib.request
from typing import Any

import fsspec
import mlx.core as mx
import numpy as np
import pyarrow.parquet as pq
from scipy.signal import resample_poly
import soundfile as sf

from evsearch.audio_probe import V2_PROBE_PATH, V3_PROBE_PATH
from evsearch.engine import AUDIO_SAMPLE_RATE, EmbeddingEngine, resolve_local_model_path
from eval_probe_multilingual_v2 import MODEL, MODEL_REV, SR, digest

SILENCE_4S = np.zeros(4 * SR, dtype=np.float32)


def hf_parquet_urls(dataset: str, config: str, split: str) -> list[str]:
    url = f"https://huggingface.co/api/datasets/{dataset}/parquet/{config}/{split}"
    with urllib.request.urlopen(url, timeout=20) as resp:
        return json.loads(resp.read())


def decode_audio_16k(audio_obj: dict[str, Any]) -> np.ndarray:
    raw = audio_obj.get("bytes")
    if raw is None:
        arr = np.asarray(audio_obj["array"], dtype=np.float32)
        sr = int(audio_obj["sampling_rate"])
    else:
        try:
            arr, sr = sf.read(io.BytesIO(raw), dtype="float32")
        except Exception:
            proc = subprocess.run(
                ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", "pipe:0", "-vn", "-ac", "1", "-ar", str(SR), "-f", "f32le", "pipe:1"],
                input=raw,
                capture_output=True,
                check=True,
                timeout=60,
            )
            return np.frombuffer(proc.stdout, dtype="<f4").copy()
    if arr.ndim > 1:
        arr = arr.mean(axis=-1)
    arr = np.asarray(arr, dtype=np.float32)
    if sr != SR and arr.size > 0:
        g = math.gcd(SR, sr)
        arr = resample_poly(arr, SR // g, sr // g).astype(np.float32, copy=False)
    return arr


def _eval_one(engine: EmbeddingEngine, wav: np.ndarray, probe_path: Path) -> dict[str, Any]:
    res = engine.classify_audio([wav], probe_path=probe_path)[0]
    return res.to_dict()


def _ffmpeg_transcode(wav: np.ndarray, args: list[str]) -> np.ndarray:
    proc = subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "pipe:0", *args],
        input=wav.astype("<f4", copy=False).tobytes(),
        capture_output=True,
        check=True,
        timeout=30,
    )
    if any(args[i : i + 2] == ["-f", "f32le"] for i in range(len(args) - 1)):
        return np.frombuffer(proc.stdout, dtype="<f4").copy()
    # Second pass decode for compressed bitstream
    dec = subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", "pipe:0", "-vn", "-ac", "1", "-ar", str(SR), "-f", "f32le", "pipe:1"],
        input=proc.stdout,
        capture_output=True,
        check=True,
        timeout=30,
    )
    return np.frombuffer(dec.stdout, dtype="<f4").copy()


def make_channel_variants(wav: np.ndarray, seed: int) -> dict[str, np.ndarray]:
    # 1. Clean 16 kHz PCM
    clean = wav.astype(np.float32, copy=False)
    # 2. WhatsApp-like 12 kbps Opus VoIP
    opus_12k = _ffmpeg_transcode(clean, ["-c:a", "libopus", "-b:a", "12k", "-vbr", "on", "-application", "voip", "-ar", "16000", "-f", "ogg", "pipe:1"])
    # 3. Narrowband 8 kHz phone channel + 8 kbps Opus
    phone_8k = _ffmpeg_transcode(clean, ["-af", "highpass=f=300,lowpass=f=3400", "-c:a", "libopus", "-b:a", "8k", "-vbr", "on", "-application", "voip", "-ar", "8000", "-f", "ogg", "pipe:1"])
    # 4. Echoey room + pink-ish noise at +3 dB SNR
    reverb = _ffmpeg_transcode(clean, ["-af", "aecho=0.8:0.75:45|90:0.45|0.25", "-f", "f32le", "-ar", "16000", "pipe:1"])
    rng = np.random.default_rng(seed)
    white = rng.standard_normal(len(reverb)).astype(np.float32)
    # 1-pole lowpass approximation to pink/colored room noise
    noise = np.empty_like(white)
    acc = np.float32(0.0)
    for i in range(len(white)):
        acc = np.float32(0.85) * acc + np.float32(0.15) * white[i]
        noise[i] = acc
    sig_rms = float(np.sqrt(np.mean(reverb * reverb)) + 1e-9)
    noise_rms = float(np.sqrt(np.mean(noise * noise)) + 1e-9)
    target_noise_rms = sig_rms / (10.0 ** (3.0 / 20.0))
    reverb_noisy = np.clip(reverb + noise * np.float32(target_noise_rms / noise_rms), -1.0, 1.0).astype(np.float32)
    return {
        "clean_ref": clean,
        "whatsapp_opus_12k": opus_12k,
        "phone_8k_narrowband": phone_8k,
        "reverb_noise_3dB": reverb_noisy,
    }


def fetch_edacc(fs: Any, target_n: int = 60) -> list[dict[str, Any]]:
    urls = hf_parquet_urls("edinburghcstr/edacc", "default", "test")
    selected: list[dict[str, Any]] = []
    seen_speakers: set[str] = set()
    by_accent: dict[str, int] = defaultdict(int)
    # Pass 1: diverse speakers/accents across shard row-group 0, then row-group 1
    for rg in (0, 1, 2):
        for sh_idx, sh_url in enumerate(urls):
            if len(selected) >= target_n:
                break
            with fs.open(sh_url, "rb") as fh:
                pf = pq.ParquetFile(fh)
                if rg >= pf.num_row_groups:
                    continue
                tbl = pf.read_row_group(rg, columns=["speaker", "accent", "l1", "audio"])
                for row in tbl.to_pylist():
                    spk = str(row.get("speaker") or f"{sh_idx}_{rg}")
                    acc = str(row.get("accent") or row.get("l1") or "unknown")
                    if spk in seen_speakers and by_accent[acc] >= 4:
                        continue
                    wav = decode_audio_16k(row["audio"])
                    if wav.size < int(0.8 * SR) or wav.size > 30 * SR:
                        continue
                    seen_speakers.add(spk)
                    by_accent[acc] += 1
                    selected.append({
                        "id": f"edacc_{sh_idx}_{rg}_{spk}_{len(selected)}",
                        "expected": "en",
                        "accent": acc,
                        "l1": str(row.get("l1") or "unknown"),
                        "seconds": round(len(wav) / SR, 2),
                        "wav": wav,
                    })
                    if len(selected) >= target_n:
                        break
        if len(selected) >= target_n:
            break
    print(f"  [edacc] loaded {len(selected)} clips across {len(by_accent)} accents", flush=True)
    return selected


def fetch_esb(fs: Any, config: str, expected: str, target_n: int, *, min_s: float = 2.0, strat_snr: bool = False) -> list[dict[str, Any]]:
    urls = hf_parquet_urls("hf-audio/esb-datasets-test-only-sorted", config, "test")
    cols = ["id", "audio_length_s", "audio"] + (["snr_db"] if strat_snr else [])
    buckets: dict[str, list[dict[str, Any]]] = {"lt5": [], "5_15": [], "ge15": []} if strat_snr else {"all": []}
    cap_per_bucket = target_n // 3 if strat_snr else target_n

    for rg in range(10):
        for sh_idx, sh_url in enumerate(urls):
            if all(len(v) >= cap_per_bucket for v in buckets.values()):
                break
            with fs.open(sh_url, "rb") as fh:
                pf = pq.ParquetFile(fh)
                if rg >= pf.num_row_groups:
                    continue
                tbl = pf.read_row_group(rg, columns=cols)
                for r_idx, row in enumerate(tbl.to_pylist()):
                    dur = float(row.get("audio_length_s") or 0.0)
                    if dur < min_s or dur > 30.0:
                        continue
                    bkey = "all"
                    snr_val = None
                    if strat_snr:
                        snr_val = row.get("snr_db")
                        if snr_val is None or not math.isfinite(float(snr_val)):
                            continue
                        snr_val = float(snr_val)
                        bkey = "lt5" if snr_val < 5.0 else ("5_15" if snr_val < 15.0 else "ge15")
                    if len(buckets[bkey]) >= cap_per_bucket:
                        continue
                    wav = decode_audio_16k(row["audio"])
                    if wav.size < int(min_s * SR) or wav.size > 30 * SR:
                        continue
                    item = {
                        "id": f"{config}_{row.get('id', f'{sh_idx}_{rg}_{r_idx}')}",
                        "expected": expected,
                        "seconds": round(len(wav) / SR, 2),
                        "wav": wav,
                    }
                    if strat_snr:
                        item["snr_db"] = round(snr_val, 2)
                        item["snr_bucket"] = bkey
                    buckets[bkey].append(item)
        if all(len(v) >= cap_per_bucket for v in buckets.values()):
            break
    out = [x for v in buckets.values() for x in v]
    print(f"  [{config}] loaded {len(out)} clips ({ {k: len(v) for k, v in buckets.items()} })", flush=True)
    return out


def fetch_mls_lang(fs: Any, config: str, expected: str, target_n: int = 24) -> list[dict[str, Any]]:
    urls = hf_parquet_urls("facebook/multilingual_librispeech", config, "test")
    selected: list[dict[str, Any]] = []
    seen_spk: dict[str, int] = defaultdict(int)
    sh_url = urls[0]
    with fs.open(sh_url, "rb") as fh:
        pf = pq.ParquetFile(fh)
        for rg in range(pf.num_row_groups):
            if len(selected) >= target_n:
                break
            tbl = pf.read_row_group(rg, columns=["id", "speaker_id", "audio_duration", "audio"])
            for row in tbl.to_pylist():
                spk = str(row.get("speaker_id") or "")
                if seen_spk[spk] >= 3:
                    continue
                dur = float(row.get("audio_duration") or 0.0)
                if dur < 4.0 or dur > 30.0:
                    continue
                wav = decode_audio_16k(row["audio"])
                seen_spk[spk] += 1
                selected.append({
                    "id": f"mls_{expected}_{row.get('id', len(selected))}",
                    "expected": expected,
                    "speaker_id": spk,
                    "seconds": round(len(wav) / SR, 2),
                    "wav": wav,
                })
                if len(selected) >= target_n:
                    break
    print(f"  [mls_{expected}] loaded {len(selected)} clips ({len(seen_spk)} speakers)", flush=True)
    return selected


def summarize_single_label(cases: list[dict[str, Any]], expected_key: str = "expected") -> dict[str, Any]:
    n = len(cases)
    if not n:
        return {"n": 0}
    ge2 = [c for c in cases if c["seconds"] >= 2.0]
    conf = [c for c in cases if c["probe"]["language_confident"]]
    conf_ok = sum(c["probe"]["primary_language"] == c[expected_key] for c in conf)
    primary_ok = sum(c["probe"]["primary_language"] == c[expected_key] for c in cases)
    ge2_ok = sum(c["probe"]["primary_language"] == c[expected_key] for c in ge2)
    ge2_conf = [c for c in ge2 if c["probe"]["language_confident"]]
    ge2_conf_ok = sum(c["probe"]["primary_language"] == c[expected_key] for c in ge2_conf)
    detected_recall = sum(c[expected_key] in c["probe"]["detected_languages"] for c in cases)
    label_dist = Counter(c["probe"]["label"] for c in cases)
    return {
        "n": n,
        "primary_acc": round(primary_ok / n, 4),
        "detected_recall": round(detected_recall / n, 4),
        "confident_n": len(conf),
        "confident_cov": round(len(conf) / n, 4),
        "confident_prec": round(conf_ok / len(conf), 4) if conf else None,
        "ge2s_n": len(ge2),
        "ge2s_primary_acc": round(ge2_ok / len(ge2), 4) if ge2 else None,
        "ge2s_confident_cov": round(len(ge2_conf) / len(ge2), 4) if ge2 else None,
        "ge2s_confident_prec": round(ge2_conf_ok / len(ge2_conf), 4) if ge2_conf else None,
        "top_labels": dict(label_dist.most_common(8)),
    }


def eval_probe_both(engine: EmbeddingEngine, items: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    results = {}
    for ver, ppath in [("v3", V3_PROBE_PATH), ("v2", V2_PROBE_PATH)]:
        out = []
        for it in items:
            pr = _eval_one(engine, it["wav"], ppath)
            rec = {k: v for k, v in it.items() if k != "wav"}
            rec["probe"] = pr
            out.append(rec)
        results[ver] = {"summary": summarize_single_label(out), "cases": out}
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("reports/evals/v3/audio_probe_v3_ood.json"))
    ap.add_argument("--tedlium-talks", type=int, default=5)
    args = ap.parse_args()

    snapshot = resolve_local_model_path(MODEL)
    if snapshot.name != MODEL_REV:
        raise RuntimeError(f"Unexpected MLX snapshot: {snapshot}")

    fs = fsspec.filesystem("https")
    t_start = time.perf_counter()
    engine = EmbeddingEngine(model_id=str(snapshot), probe_path=V3_PROBE_PATH)
    report: dict[str, Any] = {
        "model": MODEL,
        "model_revision": MODEL_REV,
        "v3_probe_sha256": digest(V3_PROBE_PATH.read_bytes()),
        "v2_probe_sha256": digest(V2_PROBE_PATH.read_bytes()),
        "script_sha256": digest(Path(__file__).read_bytes()),
    }

    try:
        # ------------------------------------------------------------------
        # Suite A: Heavy Accents & Spontaneous Speech + Cross-lingual MLS
        # ------------------------------------------------------------------
        print("\n[Suite A] Fetching EDACC, Earnings-22, and Multilingual LibriSpeech...", flush=True)
        edacc_items = fetch_edacc(fs, 60)
        earnings_items = fetch_esb(fs, "earnings22", "en", 40, min_s=2.0)
        mls_langs = [("portuguese", "pt"), ("spanish", "es"), ("french", "fr"), ("german", "de")]
        mls_by_lang = {code: fetch_mls_lang(fs, cfg, code, 24) for cfg, code in mls_langs}
        mls_eval_items = [it for code in ("pt", "es", "fr", "de") for it in mls_by_lang[code][:15]]

        print("[Suite A] Running v3 vs v2 on Apple Silicon MLX...", flush=True)
        edacc_res = eval_probe_both(engine, edacc_items)
        earnings_res = eval_probe_both(engine, earnings_items)
        mls_res = eval_probe_both(engine, mls_eval_items)

        # EDACC per-accent breakdown
        edacc_accents: dict[str, dict[str, Any]] = {}
        for ver in ("v3", "v2"):
            by_acc: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for c in edacc_res[ver]["cases"]:
                by_acc[c["accent"]].append(c)
            edacc_accents[ver] = {acc: summarize_single_label(cs) for acc, cs in sorted(by_acc.items())}

        # MLS per-language breakdown
        mls_per_lang: dict[str, dict[str, Any]] = {}
        for ver in ("v3", "v2"):
            mls_per_lang[ver] = {
                code: summarize_single_label([c for c in mls_res[ver]["cases"] if c["expected"] == code])
                for code in ("pt", "es", "fr", "de")
            }

        report["suite_a"] = {
            "edacc": {
                "summary": {v: edacc_res[v]["summary"] for v in ("v3", "v2")},
                "by_accent": edacc_accents,
                "cases": edacc_res["v3"]["cases"],
            },
            "earnings22": {
                "summary": {v: earnings_res[v]["summary"] for v in ("v3", "v2")},
                "cases": earnings_res["v3"]["cases"],
            },
            "mls": {
                "summary": {v: mls_res[v]["summary"] for v in ("v3", "v2")},
                "by_language": mls_per_lang,
                "cases": mls_res["v3"]["cases"],
            },
        }

        # Keep compact subset for Suite B codecs & Suite C long-form bilingual/multilingual
        codec_seeds = (
            [it for it in edacc_items if it["seconds"] >= 3.0][:4]
            + [it for it in earnings_items if it["seconds"] >= 3.0][:4]
            + [it for code in ("pt", "es", "fr", "de") for it in mls_by_lang[code][:4]]
        )
        long_mls_pool = {code: [it["wav"] for it in mls_by_lang[code]] for code in ("pt", "es", "fr", "de")}
        long_en_pool = [it["wav"] for it in edacc_items if it["seconds"] >= 3.5] + [it["wav"] for it in earnings_items if it["seconds"] >= 3.5]

        del edacc_items, earnings_items, mls_eval_items, edacc_res, earnings_res, mls_res
        gc.collect()
        mx.clear_cache()

        # ------------------------------------------------------------------
        # Suite B: URGENT-2024 SNR buckets, AMI far-field, Codec/Channel stress
        # ------------------------------------------------------------------
        print("\n[Suite B] Fetching URGENT-2024 and AMI...", flush=True)
        urgent_items = fetch_esb(fs, "urgent2024", "en", 60, min_s=2.0, strat_snr=True)
        ami_items = fetch_esb(fs, "ami", "en", 40, min_s=2.0)

        print("[Suite B] Running URGENT-2024 & AMI (v3 vs v2)...", flush=True)
        urgent_res = eval_probe_both(engine, urgent_items)
        ami_res = eval_probe_both(engine, ami_items)

        urgent_by_bucket: dict[str, dict[str, Any]] = {}
        for ver in ("v3", "v2"):
            urgent_by_bucket[ver] = {
                b: summarize_single_label([c for c in urgent_res[ver]["cases"] if c["snr_bucket"] == b])
                for b in ("lt5", "5_15", "ge15")
            }

        del urgent_items, ami_items
        gc.collect()
        mx.clear_cache()

        print(f"[Suite B] Running 4-condition channel stress test across {len(codec_seeds)} clips...", flush=True)
        codec_cases: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for idx, seed_it in enumerate(codec_seeds):
            variants = make_channel_variants(seed_it["wav"], seed=5000 + idx)
            for cond_name, cwav in variants.items():
                codec_cases[cond_name].append({
                    "id": seed_it["id"],
                    "expected": seed_it["expected"],
                    "seconds": round(len(cwav) / SR, 2),
                    "wav": cwav,
                })
        codec_summary: dict[str, dict[str, Any]] = {"v3": {}, "v2": {}}
        for cond_name, citems in codec_cases.items():
            res = eval_probe_both(engine, citems)
            for ver in ("v3", "v2"):
                codec_summary[ver][cond_name] = summarize_single_label(res[ver]["cases"])
        del codec_seeds, codec_cases
        gc.collect()
        mx.clear_cache()

        report["suite_b"] = {
            "urgent2024": {
                "summary": {v: urgent_res[v]["summary"] for v in ("v3", "v2")},
                "by_snr_bucket": urgent_by_bucket,
                "cases": urgent_res["v3"]["cases"],
            },
            "ami": {
                "summary": {v: ami_res[v]["summary"] for v in ("v3", "v2")},
                "cases": ami_res["v3"]["cases"],
            },
            "channel_stress": codec_summary,
        }

        # ------------------------------------------------------------------
        # Suite C: Long-Form Multi-Minute Recordings (TED-LIUM + MLS/Bilingual)
        # ------------------------------------------------------------------
        print(f"\n[Suite C] Evaluating {args.tedlium_talks} full TED-LIUM long-form talks...", flush=True)
        ted_urls = hf_parquet_urls("distil-whisper/tedlium-long-form", "default", "test")
        ted_rows: list[dict[str, Any]] = []
        with tempfile.TemporaryDirectory(prefix="evsearch-ood-") as td:
            pq_path = Path(td) / "tedlium_test.parquet"
            urllib.request.urlretrieve(ted_urls[0], pq_path)
            pf = pq.ParquetFile(pq_path)
            taken = 0
            for batch in pf.iter_batches(batch_size=1, columns=["speaker_id", "audio"]):
                if taken >= args.tedlium_talks:
                    break
                row = batch.to_pylist()[0]
                wav = decode_audio_16k(row["audio"])
                spk = str(row.get("speaker_id") or f"ted_{taken}")
                taken += 1
                entry: dict[str, Any] = {
                    "id": f"tedlium_{taken}_{spk}",
                    "speaker_id": spk,
                    "expected": "en",
                    "total_seconds": round(len(wav) / SR, 2),
                }
                for ver, ppath in [("v3", V3_PROBE_PATH), ("v2", V2_PROBE_PATH)]:
                    t0 = time.perf_counter()
                    naive = engine.classify_audio([wav[: 30 * SR]], probe_path=ppath)[0]
                    long_out = engine.classify_long_audio(wav, probe_path=ppath, batch_size=2)
                    elapsed_s = round(time.perf_counter() - t0, 2)
                    ch_lbls = long_out["chunk_labels"]
                    consistency = round(sum(1 for l in ch_lbls if l == "en") / max(1, len(ch_lbls)), 4)
                    entry[ver] = {
                        "naive_30s": naive.to_dict(),
                        "long_trimmed": long_out["result"].to_dict(),
                        "active_seconds": round(long_out["active_seconds"], 2),
                        "num_chunks": long_out["num_chunks"],
                        "chunk_en_consistency": consistency,
                        "chunk_labels": ch_lbls,
                        "elapsed_seconds": elapsed_s,
                    }
                ted_rows.append(entry)
                print(
                    f"  [ted {taken}] {spk} ({entry['total_seconds']/60:.1f}m) -> "
                    f"v3 long={entry['v3']['long_trimmed']['label']} conf={entry['v3']['long_trimmed']['language_confident']} "
                    f"chunks={entry['v3']['num_chunks']} consist={entry['v3']['chunk_en_consistency']:.0%} ({entry['v3']['elapsed_seconds']}s)",
                    flush=True,
                )
                del wav
                gc.collect()
                mx.clear_cache()

        # Multilingual + bilingual long-form constructed recordings with 4s pauses (~2-4 min each)
        print("[Suite C] Evaluating constructed multilingual & bilingual long-form recordings...", flush=True)
        def chain_to_target(wavs: list[np.ndarray], target_s: float) -> np.ndarray:
            parts: list[np.ndarray] = []
            cur = 0
            idx = 0
            while cur < int(target_s * SR):
                w = wavs[idx % len(wavs)]
                parts.append(w)
                parts.append(SILENCE_4S)
                cur += len(w) + len(SILENCE_4S)
                idx += 1
            return np.concatenate(parts).astype(np.float32)

        synthetic_long = [
            ("long_pt", ["pt"], chain_to_target(long_mls_pool["pt"], 130.0)),
            ("long_es", ["es"], chain_to_target(long_mls_pool["es"], 130.0)),
            ("long_fr", ["fr"], chain_to_target(long_mls_pool["fr"], 130.0)),
            ("long_de", ["de"], chain_to_target(long_mls_pool["de"], 130.0)),
            ("bilingual_pt_en", ["pt", "en"], np.concatenate([chain_to_target(long_mls_pool["pt"], 110.0), chain_to_target(long_en_pool, 110.0)])),
            ("bilingual_es_fr", ["es", "fr"], np.concatenate([chain_to_target(long_mls_pool["es"], 110.0), chain_to_target(long_mls_pool["fr"], 110.0)])),
        ]
        long_multi_rows: list[dict[str, Any]] = []
        for cid, exp_langs, lwav in synthetic_long:
            row_entry: dict[str, Any] = {
                "id": cid,
                "expected_languages": exp_langs,
                "total_seconds": round(len(lwav) / SR, 2),
            }
            for ver, ppath in [("v3", V3_PROBE_PATH), ("v2", V2_PROBE_PATH)]:
                naive = engine.classify_audio([lwav[: 30 * SR]], probe_path=ppath)[0]
                long_out = engine.classify_long_audio(lwav, probe_path=ppath, batch_size=2)
                row_entry[ver] = {
                    "naive_30s": naive.to_dict(),
                    "long_trimmed": long_out["result"].to_dict(),
                    "active_seconds": round(long_out["active_seconds"], 2),
                    "num_chunks": long_out["num_chunks"],
                    "chunk_labels": long_out["chunk_labels"],
                }
            long_multi_rows.append(row_entry)
            print(
                f"  [{cid}] {row_entry['total_seconds']/60:.1f}m | naive30s={row_entry['v3']['naive_30s']['detected_languages']} | "
                f"long={row_entry['v3']['long_trimmed']['detected_languages']} (bilingual={row_entry['v3']['long_trimmed']['is_bilingual']})",
                flush=True,
            )

        report["suite_c"] = {
            "tedlium_long": ted_rows,
            "multilingual_and_bilingual_long": long_multi_rows,
        }
    finally:
        mem = engine.memory_stats()
        engine.unload()

    report["elapsed_seconds"] = round(time.perf_counter() - t_start, 2)
    report["mlx_peak_mb"] = mem["mlx_peak_mb"]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved OOD report: {args.out} ({report['elapsed_seconds']}s, peak {mem['mlx_peak_mb']} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
