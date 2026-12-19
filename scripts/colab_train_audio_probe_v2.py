"""Train the 20-class v2 audio linear probe on Google EmbeddingGemma 2's frozen USM Conformer.

Fixes v1 mixed-audio limitations (#1 temporal dilution via window-matched 2.0-5.5 s crops,
#2 bilingual ambiguity via calibrated multi-language heads, #3 sung vocals via music_vocals)
and expands classification to 17 named spoken languages + other_speech + music_vocals + non_speech.

Use run_colab_audio_probe_v2.py to supervise the CPU preflight and T4 training.
--ingestion-only exercises the full input and augmentation pipeline without importing Torch
or loading the model. Waveforms are spooled to temporary files (no long-lived mapping or fd).
"""

from __future__ import annotations

import os

# Must be set before importing huggingface_hub / datasets so Colab UI vault doesn't stall 10s/call
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"

import argparse
import atexit
import csv
import gc
import hashlib
import io
import json
import math
import resource
import sys
import tarfile
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import huggingface_hub.utils._auth as _hf_auth
import numpy as np
import psutil
import pyarrow as pa
import requests
import scipy.optimize
import scipy.signal
import soundfile as sf
import urllib3
from datasets import Audio, load_dataset

_hf_auth.get_token = lambda *a, **kw: None
PROC = psutil.Process()
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--ingestion-only", action="store_true")
parser.add_argument("--preflight-json", help="Write completed ingestion statistics to this path")
args = parser.parse_args()
wave_store = tempfile.TemporaryDirectory(prefix="probe_waveforms_", dir="/content" if os.path.isdir("/content") else None)
atexit.register(wave_store.cleanup)
FD_START = PROC.num_fds()
FD_PEAK_AT_CHECKPOINTS = FD_START

RNG = np.random.default_rng(20261201)
TARGET_SR = 16000
MAX_SEC = 12.0
MODEL_ID = "google/embeddinggemma-2"

# 20-class v2 taxonomy: 17 specific languages + open-set catch-all + vocal music + non-speech
TARGET_LANGS: list[tuple[str, str, str | None]] = [
    # (short_label, google/fleurs config, PolyAI/minds14 config or None)
    ("en", "en_us", "en-US"),
    ("pt", "pt_br", "pt-PT"),
    ("es", "es_419", "es-ES"),
    ("fr", "fr_fr", "fr-FR"),
    ("de", "de_de", "de-DE"),
    ("it", "it_it", "it-IT"),
    ("nl", "nl_nl", "nl-NL"),
    ("pl", "pl_pl", "pl-PL"),
    ("ru", "ru_ru", "ru-RU"),
    ("uk", "uk_ua", None),
    ("tr", "tr_tr", None),
    ("ar", "ar_eg", None),
    ("hi", "hi_in", None),
    ("zh", "cmn_hans_cn", "zh-CN"),
    ("ja", "ja_jp", None),
    ("ko", "ko_kr", "ko-KR"),
    ("vi", "vi_vn", None),
]

# Diverse held-out languages so unseen tongues map safely to `other_speech`
OTHER_SPEECH_FLEURS = [
    "sv_se",
    "fi_fi",
    "cs_cz",
    "el_gr",
    "he_il",
    "id_id",
    "th_th",
    "fil_ph",
    "sw_ke",
    "ta_in",
    "bn_in",
    "fa_ir",
]

CLASSES = [lang for lang, _, _ in TARGET_LANGS] + ["other_speech", "music_vocals", "non_speech"]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}
SPOKEN_CLASS_IDS = set(range(len(TARGET_LANGS) + 1))


def rss_mb() -> float:
    return PROC.memory_info().rss / (1024 * 1024)


def peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 2**10)


def progress(stage: str, count: int, detail: str = "") -> None:
    global FD_PEAK_AT_CHECKPOINTS
    fds = PROC.num_fds()
    FD_PEAK_AT_CHECKPOINTS = max(FD_PEAK_AT_CHECKPOINTS, fds)
    print(f"PROGRESS {stage} {count} | RSS={rss_mb():.0f} MiB peak={peak_rss_mb():.0f} MiB fds={fds} {detail}", flush=True)


def store_wave(w: np.ndarray, path: str | None = None) -> str:
    if path is None:
        with tempfile.NamedTemporaryFile(suffix=".npy", dir=wave_store.name, delete=False) as f:
            np.save(f, w, allow_pickle=False)
        return f.name
    with open(path, "wb") as f:
        np.save(f, w, allow_pickle=False)
    return path


def load_wave(path: str) -> np.ndarray:
    return np.load(path, allow_pickle=False)


def read_member(tf: tarfile.TarFile, member: tarfile.TarInfo) -> bytes:
    if member.size > 16 * 1024 * 1024:
        raise ValueError(f"Unexpectedly large audio archive member: {member.name} ({member.size} bytes)")
    f = tf.extractfile(member)
    if f is None:
        raise RuntimeError(f"Missing regular archive member {member.name}")
    with f:
        return f.read()


def to_16k_mono(arr: np.ndarray, sr: int) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=-1)
    if sr != TARGET_SR:
        g = math.gcd(int(sr), TARGET_SR)
        arr = scipy.signal.resample_poly(arr, TARGET_SR // g, int(sr) // g).astype(np.float32)
    if len(arr) > int(MAX_SEC * TARGET_SR):
        arr = arr[: int(MAX_SEC * TARGET_SR)]
    return arr


def is_valid_clip(arr: np.ndarray, min_sec: float = 1.0) -> bool:
    if arr.size < int(min_sec * TARGET_SR) or not np.all(np.isfinite(arr)):
        return False
    return float(np.sqrt(np.mean(arr * arr))) > 0.003


def decode_audio_bytes(raw: bytes) -> tuple[str, int] | None:
    try:
        with sf.SoundFile(io.BytesIO(raw)) as sound:
            sr = sound.samplerate
            arr = sound.read(frames=int(MAX_SEC * sr), dtype="float32")
    except sf.LibsndfileError as exc:
        print(f"Skipping invalid source audio: {exc}", flush=True)
        return None
    w = to_16k_mono(arr, sr)
    if not is_valid_clip(w):
        return None
    # Keep this outside the decode exception handler: ENOSPC/EIO are fatal.
    return store_wave(w), len(w)


def det_split_from_key(key: str) -> str:
    h = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16) % 100
    if h < 70:
        return "train"
    if h < 85:
        return "val"
    return "test"


# ---------------------------------------------------------------------------
# 1. Stream Google FLEURS (direct zero-copy tar.gz) + MINDS-14 + Music Vocals + ESC-50
# ---------------------------------------------------------------------------
def stream_fleurs_tar(cfg_name: str, tar_split: str, cap: int, label_id: int, lang_tag: str) -> list[dict[str, Any]]:
    url = f"https://huggingface.co/datasets/google/fleurs/resolve/main/data/{cfg_name}/audio/{tar_split}.tar.gz"
    sp = "val" if tar_split == "dev" else tar_split
    for attempt in range(3):
        out: list[dict[str, Any]] = []
        try:
            with requests.get(url, stream=True, timeout=45) as resp:
                resp.raise_for_status()
                with tarfile.open(fileobj=resp.raw, mode="r|gz") as tf:
                    for idx, member in enumerate(tf):
                        if not member.isfile():
                            continue
                        decoded = decode_audio_bytes(read_member(tf, member))
                        if decoded is None:
                            continue
                        path, n = decoded
                        out.append({
                            "w": path, "n": n, "y": label_id, "split": sp,
                            "source": "fleurs", "lang": lang_tag, "ord": idx,
                        })
                        if len(out) >= cap:
                            break
            if len(out) != cap:
                raise ValueError(f"Short FLEURS {cfg_name}/{tar_split}: {len(out)} of {cap}")
            return out
        except (requests.exceptions.RequestException, urllib3.exceptions.HTTPError, tarfile.ReadError, EOFError) as exc:
            for r in out:
                os.unlink(r["w"])
            if attempt == 2:
                raise RuntimeError(f"Failed FLEURS {cfg_name}/{tar_split}: {exc}") from exc
            time.sleep(1.5 * (attempt + 1))
    raise AssertionError("Unreachable FLEURS retry state")


t_start = time.perf_counter()
fleurs_jobs = [
    (fleurs_cfg, label, {"train": 220, "dev": 45, "test": 60}, label)
    for label, fleurs_cfg, _ in TARGET_LANGS
] + [
    (fleurs_cfg, "other_speech", {"train": 40, "dev": 10, "test": 15}, fleurs_cfg)
    for fleurs_cfg in OTHER_SPEECH_FLEURS
]

progress("fleurs", 0, f"{len(fleurs_jobs)} configs via direct tar.gz")
fleurs_records: list[dict[str, Any]] = []
with ThreadPoolExecutor(max_workers=6) as pool:
    futs = {}
    for fleurs_cfg, label_name, quotas, lang_tag in fleurs_jobs:
        lid = CLASS_TO_ID[label_name]
        for tar_split, cap in quotas.items():
            futs[pool.submit(stream_fleurs_tar, fleurs_cfg, tar_split, cap, lid, lang_tag)] = (fleurs_cfg, tar_split)
    for done, fut in enumerate(as_completed(futs), 1):
        fleurs_records.extend(fut.result())
        progress("fleurs", done, f"{futs[fut]} clips={len(fleurs_records)}")

fleurs_records.sort(key=lambda r: (r["y"], r["lang"], r["split"], r["ord"]))
print(f"      FLEURS collected {len(fleurs_records)} clips in {time.perf_counter()-t_start:.1f}s | RSS={rss_mb():.0f} MB", flush=True)

# MINDS-14 8kHz phone speech across available target locales (+ extra en-GB/en-AU)
minds_jobs: list[tuple[str, str, int]] = [
    (minds_cfg, label, 80) for label, _, minds_cfg in TARGET_LANGS if minds_cfg is not None
] + [("en-GB", "en", 70), ("en-AU", "en", 70)]

print("      Streaming PolyAI/minds14 (8 kHz spontaneous phone speech)...", flush=True)
minds_records: list[dict[str, Any]] = []
def stream_minds_config(minds_cfg: str, label: str, cap: int) -> None:
    ds = load_dataset("PolyAI/minds14", minds_cfg, split="train", streaming=True).cast_column("audio", Audio(decode=False))
    got = 0
    for idx, row in enumerate(ds):
        decoded = decode_audio_bytes(row["audio"]["bytes"])
        if decoded is None:
            continue
        path, n = decoded
        sp = det_split_from_key(f"{minds_cfg}:{row.get('path') or idx}")
        minds_records.append({
            "w": path, "n": n, "y": CLASS_TO_ID[label], "split": sp,
            "source": "minds14", "lang": minds_cfg, "ord": idx,
        })
        got += 1
        if got >= cap:
            break
    if got != cap:
        raise ValueError(f"Short MINDS-14 {minds_cfg}: {got} of {cap}")


progress("minds14", 0)
for done, (minds_cfg, label, cap) in enumerate(minds_jobs, 1):
    stream_minds_config(minds_cfg, label, cap)
    pa.default_memory_pool().release_unused()
    progress("minds14", done, f"{minds_cfg} clips={len(minds_records)}")

print(f"      MINDS-14 collected {len(minds_records)} clips ({time.perf_counter()-t_start:.1f}s, RSS={rss_mb():.0f} MB)", flush=True)

# ---------------------------------------------------------------------------
# Vocal Music (`music_vocals`) & Non-Speech (`non_speech`) Sourcing
# Note: Public GTZAN mirrors classify genres (`pop`, `hiphop`, `rock`, `country`,
# `reggae`, `blues`, `disco` mostly carry vocals, while `classical`/`jazz` are mostly
# instrumental). Adjust dataset IDs here if a cleaner singing corpus is preferred.
# ---------------------------------------------------------------------------
VOCAL_GENRES = {"pop", "hiphop", "rock", "country", "reggae", "blues", "disco"}
INSTRUMENTAL_GENRES = {"classical"}

vocals_records: list[dict[str, Any]] = []
non_speech_records: list[dict[str, Any]] = []

progress("gtzan", 0, "genre proxy for vocal/instrumental music")
# This public archive avoids both the unavailable renumics mirror and the
# unsupported legacy dataset-loading script in marsyas/gtzan on datasets >=4.
repo_id = "marsyas/gtzan"
url_music = "https://huggingface.co/datasets/marsyas/gtzan/resolve/main/data/genres.tar.gz"
with requests.get(url_music, stream=True, timeout=90) as resp:
    resp.raise_for_status()
    with tarfile.open(fileobj=resp.raw, mode="r|gz") as tf:
        for idx, member in enumerate(tf):
            if not member.isfile() or not member.name.lower().endswith((".wav", ".au")):
                continue
            genre_raw = member.name.split("/")[-2].lower()
            if genre_raw not in VOCAL_GENRES | INSTRUMENTAL_GENRES:
                continue
            decoded = decode_audio_bytes(read_member(tf, member))
            if decoded is None:
                continue
            path, n = decoded
            is_vocal = genre_raw in VOCAL_GENRES
            target = vocals_records if is_vocal else non_speech_records
            target.append({
                "w": path, "n": n, "y": CLASS_TO_ID["music_vocals" if is_vocal else "non_speech"],
                "split": det_split_from_key(f"gtzan:{os.path.basename(member.name)}"),
                "source": repo_id, "lang": f"{'vocal' if is_vocal else 'inst'}:{genre_raw}", "ord": idx,
            })
            used = len(vocals_records) + len(non_speech_records)
            if used % 40 == 0:
                progress("gtzan", used)
print(f"      Loaded {repo_id}: {len(vocals_records)} vocal clips, {len(non_speech_records)} instrumental clips", flush=True)

assert len(vocals_records) >= 100, "Insufficient vocal music; refusing incomplete v2 export"

# ESC-50: bounded archive streaming; official source folds keep related clips together.
# Separate quotas for folds 1-3 ensure all contribute despite fold-sorted member names.
gc.collect()
pa.default_memory_pool().release_unused()
progress("esc50", 0, "official GitHub metadata and streaming tar.gz (no Parquet)")
ESC_REV = "master"
esc_meta_url = f"https://raw.githubusercontent.com/karolpiczak/ESC-50/{ESC_REV}/meta/esc50.csv"
esc_archive_url = f"https://codeload.github.com/karolpiczak/ESC-50/tar.gz/{ESC_REV}"
with requests.get(esc_meta_url, timeout=45) as resp:
    resp.raise_for_status()
    esc_meta = {r["filename"]: (int(r["fold"]), r["category"]) for r in csv.DictReader(io.StringIO(resp.text))}
if Counter(fold for fold, _ in esc_meta.values()) != {fold: 400 for fold in range(1, 6)}:
    raise ValueError("Unexpected official ESC-50 metadata fold counts")
esc_counts: Counter[int] = Counter()
esc_caps = {1: 180, 2: 180, 3: 180, 4: 160, 5: 160}
esc_splits = {1: "train", 2: "train", 3: "train", 4: "val", 5: "test"}
with requests.get(esc_archive_url, stream=True, timeout=90) as resp:
    resp.raise_for_status()
    with tarfile.open(fileobj=resp.raw, mode="r|gz") as tf:
        visited: set[str] = set()
        for idx, member in enumerate(tf):
            parts = member.name.split("/")
            if not member.isfile() or len(parts) != 3 or parts[1] != "audio" or not parts[2].endswith(".wav"):
                continue
            name = parts[2]
            if name in visited:
                raise ValueError(f"Duplicate ESC-50 member {name}")
            visited.add(name)
            if len(visited) % 50 == 0:
                progress("esc50", len(visited), f"kept={sum(esc_counts.values())}")
            fold, category = esc_meta[name]
            if esc_counts[fold] >= esc_caps[fold]:
                continue
            decoded = decode_audio_bytes(read_member(tf, member))
            if decoded is None:
                continue
            path, n = decoded
            non_speech_records.append({
                "w": path, "n": n, "y": CLASS_TO_ID["non_speech"], "split": esc_splits[fold],
                "source": "esc50", "lang": category, "ord": idx,
            })
            esc_counts[fold] += 1
            if esc_counts == esc_caps:
                break
if esc_counts != esc_caps:
    raise ValueError(f"Short ESC-50 stream: {esc_counts} vs {esc_caps}")
progress("esc50", len(visited), f"fold_counts={dict(esc_counts)}")

for idx in range(180):
    sp = "train" if idx < 126 else ("val" if idx < 153 else "test")
    dur = float(RNG.uniform(2.5, 8.0))
    t = np.arange(int(dur * TARGET_SR), dtype=np.float32) / TARGET_SR
    kind = idx % 3
    if kind == 0:
        base = float(RNG.uniform(110.0, 520.0))
        sig = sum(np.sin(2 * math.pi * base * r * t) for r in (1.0, 1.25, 1.5, 1.875)) * 0.12
    elif kind == 1:
        freq = float(RNG.uniform(60.0, 300.0))
        env = (np.sin(2 * math.pi * RNG.uniform(1.5, 4.0) * t) > 0).astype(np.float32)
        sig = (np.sin(2 * math.pi * freq * t) * env + 0.05 * RNG.standard_normal(len(t))).astype(np.float32) * 0.25
    else:
        noise = RNG.standard_normal(len(t)).astype(np.float32)
        b, a = scipy.signal.butter(2, RNG.uniform(0.05, 0.45))
        sig = scipy.signal.lfilter(b, a, noise).astype(np.float32) * 0.15
    non_speech_records.append({
        "w": store_wave(sig.astype(np.float32)), "n": len(sig), "y": CLASS_TO_ID["non_speech"], "split": sp,
        "source": "synth_music_noise", "lang": "synth", "ord": idx,
    })

records = fleurs_records + minds_records + vocals_records + non_speech_records
del fleurs_records, minds_records, vocals_records, non_speech_records
gc.collect()

# ---------------------------------------------------------------------------
# 2. Train-Only Augmentations: Sub-Window Crops (50%) + Mixed-SNR Beds (30%)
# ---------------------------------------------------------------------------
# Keep train backgrounds unchanged until all spoken clips have been augmented.
records.sort(key=lambda r: r["y"] == CLASS_TO_ID["non_speech"])
train_non_speech_paths = [r["w"] for r in records if r["split"] == "train" and r["y"] == CLASS_TO_ID["non_speech"]]
mixed_count = 0
cropped_count = 0
progress("augment", 0)

for i, r in enumerate(records, 1):
    if i % 500 == 0:
        progress("augment", i, f"cropped={cropped_count} mixed={mixed_count}")
    if r["split"] != "train":
        continue
    w = None
    # Mix 30% of spoken train clips with train non_speech background beds (-3 to +15 dB SNR)
    if r["y"] in SPOKEN_CLASS_IDS and train_non_speech_paths and RNG.random() < 0.30:
        bed = load_wave(train_non_speech_paths[int(RNG.integers(0, len(train_non_speech_paths)))])
        w = load_wave(r["w"])
        if len(bed) < len(w):
            reps = (len(w) // len(bed)) + 1
            bed_slice = np.tile(bed, reps)[: len(w)]
        else:
            start_b = int(RNG.integers(0, len(bed) - len(w) + 1))
            bed_slice = bed[start_b : start_b + len(w)]
        s_rms = float(np.sqrt(np.mean(w * w)))
        b_rms = float(np.sqrt(np.mean(bed_slice * bed_slice))) + 1e-8
        snr_db = float(RNG.uniform(-3.0, 15.0))
        mixed = w + (bed_slice / b_rms) * (s_rms / (10.0 ** (snr_db / 20.0)))
        peak = float(np.max(np.abs(mixed)))
        w = (mixed * (0.98 / peak) if peak > 0.98 else mixed).astype(np.float32)
        mixed_count += 1
    # Match 5.0s runtime sub-window by cropping 50% of train clips to 2.0-5.5s
    if RNG.random() < 0.50 and r["n"] > int(2.5 * TARGET_SR):
        if w is None:
            w = load_wave(r["w"])
        crop_len = min(r["n"], int(RNG.uniform(2.0, 5.5) * TARGET_SR))
        max_off = max(1, r["n"] - crop_len + 1)
        start = int(RNG.integers(0, max_off))
        w = w[start : start + crop_len]
        cropped_count += 1
    if w is not None:
        store_wave(w, r["w"])
        r["n"] = len(w)
del train_non_speech_paths

print(
    f"\n[2/6] Dataset ready: {len(records)} clips in {time.perf_counter()-t_start:.1f}s "
    f"(train augmented: {cropped_count} cropped, {mixed_count} SNR-mixed) | RSS={rss_mb():.0f} MB",
    flush=True,
)
split_counts = {}
for sp in ("train", "val", "test"):
    cnt = Counter(r["y"] for r in records if r["split"] == sp)
    split_counts[sp] = {c: cnt[i] for i, c in enumerate(CLASSES)}
    print(f"      {sp:5s}: total={sum(cnt.values()):4d} | classes_present={len(cnt)}/{len(CLASSES)}", flush=True)
    assert set(cnt) == set(range(len(CLASSES))), f"Missing classes in {sp}: {cnt}"
    if sp == "train":
        assert min(cnt.values()) >= 5, "Insufficient support for five-fold CV"


progress("ingestion-complete", len(records))
summary = {
    "split_class_counts": split_counts,
    "source_counts": dict(Counter(r["source"] for r in records)),
    "esc50_fold_counts": dict(esc_counts),
    "esc50_revision": ESC_REV,
    "peak_rss_mib": round(peak_rss_mb(), 2),
    "rss_mib": round(rss_mb(), 2),
    "fd_start": FD_START,
    "fd_end": PROC.num_fds(),
    "fd_peak_at_checkpoints": FD_PEAK_AT_CHECKPOINTS,
    "waveform_payload_mib": round(sum(r["n"] * 4 for r in records) / (2**20), 1),
    "ingestion_seconds": round(time.perf_counter() - t_start, 2),
}
if args.preflight_json:
    with open(args.preflight_json, "w") as f:
        json.dump(summary, f, indent=2)
if args.ingestion_only:
    print(f"PREFLIGHT {json.dumps(summary)}", flush=True)
    sys.exit(0)

# ---------------------------------------------------------------------------
# 3. Load audio_tower, check MLX parity, then extract features.
# ---------------------------------------------------------------------------
progress("model", 0, MODEL_ID)
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from transformers import AutoConfig, AutoModel, AutoProcessor

assert torch.cuda.is_available(), "CUDA device is required"
progress("model", 1, torch.cuda.get_device_name(0))
feat_extractor = AutoProcessor.from_pretrained(MODEL_ID).feature_extractor
cfg = AutoConfig.from_pretrained(MODEL_ID)
cfg.vision_config = None
progress("model", 2, "processor and config loaded")
full_model = AutoModel.from_pretrained(MODEL_ID, config=cfg, dtype=torch.float32)
audio_tower = full_model.audio_tower.to("cuda").eval()
del full_model
gc.collect()
torch.cuda.empty_cache()
progress("model", 3, f"loaded {sum(p.numel() for p in audio_tower.parameters())/1e6:.1f}M audio params")


@torch.no_grad()
def extract_stats_batch(waveforms_16k: list[np.ndarray]) -> np.ndarray:
    batch = feat_extractor(waveforms_16k, sampling_rate=TARGET_SR, return_tensors="pt", padding=True)
    mel = batch["input_features"].to("cuda", dtype=torch.float32)
    # PyTorch uses True = valid (opposite of MLX).
    valid_mask = batch["input_features_mask"].to("cuda").bool()
    out = audio_tower(mel, attention_mask=valid_mask)
    hidden = out.last_hidden_state
    out_valid = out.attention_mask.bool()
    stats = []
    for i in range(hidden.shape[0]):
        hv = hidden[i, out_valid[i]].float()
        mean_h = hv.mean(dim=0)
        std_h = torch.sqrt(hv.var(dim=0, unbiased=False) + 1e-6)
        stats.append(torch.cat([mean_h, std_h], dim=0).cpu().numpy())
    return np.vstack(stats)


parity_cosines = {}
with np.load("/content/mlx_parity_ref.npz", allow_pickle=False) as ref:
    pt_feats = extract_stats_batch([ref["w1"], ref["w2"]])
    for idx, key in enumerate(["f1", "f2"]):
        cos = float((ref[key] @ pt_feats[idx]) / (np.linalg.norm(ref[key]) * np.linalg.norm(pt_feats[idx])))
        print(f"      Parity {key} (PyTorch vs MLX): cosine={cos:.6f}", flush=True)
        assert np.isfinite(cos) and cos >= 0.9999, f"Parity check failed: {cos}"
        parity_cosines[key] = cos
progress("parity", len(parity_cosines))

t_ext = time.perf_counter()
order = sorted(range(len(records)), key=lambda i: records[i]["n"])
X_all = np.empty((len(records), 3072), dtype=np.float32)
BATCH = 12
for b_start in range(0, len(order), BATCH):
    idxs = order[b_start : b_start + BATCH]
    feats = extract_stats_batch([load_wave(records[i]["w"]) for i in idxs])
    X_all[idxs] = feats
    if (b_start // BATCH) % 10 == 0:
        progress("extract", min(b_start + BATCH, len(order)), f"of {len(order)}")

n_short = int(5.0 * TARGET_SR)
short_test_idxs = [i for i, r in enumerate(records) if r["split"] == "test" and r["n"] >= n_short]
X_test_5s = np.empty((len(short_test_idxs), 3072), dtype=np.float32)
for start in range(0, len(short_test_idxs), BATCH):
    idxs = short_test_idxs[start : start + BATCH]
    X_test_5s[start : start + len(idxs)] = extract_stats_batch([load_wave(records[i]["w"])[:n_short] for i in idxs])
    if (start // BATCH) % 10 == 0:
        progress("extract-5s", start + len(idxs), f"of {len(short_test_idxs)}")
y_test_5s = np.array([records[i]["y"] for i in short_test_idxs], dtype=np.int64)
wave_store.cleanup()
del audio_tower, feat_extractor
gc.collect()
torch.cuda.empty_cache()
assert np.isfinite(X_all).all() and np.isfinite(X_test_5s).all(), "Nonfinite model features"
print(f"[3/6] Extracted {X_all.shape} in {time.perf_counter()-t_ext:.1f}s | finite={np.all(np.isfinite(X_all))}", flush=True)


# ---------------------------------------------------------------------------
# 4. 5-Fold OOF Model Selection, Calibration & Per-Class Thresholds (Train + Val Only)
# ---------------------------------------------------------------------------
idx_train = [i for i, r in enumerate(records) if r["split"] == "train"]
idx_val = [i for i, r in enumerate(records) if r["split"] == "val"]
idx_test = [i for i, r in enumerate(records) if r["split"] == "test"]
idx_dev = idx_train + idx_val

X_dev = X_all[idx_dev]
y_dev = np.array([records[i]["y"] for i in idx_dev], dtype=np.int64)
X_te = X_all[idx_test]
y_te = np.array([records[i]["y"] for i in idx_test], dtype=np.int64)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=20261201)
best_c, best_cv_ll, best_oof_logits = None, float("inf"), None

progress("cv", 0, "5-fold C sweep on dev")
# Avoid oversubscribed BLAS on small Colab VM shapes.
_blas_limit = threadpool_limits(limits=min(4, len(os.sched_getaffinity(0))), user_api="blas")
for c_idx, c_val in enumerate([1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0]):
    oof_logits = np.zeros((len(y_dev), len(CLASSES)), dtype=np.float64)
    for fold_idx, (tr_i, va_i) in enumerate(skf.split(X_dev, y_dev), 1):
        sc_k = StandardScaler().fit(X_dev[tr_i])
        clf_k = LogisticRegression(C=c_val, max_iter=1500, solver="lbfgs").fit(sc_k.transform(X_dev[tr_i]), y_dev[tr_i])
        oof_logits[va_i] = sc_k.transform(X_dev[va_i]) @ clf_k.coef_.T + clf_k.intercept_
        progress("cv", 5 * c_idx + fold_idx, f"C={c_val} fold={fold_idx}")
    shifted = oof_logits - oof_logits.max(axis=1, keepdims=True)
    probs = np.exp(shifted) / np.exp(shifted).sum(axis=1, keepdims=True)
    ll = log_loss(y_dev, probs, labels=list(range(len(CLASSES))))
    mf1 = f1_score(y_dev, probs.argmax(axis=1), average="macro")
    print(f"      C={c_val:<6g} | 5fold_logloss={ll:.4f} | 5fold_macro_F1={mf1:.4f}", flush=True)
    if ll < best_cv_ll:
        best_cv_ll, best_c, best_oof_logits = ll, c_val, oof_logits

assert best_oof_logits is not None and best_c is not None


def oof_nll(t_arr: np.ndarray) -> float:
    t = float(t_arr[0])
    s = best_oof_logits / t
    s -= s.max(axis=1, keepdims=True)
    p = np.exp(s)
    p /= p.sum(axis=1, keepdims=True)
    return float(log_loss(y_dev, p, labels=list(range(len(CLASSES)))))


res_t = scipy.optimize.minimize(oof_nll, x0=[1.0], bounds=[(0.5, 5.0)], method="L-BFGS-B")
temp = float(res_t.x[0])

oof_cal = best_oof_logits / temp
oof_cal -= oof_cal.max(axis=1, keepdims=True)
oof_probs = np.exp(oof_cal) / np.exp(oof_cal).sum(axis=1, keepdims=True)

# Per-class high-precision thresholds (~98% precision on 5-fold OOF dev)
class_thresholds = np.full(len(CLASSES), 0.75, dtype=np.float32)
for cid in range(len(CLASSES)):
    y_bin = (y_dev == cid).astype(int)
    if y_bin.sum() == 0:
        continue
    prec, _, thresh = precision_recall_curve(y_bin, oof_probs[:, cid])
    valid_t = [thresh[i] for i in range(len(thresh)) if prec[i] >= 0.98]
    tau = float(min(valid_t)) if valid_t else 0.80
    class_thresholds[cid] = float(np.clip(tau, 0.65, 0.95))

print(f"      Selected C={best_c}, OOF Temperature T={temp:.4f}, mean threshold={class_thresholds.mean():.3f}", flush=True)

# Refit final scaler + linear probe on full dev set and fold scaler + T into (W_eff, b_eff)
progress("refit", 0)
scaler_final = StandardScaler().fit(X_dev)
clf_final = LogisticRegression(C=best_c, max_iter=1500, solver="lbfgs").fit(scaler_final.transform(X_dev), y_dev)
scale_safe = np.where(scaler_final.scale_ > 0, scaler_final.scale_, 1.0)
W_eff = ((clf_final.coef_ / scale_safe[None, :]) / temp).astype(np.float32)
b_eff = (((clf_final.intercept_ - (clf_final.coef_ / scale_safe[None, :]) @ scaler_final.mean_) / temp)).astype(np.float32)


def predict_folded(X_raw: np.ndarray) -> np.ndarray:
    logits = X_raw.astype(np.float32) @ W_eff.T + b_eff
    logits -= logits.max(axis=1, keepdims=True)
    p = np.exp(logits)
    return p / p.sum(axis=1, keepdims=True)


# ---------------------------------------------------------------------------
# 5. Held-Out Test Evaluation + Slice Analysis + Export
# ---------------------------------------------------------------------------
def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    conf = probs.max(axis=1)
    acc = (probs.argmax(axis=1) == y_true).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for b0, b1 in zip(bins[:-1], bins[1:]):
        m = (conf > b0) & (conf <= b1)
        if m.any():
            ece += float(m.mean() * abs(acc[m].mean() - conf[m].mean()))
    return float(ece)


progress("held-out", 0)
p_te = predict_folded(X_te)
pred_te = p_te.argmax(axis=1)
test_acc = float(accuracy_score(y_te, pred_te))
test_mf1 = float(f1_score(y_te, pred_te, average="macro"))
test_ece = compute_ece(p_te, y_te)
test_en_ap = float(average_precision_score((y_te == CLASS_TO_ID["en"]).astype(int), p_te[:, CLASS_TO_ID["en"]]))

boot_f1 = [
    float(f1_score(y_te[bi], pred_te[bi], average="macro"))
    for bi in (RNG.integers(0, len(y_te), size=len(y_te)) for _ in range(1000))
]

p_5s = predict_folded(X_test_5s)
acc_5s = float(accuracy_score(y_test_5s, p_5s.argmax(1)))
f1_5s = float(f1_score(y_test_5s, p_5s.argmax(1), average="macro"))

print("\n[5/6] ================ HELD-OUT TEST RESULTS (v2 20-CLASS) ================", flush=True)
print(f"Accuracy    : {test_acc:.4f}", flush=True)
print(f"Macro-F1    : {test_mf1:.4f} (95% CI: [{np.percentile(boot_f1, 2.5):.4f}, {np.percentile(boot_f1, 97.5):.4f}])", flush=True)
print(f"en PR-AUC   : {test_en_ap:.4f} | ECE (10-bin): {test_ece:.4f}", flush=True)
print(f"5.0s Slice  : n={len(y_test_5s)} | acc={acc_5s:.4f} | macro_F1={f1_5s:.4f}", flush=True)
print(classification_report(y_te, pred_te, labels=list(range(len(CLASSES))), target_names=CLASSES, digits=4), flush=True)

report = {
    "format_version": "2",
    "parity_cosines": parity_cosines,
    "split_class_counts": split_counts,
    "ingestion": summary,
    "augmentation": {"cropped_train": cropped_count, "mixed_train": mixed_count,
                     "background_split": "train_only"},
    "limitations": ["GTZAN genre-derived vocal/instrumental labels are weak proxies, not verified singing annotations",
                    "MINDS split is clip-hashed, not verified speaker-disjoint",
                    "OOF folds are clip-stratified, not speaker-grouped"],
    "per_class_test": classification_report(y_te, pred_te, labels=list(range(len(CLASSES))),
                                             target_names=CLASSES, output_dict=True, zero_division=0),
    "source_counts": dict(Counter(r["source"] for r in records)),
    "model": "google/embeddinggemma-2::audio_tower_stats_linear_probe_v2",
    "feature_dim": 3072,
    "pooling": "concat(mean, std_unbiased_false_eps1e-6)",
    "window_seconds": 5.0,
    "hop_seconds": 2.5,
    "classes": CLASSES,
    "selected_C": best_c,
    "temperature": round(temp, 5),
    "class_thresholds": {c: round(float(class_thresholds[i]), 4) for i, c in enumerate(CLASSES)},
    "n_dev": int(len(y_dev)),
    "n_test": int(len(y_te)),
    "test_accuracy": round(test_acc, 4),
    "test_macro_f1": round(test_mf1, 4),
    "test_macro_f1_ci95": [round(float(np.percentile(boot_f1, 2.5)), 4), round(float(np.percentile(boot_f1, 97.5)), 4)],
    "test_en_pr_auc": round(test_en_ap, 4),
    "test_ece": round(test_ece, 4),
    "slice_5s_n": int(len(y_test_5s)),
    "slice_5s_accuracy": round(acc_5s, 4),
    "slice_5s_macro_f1": round(f1_5s, 4),
    "confusion_matrix": confusion_matrix(y_te, pred_te, labels=list(range(len(CLASSES)))).tolist(),
}

assert W_eff.shape == (20, 3072) and b_eff.shape == (20,)
assert all(np.all(np.isfinite(a)) for a in (X_all, W_eff, b_eff, class_thresholds))
assert np.array_equal(clf_final.classes_, np.arange(20))
np.savez_compressed(
    "/content/audio_lid_probe_v2.npz",
    format_version=np.array("2"),
    W_eff=W_eff,
    b_eff=b_eff,
    classes=np.array(CLASSES),
    class_thresholds=class_thresholds,
    window_seconds=np.array(5.0, dtype=np.float32),
    hop_seconds=np.array(2.5, dtype=np.float32),
    metadata_json=np.array(json.dumps(report)),
)
with open("/content/audio_lid_report_v2.json", "w") as f:
    json.dump(report, f, indent=2)

progress("export-complete", 2, f"probe={os.path.getsize('/content/audio_lid_probe_v2.npz')} bytes")
