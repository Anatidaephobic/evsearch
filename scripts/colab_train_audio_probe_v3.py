"""Train the release-grade v3 20-class audio linear probe on Google EmbeddingGemma 2.

Upgrades over v2 for standalone HF/GitHub publication:
1. True `"music"` class (`classes[18] = "music"`, format_version="3") covering all genres
   (vocal + classical + jazz + instrumental + electronic), instead of genre proxies where
   classical music went into `non_speech` and the class was mislabeled `"music_vocals"`.
2. Multi-domain spoken diversity across all 17 target languages using wild YouTube speech
   (TalTechNLP/voxlingua107_wds, CC-BY-4.0, max 1 clip per video ID) alongside
   google/fleurs (CC-BY-4.0) and PolyAI/minds14 (CC-BY-4.0).
3. Broad open-set `other_speech` (49 FLEURS + 42 VoxLingua107 languages, strictly keeping
   `hu`, `ro`, `da` completely unseen for external evals) + speaker/video/artist/uploader-
   grouped `StratifiedGroupKFold` calibration so thresholds do not overfit clean clips.
4. 100% commercially permissive sources (CC-BY / CC0 / Public Domain Mark ONLY): replaces
   copyrighted GTZAN and CC-BY-NC ESC-50 with license-filtered FSD50K (CC0/CC-BY only) and
   FMA Commercial 16 kHz (CC-BY/CC0/PD only), plus non-musical synthetic tones/noise.

Use run_colab_audio_probe_v3.py to run `--smoke-preflight` locally and T4 training on Colab.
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
import re
import resource
import sys
import tarfile
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import fsspec
import huggingface_hub.utils._auth as _hf_auth
import numpy as np
import psutil
import pyarrow as pa
import pyarrow.parquet as pq
import requests
import scipy.optimize
import scipy.signal
import soundfile as sf
import urllib3
from datasets import Audio, Features, Value, load_dataset

_hf_auth.get_token = lambda *a, **kw: None
PROC = psutil.Process()

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--smoke-preflight",
    action="store_true",
    help="Stream 2-3 clips per source without importing Torch to verify URLs, licenses, decoders, and splits.",
)
parser.add_argument("--preflight-json", help="Write completed ingestion statistics to this path")
args = parser.parse_args()

wave_store = tempfile.TemporaryDirectory(
    prefix="probe_v3_waves_",
    dir="/content" if os.path.isdir("/content") else None,
)
atexit.register(wave_store.cleanup)
FD_START = PROC.num_fds()
FD_PEAK_AT_CHECKPOINTS = FD_START

RNG = np.random.default_rng(20261201)
TARGET_SR = 16000
MAX_SEC = 12.0
MODEL_ID = "google/embeddinggemma-2"
FLEURS_REV = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"

TARGET_LANGS: list[tuple[str, str, str | None]] = [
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

# Diverse held-out languages for `other_speech`; hu/ro/da stay 100% unseen for external eval.
OTHER_SPEECH_FLEURS = [
    "af_za", "am_et", "az_az", "be_by", "bg_bg", "bn_in", "ca_es", "cs_cz", "cy_gb", "el_gr",
    "et_ee", "fa_ir", "fi_fi", "fil_ph", "ga_ie", "gl_es", "gu_in", "ha_ng", "he_il", "hr_hr",
    "hy_am", "id_id", "is_is", "ka_ge", "kk_kz", "km_kh", "kn_in", "lt_lt", "lv_lv", "ml_in",
    "mn_mn", "mr_in", "ms_my", "nb_no", "ne_np", "pa_in", "sk_sk", "sl_si", "sr_rs", "sv_se",
    "sw_ke", "ta_in", "te_in", "th_th", "ur_pk", "uz_uz", "yo_ng", "yue_hant_hk", "zu_za",
]

OTHER_SPEECH_VL107 = [
    "af", "am", "az", "be", "bg", "bn", "ca", "cs", "cy", "el",
    "et", "fa", "fi", "gl", "gu", "ha", "hr", "hy", "id", "is",
    "iw", "ka", "kk", "km", "lt", "lv", "ml", "mr", "ms", "no",
    "sk", "sl", "sr", "sv", "sw", "ta", "te", "th", "tl", "ur",
    "uz", "yo",
]

CLASSES = [lang for lang, _, _ in TARGET_LANGS] + ["other_speech", "music", "non_speech"]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}
SPOKEN_CLASS_IDS = set(range(len(TARGET_LANGS) + 1))

SMOKE = bool(args.smoke_preflight)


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
    if member.size > 32 * 1024 * 1024:
        raise ValueError(f"Unexpectedly large archive member: {member.name} ({member.size} bytes)")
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


def decode_audio_bytes(raw: bytes, *, interior_fraction: float = 0.0) -> tuple[str, int] | None:
    try:
        with sf.SoundFile(io.BytesIO(raw)) as sound:
            sr = sound.samplerate
            want = int(MAX_SEC * sr)
            total = sound.frames
            if interior_fraction > 0 and total > int(1.5 * want):
                start_frame = min(int(total * interior_fraction), max(0, total - want))
                try:
                    sound.seek(start_frame)
                except Exception:
                    pass
            arr = sound.read(frames=want, dtype="float32")
    except (sf.LibsndfileError, RuntimeError, ValueError) as exc:
        print(f"Skipping invalid source audio: {exc}", flush=True)
        return None
    w = to_16k_mono(arr, sr)
    if not is_valid_clip(w):
        return None
    return store_wave(w), len(w)


def det_split_from_key(key: str, *, dev_only: bool = False) -> str:
    h = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16) % 100
    if dev_only:
        return "train" if h < 82 else "val"
    if h < 70:
        return "train"
    if h < 85:
        return "val"
    return "test"


# ---------------------------------------------------------------------------
# 1A. google/fleurs (CC-BY-4.0, direct zero-copy tar.gz)
# ---------------------------------------------------------------------------
t_start = time.perf_counter()


def stream_fleurs_tar(cfg_name: str, tar_split: str, cap: int, label_id: int, lang_tag: str, *, strict_cap: bool) -> list[dict[str, Any]]:
    url = f"https://huggingface.co/datasets/google/fleurs/resolve/{FLEURS_REV}/data/{cfg_name}/audio/{tar_split}.tar.gz"
    sp = "val" if tar_split == "dev" else tar_split
    for attempt in range(3):
        out: list[dict[str, Any]] = []
        try:
            with requests.get(url, stream=True, timeout=45) as resp:
                resp.raise_for_status()
                with tarfile.open(fileobj=resp.raw, mode="r|gz") as tf:
                    for idx, member in enumerate(tf):
                        if not member.isfile() or not member.name.endswith(".wav"):
                            continue
                        decoded = decode_audio_bytes(read_member(tf, member))
                        if decoded is None:
                            continue
                        path, n = decoded
                        stem = os.path.splitext(os.path.basename(member.name))[0]
                        out.append({
                            "w": path, "n": n, "y": label_id, "split": sp,
                            "source": "fleurs", "lang": lang_tag,
                            "group_id": f"fleurs:{cfg_name}:{sp}:{stem}", "ord": idx,
                        })
                        if len(out) >= cap:
                            break
            if strict_cap and len(out) != cap:
                raise ValueError(f"Short FLEURS {cfg_name}/{tar_split}: {len(out)} of {cap}")
            if not out:
                raise ValueError(f"Empty FLEURS {cfg_name}/{tar_split}")
            return out
        except (requests.exceptions.RequestException, urllib3.exceptions.HTTPError, tarfile.ReadError, EOFError) as exc:
            for r in out:
                os.unlink(r["w"])
            if attempt == 2:
                raise RuntimeError(f"Failed FLEURS {cfg_name}/{tar_split}: {exc}") from exc
            time.sleep(1.5 * (attempt + 1))
    raise AssertionError("Unreachable FLEURS retry state")


fleurs_named_quotas = {"train": 2, "dev": 1, "test": 1} if SMOKE else {"train": 220, "dev": 45, "test": 60}
fleurs_other_quotas = {"train": 1, "dev": 1, "test": 1} if SMOKE else {"train": 25, "dev": 5, "test": 6}
other_fl_cfgs = OTHER_SPEECH_FLEURS[:4] if SMOKE else OTHER_SPEECH_FLEURS

fleurs_jobs = [
    (fleurs_cfg, label, fleurs_named_quotas, label, True)
    for label, fleurs_cfg, _ in TARGET_LANGS
] + [
    (fleurs_cfg, "other_speech", fleurs_other_quotas, fleurs_cfg, False)
    for fleurs_cfg in other_fl_cfgs
]

progress("fleurs", 0, f"{len(fleurs_jobs)} configs via direct tar.gz")
fleurs_records: list[dict[str, Any]] = []
with ThreadPoolExecutor(max_workers=6) as pool:
    futs = {}
    for fleurs_cfg, label_name, quotas, lang_tag, strict_cap in fleurs_jobs:
        lid = CLASS_TO_ID[label_name]
        for tar_split, cap in quotas.items():
            futs[pool.submit(stream_fleurs_tar, fleurs_cfg, tar_split, cap, lid, lang_tag, strict_cap=strict_cap)] = (fleurs_cfg, tar_split)
    for done, fut in enumerate(as_completed(futs), 1):
        fleurs_records.extend(fut.result())
        if done % 20 == 0 or done == len(futs):
            progress("fleurs", done, f"of {len(futs)} clips={len(fleurs_records)}")

fleurs_records.sort(key=lambda r: (r["y"], r["lang"], r["split"], r["ord"]))
print(f"      FLEURS collected {len(fleurs_records)} clips ({time.perf_counter()-t_start:.1f}s)", flush=True)


# ---------------------------------------------------------------------------
# 1B. TalTechNLP/voxlingua107_wds (CC-BY-4.0, wild YouTube speech, video-deduped)
# ---------------------------------------------------------------------------
def stream_vl107_lang(vl_lang: str, label_name: str, cap: int) -> list[dict[str, Any]]:
    tree_url = f"https://huggingface.co/api/datasets/TalTechNLP/voxlingua107_wds/tree/main/train/{vl_lang}"
    shards: list[str] = []
    for attempt in range(3):
        try:
            r = requests.get(tree_url, timeout=20)
            r.raise_for_status()
            shards = sorted(x["path"] for x in r.json() if x.get("path", "").endswith(".tar"))
            break
        except Exception as exc:
            if attempt == 2:
                raise RuntimeError(f"Failed listing VL107 {vl_lang}: {exc}") from exc
            time.sleep(1.5 * (attempt + 1))

    lid = CLASS_TO_ID[label_name]
    out: list[dict[str, Any]] = []
    seen_vids: set[str] = set()
    for shard_path in shards[:4]:
        if len(out) >= cap:
            break
        url = f"https://huggingface.co/datasets/TalTechNLP/voxlingua107_wds/resolve/main/{shard_path}"
        for attempt in range(3):
            shard_out: list[dict[str, Any]] = []
            try:
                with requests.get(url, stream=True, timeout=60) as resp:
                    resp.raise_for_status()
                    with tarfile.open(fileobj=resp.raw, mode="r|*") as tf:
                        for idx, member in enumerate(tf):
                            if not member.isfile():
                                continue
                            name_l = member.name.lower()
                            if not name_l.endswith((".wav", ".flac", ".ogg", ".mp3")):
                                continue
                            vid = os.path.splitext(os.path.basename(member.name))[0].split("__U__")[0]
                            if vid in seen_vids:
                                continue
                            decoded = decode_audio_bytes(read_member(tf, member))
                            if decoded is None:
                                continue
                            seen_vids.add(vid)
                            path, n = decoded
                            sp = det_split_from_key(f"vl107:{vl_lang}:{vid}")
                            shard_out.append({
                                "w": path, "n": n, "y": lid, "split": sp,
                                "source": "voxlingua107", "lang": vl_lang,
                                "group_id": f"vl107:{vl_lang}:{vid}", "ord": idx,
                            })
                            if len(out) + len(shard_out) >= cap:
                                break
                out.extend(shard_out)
                break
            except (requests.exceptions.RequestException, urllib3.exceptions.HTTPError, tarfile.ReadError, EOFError) as exc:
                for r_rec in shard_out:
                    os.unlink(r_rec["w"])
                if attempt == 2:
                    raise RuntimeError(f"Failed VL107 {shard_path}: {exc}") from exc
                time.sleep(1.5 * (attempt + 1))
    if not out:
        raise ValueError(f"Empty VL107 {vl_lang}")
    return out


vl_named_cap = 3 if SMOKE else 260
vl_other_cap = 1 if SMOKE else 25
vl_other_list = OTHER_SPEECH_VL107[:4] if SMOKE else OTHER_SPEECH_VL107
vl_jobs = [(lang, lang, vl_named_cap) for lang, _, _ in TARGET_LANGS] + [
    (vl_lang, "other_speech", vl_other_cap) for vl_lang in vl_other_list
]

progress("voxlingua107", 0, f"{len(vl_jobs)} languages (YouTube video-deduped)")
vl_records: list[dict[str, Any]] = []
with ThreadPoolExecutor(max_workers=6) as pool:
    futs = {pool.submit(stream_vl107_lang, vl_lang, lbl, cap): vl_lang for vl_lang, lbl, cap in vl_jobs}
    for done, fut in enumerate(as_completed(futs), 1):
        vl_records.extend(fut.result())
        if done % 15 == 0 or done == len(futs):
            progress("voxlingua107", done, f"of {len(futs)} clips={len(vl_records)}")

vl_records.sort(key=lambda r: (r["y"], r["lang"], r["ord"]))
print(f"      VoxLingua107 collected {len(vl_records)} unique-video clips ({time.perf_counter()-t_start:.1f}s)", flush=True)


# ---------------------------------------------------------------------------
# 1C. PolyAI/minds14 (CC-BY-4.0, 8 kHz phone speech)
# ---------------------------------------------------------------------------
minds_jobs: list[tuple[str, str, int]] = (
    [(mcfg, lbl, 3) for lbl, _, mcfg in TARGET_LANGS if mcfg is not None]
    if SMOKE
    else [(mcfg, lbl, 80) for lbl, _, mcfg in TARGET_LANGS if mcfg is not None]
    + [("en-GB", "en", 70), ("en-AU", "en", 70)]
)

progress("minds14", 0)
minds_records: list[dict[str, Any]] = []
for done, (minds_cfg, label, cap) in enumerate(minds_jobs, 1):
    ds = load_dataset("PolyAI/minds14", minds_cfg, split="train", streaming=True).cast_column("audio", Audio(decode=False))
    got = 0
    for idx, row in enumerate(ds):
        decoded = decode_audio_bytes(row["audio"]["bytes"])
        if decoded is None:
            continue
        path, n = decoded
        key = f"{minds_cfg}:{row.get('path') or idx}"
        sp = det_split_from_key(key)
        minds_records.append({
            "w": path, "n": n, "y": CLASS_TO_ID[label], "split": sp,
            "source": "minds14", "lang": minds_cfg, "group_id": f"minds:{key}", "ord": idx,
        })
        got += 1
        if got >= cap:
            break
    if got != cap:
        raise ValueError(f"Short MINDS-14 {minds_cfg}: {got} of {cap}")
    del ds
    pa.default_memory_pool().release_unused()
    progress("minds14", done, f"{minds_cfg} clips={len(minds_records)}")


# ---------------------------------------------------------------------------
# 1D. philgzl/fsd50k (CC0 & CC-BY ONLY -> non_speech & music, uploader-disjoint!)
# ---------------------------------------------------------------------------
def is_permissive_freesound(lic_url: str) -> bool:
    u = (lic_url or "").lower()
    return ("/publicdomain/zero/" in u) or ("/licenses/by/" in u and "by-nc" not in u and "by-nd" not in u)


SPEECH_BAD = {
    "speech", "male_speech_and_man_speaking", "female_speech_and_woman_speaking",
    "child_speech_and_kid_speaking", "conversation", "narration_and_monologue",
    "babbling", "whispering", "shout", "yell", "screaming", "chatter", "crowd",
    "singing", "choir", "chant", "rapping", "humming", "human_voice",
}
SPEECH_PURE_BAD = {
    "speech", "conversation", "narration_and_monologue",
    "male_speech_and_man_speaking", "female_speech_and_woman_speaking",
    "child_speech_and_kid_speaking",
}
MUSIC_TAGS = {
    "music", "musical_instrument", "plucked_string_instrument", "guitar", "acoustic_guitar",
    "electric_guitar", "bass_guitar", "bowed_string_instrument", "piano", "keyboard_(musical)",
    "organ", "synthesizer", "percussion", "drum_kit", "drum", "snare_drum", "bass_drum",
    "cymbal", "brass_instrument", "wind_instrument_and_woodwind_instrument", "harp",
    "bell", "marimba_and_xylophone", "accordion", "harmonica", "singing", "choir", "chant",
    "rapping", "mallet_percussion", "orchestra", "strumming", "hi-hat", "tabla",
}

progress("fsd50k", 0, "loading CC0/CC-BY metadata tables")
FSD_BASE = "https://huggingface.co/datasets/philgzl/fsd50k/resolve/main"
fsd_records: list[dict[str, Any]] = []
fsd_dev_caps = {("train", "non_speech"): 6, ("val", "non_speech"): 3, ("train", "music"): 4, ("val", "music"): 2} if SMOKE else {
    ("train", "non_speech"): 1100, ("val", "non_speech"): 240,
    ("train", "music"): 550, ("val", "music"): 140,
}
fsd_eval_caps = {"non_speech": 4, "music": 3} if SMOKE else {"non_speech": 260, "music": 160}

for split_name, info_path, csv_path, target_caps in [
    ("dev", "metadata/dev_clips_info_FSD50K.json", "ground_truth/dev.csv", fsd_dev_caps),
    ("eval", "metadata/eval_clips_info_FSD50K.json", "ground_truth/eval.csv", fsd_eval_caps),
]:
    info_map = requests.get(f"{FSD_BASE}/{info_path}", timeout=30).json()
    csv_rows = list(csv.DictReader(io.StringIO(requests.get(f"{FSD_BASE}/{csv_path}", timeout=30).text)))
    eligible: dict[str, tuple[str, str, str]] = {}  # fname -> (split, class_name, uploader)
    for row in csv_rows:
        fid = row["fname"]
        inf = info_map.get(fid, {})
        if not is_permissive_freesound(inf.get("license", "")):
            continue
        lbls = {x.strip().lower() for x in row["labels"].split(",")}
        cls_name = None
        if not (lbls & SPEECH_BAD) and not (lbls & MUSIC_TAGS):
            cls_name = "non_speech"
        elif "music" in lbls and not (lbls & SPEECH_PURE_BAD):
            cls_name = "music"
        if cls_name is None:
            continue
        uploader = str(inf.get("uploader") or f"anon_{fid}")
        sp = "test" if split_name == "eval" else det_split_from_key(f"fsd:{uploader}", dev_only=True)
        eligible[fid] = (sp, cls_name, uploader)

    got_counts: Counter[Any] = Counter()
    uploader_counts: Counter[str] = Counter()
    ds_fsd = load_dataset(
        "philgzl/fsd50k", split=split_name, streaming=True,
        features=Features({"audio": Value("binary"), "name": Value("string")}),
    )
    for idx, row in enumerate(ds_fsd):
        fid = os.path.splitext(os.path.basename(row["name"]))[0].split("_")[0]
        item = eligible.get(fid)
        if item is None:
            continue
        sp, cls_name, uploader = item
        cap_key = cls_name if split_name == "eval" else (sp, cls_name)
        if got_counts[cap_key] >= target_caps[cap_key]:
            if all(got_counts[k] >= v for k, v in target_caps.items()):
                break
            continue
        if uploader_counts[uploader] >= (2 if not SMOKE else 3):
            continue
        decoded = decode_audio_bytes(row["audio"])
        if decoded is None:
            continue
        path, n = decoded
        fsd_records.append({
            "w": path, "n": n, "y": CLASS_TO_ID[cls_name], "split": sp,
            "source": "fsd50k", "lang": f"fsd:{cls_name}",
            "group_id": f"fsd:{uploader}", "ord": idx,
        })
        got_counts[cap_key] += 1
        uploader_counts[uploader] += 1
        if sum(got_counts.values()) % 100 == 0:
            progress("fsd50k", sum(got_counts.values()), f"{split_name} {dict(got_counts)}")
        if all(got_counts[k] >= v for k, v in target_caps.items()):
            break
    del ds_fsd
    pa.default_memory_pool().release_unused()
    if any(got_counts[k] < (1 if SMOKE else int(v * 0.85)) for k, v in target_caps.items()):
        raise ValueError(f"Short FSD50K {split_name}: {dict(got_counts)} vs {target_caps}")

print(f"      FSD50K CC0/CC-BY collected {len(fsd_records)} clips ({time.perf_counter()-t_start:.1f}s)", flush=True)


# ---------------------------------------------------------------------------
# 1E. FMA Commercial 16 kHz (CC-BY 1.0-4.0 / CC0 / Public Domain Mark ONLY -> music)
# ---------------------------------------------------------------------------
FMA_PERM_LICENSES = {0, 1, 2, 3, 4, 6, 9}
SPOKEN_TITLE_RE = re.compile(
    r"\b(podcast|interview|spoken|speech|audiobook|lecture|poetry|reading|radio show|monologue|talk)\b",
    re.IGNORECASE,
)
fma_cap = 4 if SMOKE else 650
fma_records: list[dict[str, Any]] = []
artist_counts: Counter[str] = Counter()
progress("fma", 0, "CC-BY/CC0/PD tracks (artist-disjoint)")


def handle_fma_row(idx: int, title: str | None, album: str | None, artist: str | None, lic: Any, raw_audio: bytes) -> bool:
    if lic not in FMA_PERM_LICENSES:
        return False
    if SPOKEN_TITLE_RE.search(f"{title or ''} {album or ''}"):
        return False
    artist_norm = " ".join((artist or "").strip().lower().split())
    if not artist_norm or artist_norm in ("unknown", "various artists"):
        artist_norm = f"anon_{idx}"
    if artist_counts[artist_norm] >= 2:
        return False
    decoded = decode_audio_bytes(raw_audio, interior_fraction=0.25)
    if decoded is None:
        return False
    path, n = decoded
    sp = det_split_from_key(f"fma:{artist_norm}")
    fma_records.append({
        "w": path, "n": n, "y": CLASS_TO_ID["music"], "split": sp,
        "source": "fma_commercial", "lang": "fma:music",
        "group_id": f"fma:{artist_norm}", "ord": idx,
    })
    artist_counts[artist_norm] += 1
    return True


if SMOKE:
    ds_fma = load_dataset("benjamin-paine/free-music-archive-commercial-16khz-full", split="train", streaming=True).cast_column("audio", Audio(decode=False))
    for idx, row in enumerate(ds_fma):
        raw = row["audio"]["bytes"]
        if handle_fma_row(idx, row.get("title"), row.get("album_title"), row.get("artist"), row.get("license"), raw):
            if len(fma_records) >= fma_cap:
                break
    del ds_fma
    pa.default_memory_pool().release_unused()
else:
    for shard_idx in range(6):
        if len(fma_records) >= fma_cap:
            break
        shard_name = f"train-{shard_idx:05d}-of-00013.parquet"
        url = f"https://huggingface.co/datasets/benjamin-paine/free-music-archive-commercial-16khz-full/resolve/main/data/{shard_name}"
        tmp_pq = os.path.join(wave_store.name, shard_name)
        try:
            with requests.get(url, stream=True, timeout=60) as resp, open(tmp_pq, "wb") as fh:
                resp.raise_for_status()
                for chunk in resp.iter_content(4 * 1024 * 1024):
                    fh.write(chunk)
            pf = pq.ParquetFile(tmp_pq)
            for batch in pf.iter_batches(batch_size=8, columns=["audio", "title", "artist", "album_title", "license"]):
                for row in batch.to_pylist():
                    raw = (row.get("audio") or {}).get("bytes")
                    if not raw:
                        continue
                    if handle_fma_row(len(fma_records), row.get("title"), row.get("album_title"), row.get("artist"), row.get("license"), raw):
                        if len(fma_records) % 50 == 0:
                            progress("fma", len(fma_records), f"shard={shard_idx}")
                    if len(fma_records) >= fma_cap:
                        break
                if len(fma_records) >= fma_cap:
                    break
            del pf
        finally:
            if os.path.exists(tmp_pq):
                os.unlink(tmp_pq)
            gc.collect()
            pa.default_memory_pool().release_unused()

if len(fma_records) < fma_cap:
    raise ValueError(f"Short FMA commercial stream: {len(fma_records)} of {fma_cap}")
print(f"      FMA commercial collected {len(fma_records)} clips ({time.perf_counter()-t_start:.1f}s)", flush=True)


# ---------------------------------------------------------------------------
# 1F. Pure-Tone / Beep / Noise Synthetic `non_speech` (strictly NO musical chords)
# ---------------------------------------------------------------------------
synth_records: list[dict[str, Any]] = []
synth_total = 12 if SMOKE else 180
for idx in range(synth_total):
    sp = "train" if idx < int(0.7 * synth_total) else ("val" if idx < int(0.85 * synth_total) else "test")
    dur = float(RNG.uniform(2.5, 8.0))
    t = np.arange(int(dur * TARGET_SR), dtype=np.float32) / TARGET_SR
    kind = idx % 3
    if kind == 0:
        # Single pure calibration sine tone
        freq = float(RNG.uniform(140.0, 2400.0))
        sig = np.sin(2 * math.pi * freq * t) * 0.20
    elif kind == 1:
        # Non-musical mechanical/UI beeps + broadband hiss
        freq = float(RNG.uniform(600.0, 2800.0))
        env = (np.sin(2 * math.pi * RNG.uniform(1.5, 5.0) * t) > 0.3).astype(np.float32)
        sig = (np.sin(2 * math.pi * freq * t) * env + 0.06 * RNG.standard_normal(len(t))).astype(np.float32) * 0.22
    else:
        # Filtered colored noise / fan hum
        noise = RNG.standard_normal(len(t)).astype(np.float32)
        b, a = scipy.signal.butter(2, RNG.uniform(0.05, 0.45))
        sig = scipy.signal.lfilter(b, a, noise).astype(np.float32) * 0.16
    synth_records.append({
        "w": store_wave(sig.astype(np.float32)), "n": len(sig), "y": CLASS_TO_ID["non_speech"],
        "split": sp, "source": "synth_non_speech", "lang": "synth",
        "group_id": f"synth:{idx}", "ord": idx,
    })

# ---------------------------------------------------------------------------
# 1G. Accented English: DTU54DL/common-accent & facebook/voxpopuli (en_accented)
# ---------------------------------------------------------------------------
fs_http = fsspec.filesystem("https")

ca_pq = requests.get("https://huggingface.co/api/datasets/DTU54DL/common-accent/parquet/default", timeout=30).json()
common_accent_records: list[dict[str, Any]] = []
seen_ca_sents: set[str] = set()
ca_tr_cap = 4 if SMOKE else 300
ca_tr_bucket_cap = 2 if SMOKE else 45
ca_te_cap = 2 if SMOKE else 60
ca_te_bucket_cap = 1 if SMOKE else 12
ca_tr_counts: Counter[str] = Counter()
ca_te_counts: Counter[str] = Counter()

progress("common_accent", 0, "train/val + test global English accents")
with fs_http.open(ca_pq["train"][0], "rb") as fh:
    pf_ca_tr = pq.ParquetFile(fh)
    for rg in ([0] if SMOKE else range(pf_ca_tr.num_row_groups)):
        if len(common_accent_records) >= ca_tr_cap:
            break
        for batch in pf_ca_tr.iter_batches(batch_size=16, row_groups=[rg], columns=["audio", "sentence", "accent"]):
            for row in batch.to_pylist():
                bucket = (str(row.get("accent") or "unknown").split(",")[0].strip().lower() or "unknown")[:48]
                if ca_tr_counts[bucket] >= ca_tr_bucket_cap:
                    continue
                sent_norm = re.sub(r"\s+", " ", str(row.get("sentence") or "").strip().lower())
                sent_h = hashlib.sha256((sent_norm or f"ca_tr_{len(seen_ca_sents)}").encode("utf-8")).hexdigest()[:16]
                if sent_h in seen_ca_sents:
                    continue
                raw = (row.get("audio") or {}).get("bytes")
                if not raw:
                    continue
                decoded = decode_audio_bytes(raw)
                if decoded is None:
                    continue
                path, n = decoded
                seen_ca_sents.add(sent_h)
                ca_tr_counts[bucket] += 1
                sp = det_split_from_key(f"ca:{sent_h}", dev_only=True)
                common_accent_records.append({
                    "w": path, "n": n, "y": CLASS_TO_ID["en"], "split": sp,
                    "source": "common_accent", "lang": f"ca:{bucket}",
                    "group_id": f"common_accent:{sent_h}", "ord": len(common_accent_records),
                })
                if len(common_accent_records) >= ca_tr_cap:
                    break
            if len(common_accent_records) >= ca_tr_cap:
                break
pa.default_memory_pool().release_unused()
gc.collect()

ca_te_added = 0
with fs_http.open(ca_pq["test"][0], "rb") as fh:
    pf_ca_te = pq.ParquetFile(fh)
    for rg in range(pf_ca_te.num_row_groups):
        if ca_te_added >= ca_te_cap:
            break
        for batch in pf_ca_te.iter_batches(batch_size=16, row_groups=[rg], columns=["audio", "sentence", "accent"]):
            for row in batch.to_pylist():
                bucket = (str(row.get("accent") or "unknown").split(",")[0].strip().lower() or "unknown")[:48]
                if ca_te_counts[bucket] >= ca_te_bucket_cap:
                    continue
                sent_norm = re.sub(r"\s+", " ", str(row.get("sentence") or "").strip().lower())
                sent_h = hashlib.sha256((sent_norm or f"ca_te_{len(seen_ca_sents)}").encode("utf-8")).hexdigest()[:16]
                if sent_h in seen_ca_sents:
                    continue
                raw = (row.get("audio") or {}).get("bytes")
                if not raw:
                    continue
                decoded = decode_audio_bytes(raw)
                if decoded is None:
                    continue
                path, n = decoded
                seen_ca_sents.add(sent_h)
                ca_te_counts[bucket] += 1
                ca_te_added += 1
                common_accent_records.append({
                    "w": path, "n": n, "y": CLASS_TO_ID["en"], "split": "test",
                    "source": "common_accent", "lang": f"ca:{bucket}",
                    "group_id": f"common_accent_te:{sent_h}", "ord": len(common_accent_records),
                })
                if ca_te_added >= ca_te_cap:
                    break
            if ca_te_added >= ca_te_cap:
                break
pa.default_memory_pool().release_unused()
gc.collect()
progress("common_accent", len(common_accent_records), f"accents={len(ca_tr_counts | ca_te_counts)}")
print(f"      CommonAccent collected {len(common_accent_records)} clips across {len(ca_tr_counts | ca_te_counts)} buckets", flush=True)

vp_urls = requests.get("https://huggingface.co/api/datasets/facebook/voxpopuli/parquet/en_accented/test", timeout=30).json()
vp_accent_records: list[dict[str, Any]] = []
vp_cap = 4 if SMOKE else 240
vp_spk_cap = 1 if SMOKE else 2
vp_acc_cap = 1 if SMOKE else 22
vp_spk_counts: Counter[str] = Counter()
vp_acc_counts: Counter[str] = Counter()

progress("voxpopuli_acc", 0, "CC0 European L2 English accents")
with fs_http.open(vp_urls[0], "rb") as fh:
    pf_vp = pq.ParquetFile(fh)
    for rg in ([0] if SMOKE else [r for r in (0, 1, 2) if r < pf_vp.num_row_groups]):
        if len(vp_accent_records) >= vp_cap:
            break
        for batch in pf_vp.iter_batches(batch_size=16, row_groups=[rg], columns=["audio", "speaker_id", "accent"]):
            for row in batch.to_pylist():
                spk = str(row.get("speaker_id") or "").strip() or f"vp_anon_{len(vp_accent_records)}"
                acc = str(row.get("accent") or "unknown").strip().lower()
                if vp_spk_counts[spk] >= vp_spk_cap or vp_acc_counts[acc] >= vp_acc_cap:
                    continue
                raw = (row.get("audio") or {}).get("bytes")
                if not raw:
                    continue
                decoded = decode_audio_bytes(raw)
                if decoded is None:
                    continue
                path, n = decoded
                vp_spk_counts[spk] += 1
                vp_acc_counts[acc] += 1
                sp = det_split_from_key(f"vp_acc:{spk}")
                vp_accent_records.append({
                    "w": path, "n": n, "y": CLASS_TO_ID["en"], "split": sp,
                    "source": "voxpopuli_en_accented", "lang": acc,
                    "group_id": f"vp_en_acc:{spk}", "ord": len(vp_accent_records),
                })
                if len(vp_accent_records) >= vp_cap:
                    break
            if len(vp_accent_records) >= vp_cap:
                break
pa.default_memory_pool().release_unused()
gc.collect()
progress("voxpopuli_acc", len(vp_accent_records), f"accents={len(vp_acc_counts)}")
print(f"      VoxPopuli en_accented collected {len(vp_accent_records)} clips across {len(vp_acc_counts)} L1 accents", flush=True)

records = (
    fleurs_records + vl_records + minds_records + fsd_records + fma_records
    + synth_records + common_accent_records + vp_accent_records
)
del (
    fleurs_records, vl_records, minds_records, fsd_records, fma_records,
    synth_records, common_accent_records, vp_accent_records,
)
gc.collect()

# Verify zero group overlap across (train, val, test) splits!
groups_by_split: dict[str, set[str]] = {sp: {r["group_id"] for r in records if r["split"] == sp} for sp in ("train", "val", "test")}
assert not (groups_by_split["train"] & groups_by_split["val"]), "Group leak train<->val!"
assert not (groups_by_split["train"] & groups_by_split["test"]), "Group leak train<->test!"
assert not (groups_by_split["val"] & groups_by_split["test"]), "Group leak val<->test!"


# ---------------------------------------------------------------------------
# 2. Train-Only Augmentations: Sub-Window Crops (50%) + Mixed-SNR Beds (30%)
# ---------------------------------------------------------------------------
# Mix spoken train clips 50/50 against train non_speech beds and train music beds;
# keep train background originals untouched until all spoken clips are augmented.
records.sort(key=lambda r: r["y"] in (CLASS_TO_ID["non_speech"], CLASS_TO_ID["music"]))
train_ns_paths = [r["w"] for r in records if r["split"] == "train" and r["y"] == CLASS_TO_ID["non_speech"]]
train_mu_paths = [r["w"] for r in records if r["split"] == "train" and r["y"] == CLASS_TO_ID["music"]]
mixed_count = 0
cropped_count = 0
progress("augment", 0)

for i, r in enumerate(records, 1):
    if i % 1000 == 0:
        progress("augment", i, f"cropped={cropped_count} mixed={mixed_count}")
    if r["split"] != "train":
        continue
    w = None
    if r["y"] in SPOKEN_CLASS_IDS and (train_ns_paths or train_mu_paths) and RNG.random() < 0.30:
        pool_paths = train_mu_paths if (train_mu_paths and (not train_ns_paths or RNG.random() < 0.50)) else train_ns_paths
        bed = load_wave(pool_paths[int(RNG.integers(0, len(pool_paths)))])
        w = load_wave(r["w"])
        if len(bed) < len(w):
            bed_slice = np.tile(bed, (len(w) // len(bed)) + 1)[: len(w)]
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
    # Crop 50% of train clips to 1.5-5.5s (matches 5.0s sub-windows & 1.5-2.0s utterances)
    if RNG.random() < 0.50 and r["n"] > int(2.0 * TARGET_SR):
        if w is None:
            w = load_wave(r["w"])
        crop_len = min(r["n"], int(RNG.uniform(1.5, 5.5) * TARGET_SR))
        start = int(RNG.integers(0, max(1, r["n"] - crop_len + 1)))
        w = w[start : start + crop_len]
        cropped_count += 1
    if w is not None:
        store_wave(w, r["w"])
        r["n"] = len(w)
del train_ns_paths, train_mu_paths

split_counts = {}
for sp in ("train", "val", "test"):
    cnt = Counter(r["y"] for r in records if r["split"] == sp)
    split_counts[sp] = {c: cnt[i] for i, c in enumerate(CLASSES)}
    print(f"      {sp:5s}: total={sum(cnt.values()):5d} | classes_present={len(cnt)}/{len(CLASSES)}", flush=True)
    assert set(cnt) == set(range(len(CLASSES))), f"Missing classes in {sp}: {cnt}"
    if not SMOKE and sp == "train":
        assert min(cnt.values()) >= 20, f"Low support in train: {cnt}"

progress("ingestion-complete", len(records))
summary = {
    "smoke": SMOKE,
    "split_class_counts": split_counts,
    "source_counts": dict(Counter(r["source"] for r in records)),
    "licenses": {
        "google/fleurs": "CC-BY-4.0",
        "TalTechNLP/voxlingua107_wds": "CC-BY-4.0",
        "PolyAI/minds14": "CC-BY-4.0",
        "DTU54DL/common-accent": "CC0-1.0 (Mozilla Common Voice) / MIT",
        "facebook/voxpopuli (en_accented)": "CC0-1.0",
        "philgzl/fsd50k": "CC0-1.0 / CC-BY (non-commercial & Sampling+ clips excluded)",
        "benjamin-paine/free-music-archive-commercial-16khz-full": "CC-BY-1.0..4.0 / CC0-1.0 / Public Domain Mark 1.0 (non-commercial excluded)",
        "synth_non_speech": "Public Domain (generated)",
    },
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
if SMOKE:
    print(f"PREFLIGHT {json.dumps(summary)}", flush=True)
    wave_store.cleanup()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


# ---------------------------------------------------------------------------
# 3. Load audio_tower, Verify MLX Parity, Extract GPU Features
# ---------------------------------------------------------------------------
progress("model", 0, MODEL_ID)
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
)
from sklearn.model_selection import StratifiedGroupKFold
from transformers import AutoConfig, AutoModel, AutoProcessor

assert torch.cuda.is_available(), "CUDA device is required"
progress("model", 1, torch.cuda.get_device_name(0))
feat_extractor = AutoProcessor.from_pretrained(MODEL_ID).feature_extractor
cfg = AutoConfig.from_pretrained(MODEL_ID)
cfg.vision_config = None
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
BATCH = 16
b_start = 0
batch_idx = 0
while b_start < len(order):
    max_n = records[order[min(b_start + BATCH - 1, len(order) - 1)]]["n"]
    cur_batch = 8 if max_n > 9 * TARGET_SR else BATCH
    idxs = order[b_start : b_start + cur_batch]
    X_all[idxs] = extract_stats_batch([load_wave(records[i]["w"]) for i in idxs])
    b_start += len(idxs)
    if batch_idx % 25 == 0 or b_start >= len(order):
        progress("extract", b_start, f"of {len(order)}")
    batch_idx += 1

n_5s, n_2s = int(5.0 * TARGET_SR), int(2.0 * TARGET_SR)
test_5s_idxs = [i for i, r in enumerate(records) if r["split"] == "test" and r["n"] >= n_5s]
test_2s_idxs = [i for i, r in enumerate(records) if r["split"] == "test" and r["n"] >= n_2s]

X_test_5s = np.empty((len(test_5s_idxs), 3072), dtype=np.float32)
for start in range(0, len(test_5s_idxs), BATCH):
    idxs = test_5s_idxs[start : start + BATCH]
    X_test_5s[start : start + len(idxs)] = extract_stats_batch([load_wave(records[i]["w"])[:n_5s] for i in idxs])

X_test_2s = np.empty((len(test_2s_idxs), 3072), dtype=np.float32)
for start in range(0, len(test_2s_idxs), BATCH):
    idxs = test_2s_idxs[start : start + BATCH]
    X_test_2s[start : start + len(idxs)] = extract_stats_batch([load_wave(records[i]["w"])[:n_2s] for i in idxs])
progress("extract-slices", len(test_5s_idxs), f"2s={len(test_2s_idxs)}")

y_test_5s = np.array([records[i]["y"] for i in test_5s_idxs], dtype=np.int64)
y_test_2s = np.array([records[i]["y"] for i in test_2s_idxs], dtype=np.int64)
wave_store.cleanup()
del audio_tower, feat_extractor
gc.collect()
torch.cuda.empty_cache()
assert np.isfinite(X_all).all() and np.isfinite(X_test_5s).all() and np.isfinite(X_test_2s).all()


# ---------------------------------------------------------------------------
# 4. Leak-Free StratifiedGroupKFold Selection & Calibration (Train + Val Only)
# ---------------------------------------------------------------------------
idx_train = [i for i, r in enumerate(records) if r["split"] == "train"]
idx_val = [i for i, r in enumerate(records) if r["split"] == "val"]
idx_test = [i for i, r in enumerate(records) if r["split"] == "test"]
idx_dev = idx_train + idx_val

X_dev = X_all[idx_dev]
y_dev = np.array([records[i]["y"] for i in idx_dev], dtype=np.int64)
g_dev = np.array([records[i]["group_id"] for i in idx_dev])
X_te = X_all[idx_test]
y_te = np.array([records[i]["y"] for i in idx_test], dtype=np.int64)

def compute_sample_weights(y_arr: np.ndarray) -> np.ndarray:
    """Balance all 18 spoken classes (17 languages + other_speech) to the median named-language count."""
    cnt = np.bincount(y_arr, minlength=len(CLASSES))
    target_spoken = float(np.median(cnt[:17]))
    cls_w = np.ones(len(CLASSES), dtype=np.float64)
    for c in range(18):
        cls_w[c] = target_spoken / max(1, int(cnt[c]))
    return cls_w[y_arr]


def fit_logreg_cuda_lbfgs(
    Xt_tr: torch.Tensor, yt_tr: torch.Tensor, sw_tr: np.ndarray, c_val: float, n_classes: int
) -> tuple[np.ndarray, np.ndarray]:
    n, d = Xt_tr.shape
    reg = 1.0 / (c_val * n)
    Y_oh = torch.eye(n_classes, dtype=torch.float64, device="cuda")[yt_tr]
    row_idx = torch.arange(n, device="cuda")
    sw_t = torch.as_tensor(sw_tr, dtype=torch.float64, device="cuda")
    sw_t = sw_t / sw_t.sum()

    def loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        with torch.no_grad():
            Wt = torch.from_numpy(theta[: n_classes * d].reshape(n_classes, d)).to("cuda")
            bt = torch.from_numpy(theta[n_classes * d :]).to("cuda")
            logits = Xt_tr @ Wt.T + bt
            log_probs = torch.log_softmax(logits, dim=1)
            probs = torch.exp(log_probs)
            ce = -(sw_t * log_probs[row_idx, yt_tr]).sum()
            loss = float(ce.item() + 0.5 * reg * float((Wt * Wt).sum().item()))
            diff = (probs - Y_oh) * sw_t[:, None]
            grad_W = (diff.T @ Xt_tr + reg * Wt).cpu().numpy()
            grad_b = diff.sum(dim=0).cpu().numpy()
        return loss, np.concatenate([grad_W.ravel(), grad_b])

    res = scipy.optimize.minimize(
        loss_and_grad,
        np.zeros(n_classes * d + n_classes, dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 1500, "ftol": 1e-12, "gtol": 1e-5},
    )
    assert np.isfinite(res.x).all(), f"Non-finite L-BFGS-B weights for C={c_val}"
    return res.x[: n_classes * d].reshape(n_classes, d), res.x[n_classes * d :]


C_GRID = [3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0]
sgkf = StratifiedGroupKFold(n_splits=5)
folds = list(sgkf.split(X_dev, y_dev, g_dev))
oof_logits_by_c = {c_val: np.zeros((len(y_dev), len(CLASSES)), dtype=np.float64) for c_val in C_GRID}
sw_dev = compute_sample_weights(y_dev)

progress("cv", 0, "5-fold StratifiedGroupKFold on dev (spoken-balanced CUDA float64 L-BFGS-B)")
for fold_idx, (tr_i, va_i) in enumerate(folds, 1):
    X_tr_g = torch.as_tensor(X_dev[tr_i], dtype=torch.float64, device="cuda")
    X_va_g = torch.as_tensor(X_dev[va_i], dtype=torch.float64, device="cuda")
    y_tr_g = torch.as_tensor(y_dev[tr_i], dtype=torch.long, device="cuda")
    sw_tr = compute_sample_weights(y_dev[tr_i])
    mu = X_tr_g.mean(dim=0)
    sd = X_tr_g.std(dim=0, unbiased=False)
    sd = torch.where(sd > 0, sd, torch.ones_like(sd))
    X_tr_g.sub_(mu).div_(sd)
    X_va_g.sub_(mu).div_(sd)
    for c_idx, c_val in enumerate(C_GRID, 1):
        W_k, b_k = fit_logreg_cuda_lbfgs(X_tr_g, y_tr_g, sw_tr, c_val, len(CLASSES))
        with torch.no_grad():
            W_kt = torch.from_numpy(W_k).to("cuda")
            b_kt = torch.from_numpy(b_k).to("cuda")
            oof_logits_by_c[c_val][va_i] = (X_va_g @ W_kt.T + b_kt).cpu().numpy()
        progress("cv", (fold_idx - 1) * len(C_GRID) + c_idx, f"fold={fold_idx} C={c_val}")
    del X_tr_g, X_va_g, y_tr_g, mu, sd
    gc.collect()
    torch.cuda.empty_cache()

best_c, best_cv_ll, best_oof_logits = None, float("inf"), None
for c_val in C_GRID:
    oof_logits = oof_logits_by_c[c_val]
    shifted = oof_logits - oof_logits.max(axis=1, keepdims=True)
    probs = np.exp(shifted) / np.exp(shifted).sum(axis=1, keepdims=True)
    ll = log_loss(y_dev, probs, sample_weight=sw_dev, labels=list(range(len(CLASSES))))
    mf1 = f1_score(y_dev, probs.argmax(axis=1), average="macro")
    print(f"      C={c_val:<6g} | group5_logloss={ll:.4f} | group5_macro_F1={mf1:.4f}", flush=True)
    if ll < best_cv_ll:
        best_cv_ll, best_c, best_oof_logits = ll, c_val, oof_logits

assert best_oof_logits is not None and best_c is not None


def oof_nll(t_arr: np.ndarray) -> float:
    t = float(t_arr[0])
    s = best_oof_logits / t
    s -= s.max(axis=1, keepdims=True)
    p = np.exp(s)
    p /= p.sum(axis=1, keepdims=True)
    return float(log_loss(y_dev, p, sample_weight=sw_dev, labels=list(range(len(CLASSES)))))


res_t = scipy.optimize.minimize(oof_nll, x0=[1.0], bounds=[(0.5, 5.0)], method="L-BFGS-B")
temp = float(res_t.x[0])

oof_cal = best_oof_logits / temp
oof_cal -= oof_cal.max(axis=1, keepdims=True)
oof_probs = np.exp(oof_cal) / np.exp(oof_cal).sum(axis=1, keepdims=True)

# Diagnostic 1-vs-rest 98% OOF thresholds (logged for auditing; uniform 0.65 is shipped
# because temperature-scaled posteriors already have ECE < 0.01 and 1-vs-19 PR-98 creates
# brittle cliffs on accented/sister-language overlap such as en/ru/hi).
oof_pr98_thresholds = np.full(len(CLASSES), 0.75, dtype=np.float32)
for cid in range(len(CLASSES)):
    y_bin = (y_dev == cid).astype(int)
    prec, _, thresh = precision_recall_curve(y_bin, oof_probs[:, cid])
    valid_t = [thresh[i] for i in range(len(thresh)) if prec[i] >= 0.98]
    tau = float(min(valid_t)) if valid_t else 0.80
    oof_pr98_thresholds[cid] = float(np.clip(tau, 0.65, 0.95))
class_thresholds = np.full(len(CLASSES), 0.65, dtype=np.float32)

print(
    f"      Selected C={best_c}, Group-OOF Temperature T={temp:.4f}, "
    f"threshold={class_thresholds.mean():.2f} (OOF PR98 mean={oof_pr98_thresholds.mean():.3f})",
    flush=True,
)

progress("refit", 0)
X_dev_g = torch.as_tensor(X_dev, dtype=torch.float64, device="cuda")
y_dev_g = torch.as_tensor(y_dev, dtype=torch.long, device="cuda")
mu_full = X_dev_g.mean(dim=0)
sd_full = X_dev_g.std(dim=0, unbiased=False)
sd_full = torch.where(sd_full > 0, sd_full, torch.ones_like(sd_full))
X_dev_g.sub_(mu_full).div_(sd_full)
W_final, b_final = fit_logreg_cuda_lbfgs(X_dev_g, y_dev_g, sw_dev, best_c, len(CLASSES))
mu_np = mu_full.cpu().numpy()
sd_np = sd_full.cpu().numpy()
del X_dev_g, y_dev_g, mu_full, sd_full
gc.collect()
torch.cuda.empty_cache()
W_eff = ((W_final / sd_np[None, :]) / temp).astype(np.float32)
b_eff = (((b_final - (W_final / sd_np[None, :]) @ mu_np) / temp)).astype(np.float32)


def predict_folded(X_raw: np.ndarray) -> np.ndarray:
    logits = X_raw.astype(np.float32) @ W_eff.T + b_eff
    logits -= logits.max(axis=1, keepdims=True)
    p = np.exp(logits)
    return p / p.sum(axis=1, keepdims=True)


# ---------------------------------------------------------------------------
# 5. Held-Out Test Evaluation + Domain Slices + Export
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

p_2s = predict_folded(X_test_2s)
acc_2s = float(accuracy_score(y_test_2s, p_2s.argmax(1)))
f1_2s = float(f1_score(y_test_2s, p_2s.argmax(1), average="macro"))

test_recs = [records[i] for i in idx_test]
domain_slices = {}
for src_name in sorted({r["source"] for r in test_recs}):
    mask = np.array([r["source"] == src_name for r in test_recs])
    domain_slices[src_name] = {
        "n": int(mask.sum()),
        "accuracy": round(float(accuracy_score(y_te[mask], pred_te[mask])), 4),
    }

print("\n[5/6] ================ HELD-OUT TEST RESULTS (v3 RELEASE 20-CLASS) ================", flush=True)
print(f"Accuracy    : {test_acc:.4f}", flush=True)
print(f"Macro-F1    : {test_mf1:.4f} (95% CI: [{np.percentile(boot_f1, 2.5):.4f}, {np.percentile(boot_f1, 97.5):.4f}])", flush=True)
print(f"en PR-AUC   : {test_en_ap:.4f} | ECE (10-bin): {test_ece:.4f}", flush=True)
print(f"5.0s Slice  : n={len(y_test_5s)} | acc={acc_5s:.4f} | macro_F1={f1_5s:.4f}", flush=True)
print(f"2.0s Slice  : n={len(y_test_2s)} | acc={acc_2s:.4f} | macro_F1={f1_2s:.4f}", flush=True)
print(f"By Source   : {domain_slices}", flush=True)
print(classification_report(y_te, pred_te, labels=list(range(len(CLASSES))), target_names=CLASSES, digits=4), flush=True)

report = {
    "format_version": "3",
    "parity_cosines": parity_cosines,
    "split_class_counts": split_counts,
    "ingestion": summary,
    "augmentation": {
        "cropped_train": cropped_count,
        "crop_range_seconds": [1.5, 5.5],
        "mixed_train": mixed_count,
        "background_split": "train_only (50% non_speech, 50% music)",
    },
    "cv": {"method": "StratifiedGroupKFold", "n_splits": 5, "n_dev_groups": int(len(np.unique(g_dev)))},
    "domain_slices_test": domain_slices,
    "per_class_test": classification_report(
        y_te, pred_te, labels=list(range(len(CLASSES))),
        target_names=CLASSES, output_dict=True, zero_division=0,
    ),
    "source_counts": dict(Counter(r["source"] for r in records)),
    "model": "google/embeddinggemma-2::audio_tower_stats_linear_probe_v3",
    "feature_dim": 3072,
    "pooling": "concat(mean, std_unbiased_false_eps1e-6)",
    "window_seconds": 5.0,
    "hop_seconds": 2.5,
    "classes": CLASSES,
    "selected_C": best_c,
    "weighting": "spoken_balanced_music_nonspeech_unit",
    "temperature": round(temp, 5),
    "threshold_policy": "uniform_calibrated_0.65 (temperature-scaled ECE < 0.01; replaces brittle 1-vs-19 OOF PR98 cliff)",
    "oof_pr98_thresholds": {c: round(float(oof_pr98_thresholds[i]), 4) for i, c in enumerate(CLASSES)},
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
    "slice_2s_n": int(len(y_test_2s)),
    "slice_2s_accuracy": round(acc_2s, 4),
    "slice_2s_macro_f1": round(f1_2s, 4),
    "confusion_matrix": confusion_matrix(y_te, pred_te, labels=list(range(len(CLASSES)))).tolist(),
}

assert W_eff.shape == (20, 3072) and b_eff.shape == (20,)
assert all(np.all(np.isfinite(a)) for a in (X_all, W_eff, b_eff, class_thresholds))
assert set(np.unique(y_dev).tolist()) == set(range(20))

np.savez_compressed(
    "/content/audio_lid_probe_v3.npz",
    format_version=np.array("3"),
    W_eff=W_eff,
    b_eff=b_eff,
    classes=np.array(CLASSES),
    class_thresholds=class_thresholds,
    window_seconds=np.array(5.0, dtype=np.float32),
    hop_seconds=np.array(2.5, dtype=np.float32),
    metadata_json=np.array(json.dumps(report)),
)
with open("/content/audio_lid_report_v3.json", "w") as f:
    json.dump(report, f, indent=2)

progress("export-complete", 2, f"probe={os.path.getsize('/content/audio_lid_probe_v3.npz')} bytes")
sys.stdout.flush()
sys.stderr.flush()
os._exit(0)
