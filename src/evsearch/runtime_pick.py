"""Pick the fastest accurate runtime for this computer and remember it (``evsearch tune``).

On Windows and Linux evsearch installs llama.cpp with Q8 model files (about 0.9 GB).
The first run checks, on this computer's graphics card, that llama.cpp gives the same
search results as Google's PyTorch reference on a small fixed test set, and times it.
If PyTorch is installed it is timed and checked too. If it isn't, a short table of
cards we've measured estimates whether it would be worth the 5 GB download for this
library, and the result says so in ``offer``. Apple Silicon stays on MLX untested.

The choice goes in ``runtime.json`` next to evsearch's other settings, and the engine
reads it at start. It is made again when the graphics card, driver, evsearch or
llama.cpp changes, or the library's mix of files shifts a lot.

Each runtime runs in its own process, because the engine picks its backend at import.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from importlib import resources
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Optional

import numpy as np

from ._compiled import compiled_executable

CHOICE_VERSION = 1
KINDS = ("text", "image", "audio")
# Similarity floor per kind. For audio it only warns: every llama.cpp build scores about
# 0.98 on short non-speech clips on the RX 5500 XT while search results stay the same.
FLOOR = {"text": 0.995, "image": 0.995, "audio": 0.99}
FLOOR_DECIDES = {"text": True, "image": True, "audio": False}
TOP_K = 5
# Watch stores 256-dimension vectors, so the check compares at that size (and the packaged
# reference stays small).
CHECK_DIM = 256
MIN_OVERLAP = 0.9
NEAR_TIE = 0.01
# PyTorch is offered, or kept, only when it would index this library at least this much faster.
PYTORCH_MIN_GAIN = 0.25
PYTORCH_DOWNLOAD_GB = 5.2
# Below this much free graphics memory, llama.cpp runs on the CPU instead.
MIN_GPU_FREE_MIB = 1800

# PyTorch speed divided by llama.cpp Vulkan Q8 speed, per kind, on cards we've measured
# (Dec 2026 runtime tests). Matched by a piece of the card's name.
CARD_TABLE: dict[str, dict[str, Any]] = {
    "RX 5500 XT": {"torch": "rocm", "ratio": {"text": 8.1 / 5.1, "image": 0.88 / 1.02, "audio": 3.67 / 4.57}},
    "RTX 2060 SUPER": {"torch": "cuda", "ratio": {"text": 26.9 / 45.8, "image": 2.61 / 3.9, "audio": 10.1 / 7.5}},
}


def evsearch_version() -> str:
    try:
        return version("evsearch")
    except PackageNotFoundError:
        return "unknown"


# --- saved choice --------------------------------------------------------------------------------

def choice_path() -> Path:
    from .llama_runtime import data_dir

    return data_dir() / "runtime.json"


def load_choice() -> Optional[dict[str, Any]]:
    try:
        data = json.loads(choice_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("version") != CHOICE_VERSION:
        return None
    return data


def save_choice(choice: dict[str, Any]) -> Path:
    from .watch_settings import atomic_write_json

    path = choice_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, choice)
    return path


# An engine picked by hand (in the app's setup). Kept beside the check's own result, so a later
# check doesn't undo it.
ENGINES = {"llama-gpu": "llama.cpp on the graphics card", "llama-cpu": "llama.cpp on the processor",
           "torch": "PyTorch"}


def pick_path() -> Path:
    from .llama_runtime import data_dir

    return data_dir() / "engine.json"


def load_pick() -> Optional[str]:
    try:
        engine = json.loads(pick_path().read_text(encoding="utf-8")).get("engine")
    except (OSError, ValueError, AttributeError):
        return None
    return engine if engine in ENGINES else None


def save_pick(engine: Optional[str]) -> None:
    """Remember a hand pick, or forget it (None) and go back to what the check picked."""
    from .watch_settings import atomic_write_json

    if engine is None:
        pick_path().unlink(missing_ok=True)
        return
    if engine not in ENGINES:
        raise ValueError(f"engine must be one of: {', '.join(ENGINES)}")
    pick_path().parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(pick_path(), {"engine": engine})


def describe_choice(choice: Optional[dict[str, Any]] = None) -> str:
    """One line for ``evsearch info`` and Settings, such as "llama.cpp Vulkan Q8_0 on ...: text 46/s"."""
    from .llama_runtime import LLAMA_BUILD

    if choice is None and (picked := load_pick()):
        return f"{ENGINES[picked]} (picked in setup)"
    choice = choice if choice is not None else load_choice()
    if not choice:
        return f"llama.cpp {LLAMA_BUILD} (not checked on this computer yet)"
    if choice.get("runtime") == "torch":
        t = choice.get("torch") or {}
        return f"PyTorch ({t.get('device', 'GPU')}): {_speeds_text(t.get('speeds'))}"
    ll = choice.get("llama") or {}
    files = ll.get("files") or {}
    where = ll.get("device") or ("CPU" if ll.get("flavor") == "cpu" else "GPU")
    return (f"llama.cpp {LLAMA_BUILD} {str(ll.get('flavor', 'vulkan')).capitalize()} "
            f"{files.get('model', 'Q8_0')} on {where}: {_speeds_text(ll.get('speeds'))}")


def _speeds_text(speeds: Any) -> str:
    if not isinstance(speeds, dict) or not speeds:
        return "not timed"
    names = {"text": "text", "image": "images", "audio": "audio clips"}
    return ", ".join(f"{names.get(k, k)} {v:.1f}/s" for k, v in speeds.items() if isinstance(v, (int, float)))


# --- fixed test set ------------------------------------------------------------------------------

def text_set() -> tuple[list[str], list[str]]:
    data = json.loads(resources.files("evsearch.assets").joinpath("runtime_check_text.json").read_text("utf-8"))
    return list(data["documents"]), list(data["queries"])


def make_images() -> list[Any]:
    """Eight 256x256 test pictures drawn from code, so they're the same on every computer."""
    from PIL import Image, ImageDraw

    n = 256
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32) / (n - 1)
    rng = np.random.default_rng(20261218)
    arrays = [
        np.stack([xx, yy, 1 - xx], -1),  # colour gradient
        np.repeat(((np.floor(xx * 8) + np.floor(yy * 8)) % 2)[..., None], 3, -1),  # checkerboard
        np.stack([0.5 + 0.5 * np.sin(xx * 40), 0.2 + 0 * xx, 0.5 + 0.5 * np.cos(yy * 25)], -1),  # waves
        np.clip(rng.normal(0.5, 0.2, (n, n, 3)), 0, 1),  # noise
    ]
    images = [Image.fromarray((a * 255).astype(np.uint8), "RGB") for a in arrays]

    sky = Image.new("RGB", (n, n), (120, 170, 230))  # landscape: sky, sun, hills
    d = ImageDraw.Draw(sky)
    d.ellipse((170, 30, 230, 90), fill=(255, 220, 60))
    d.polygon([(0, 180), (80, 110), (160, 170), (256, 100), (256, 256), (0, 256)], fill=(60, 140, 60))
    images.append(sky)

    shapes = Image.new("RGB", (n, n), (245, 245, 240))  # red circle, blue square, green triangle
    d = ImageDraw.Draw(shapes)
    d.ellipse((20, 20, 110, 110), fill=(220, 30, 30))
    d.rectangle((140, 30, 230, 120), fill=(30, 60, 220))
    d.polygon([(60, 230), (128, 140), (200, 230)], fill=(40, 170, 60))
    images.append(shapes)

    stripes = Image.new("RGB", (n, n), (255, 255, 255))  # flag-like stripes
    d = ImageDraw.Draw(stripes)
    for i, colour in enumerate([(200, 0, 0), (255, 255, 255), (0, 0, 160), (255, 200, 0)]):
        d.rectangle((0, i * 64, n, i * 64 + 63), fill=colour)
    images.append(stripes)

    page = Image.new("RGB", (n, n), (255, 255, 255))  # a "document": lines like text
    d = ImageDraw.Draw(page)
    for row in range(12):
        width = int(rng.integers(120, 220))
        d.rectangle((20, 20 + row * 18, 20 + width, 28 + row * 18), fill=(30, 30, 30))
    images.append(page)
    return images


def make_audio(sr: int = 16000) -> list[np.ndarray]:
    """Eight short test sounds, tones and noises among them, made from code."""
    rng = np.random.default_rng(20261218)

    def t(sec: float) -> np.ndarray:
        return np.arange(int(sr * sec), dtype=np.float64) / sr

    def fade(x: np.ndarray) -> np.ndarray:
        n = min(len(x) // 10, 800)
        env = np.ones_like(x)
        env[:n] = np.linspace(0, 1, n)
        env[-n:] = np.linspace(1, 0, n)
        return x * env

    a = t(2.0)
    clips = [
        0.4 * np.sin(2 * np.pi * 440 * a),  # pure tone
        0.25 * sum(np.sin(2 * np.pi * f * t(1.5)) for f in (261.6, 329.6, 392.0)),  # major chord
        0.4 * np.sin(2 * np.pi * (200 * t(3.0) + 600 * t(3.0) ** 2)),  # rising chirp
        np.clip(0.3 * rng.normal(0, 1, int(sr * 1.2)), -0.9, 0.9),  # noise burst
    ]
    clicks = np.zeros(int(sr * 2.0))
    clicks[:: sr // 8] = 0.9  # click train
    clips.append(clicks)
    b = t(2.5)
    clips.append(0.4 * (0.5 + 0.5 * np.sin(2 * np.pi * 3 * b)) * np.sin(2 * np.pi * 330 * b))  # tremolo
    c = t(3.0)  # vowel-like buzz: a 120 Hz pulse train through two formant resonances
    pitch = 120 * (1 + 0.05 * np.sin(2 * np.pi * 0.7 * c))
    phase = np.cumsum(pitch / sr)
    buzz = sum((1.0 / h) * np.sin(2 * np.pi * h * phase) * (
        np.exp(-((h * pitch - 700) / 150) ** 2) + 0.6 * np.exp(-((h * pitch - 1200) / 200) ** 2))
        for h in range(1, 30))
    clips.append(0.5 * buzz / np.max(np.abs(buzz)))
    clips.append(0.5 * np.sign(np.sin(2 * np.pi * 880 * t(0.8))))  # short square beep
    return [fade(np.asarray(x, dtype=np.float64)).astype(np.float32) for x in clips]


# --- measuring one runtime (runs inside a child process) ---------------------------------------

def measure(kinds: tuple[str, ...] = KINDS) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Embed the test set with this process's backend; return vectors and timings."""
    from . import engine_common
    from .engine import EmbeddingEngine

    docs, queries = text_set()
    engine = EmbeddingEngine(auto_upgrade=True)
    media = any(k in kinds for k in ("image", "audio"))
    t0 = time.perf_counter()
    engine.load("all" if media else "text")
    info: dict[str, Any] = {"backend": engine_common.BACKEND, "load_seconds": round(time.perf_counter() - t0, 2),
                            "speeds": {}}
    vecs: dict[str, np.ndarray] = {}
    try:
        vecs["text_docs"] = engine.embed_texts(docs, task="Document")
        vecs["text_queries"] = engine.embed_texts(queries, task="SearchQuery")
        # Time chunk-sized texts (about 300 words, like Watch's chunks), not the short check texts.
        chunks = [" ".join(docs[(i + j) % len(docs)] for j in range(20)) for i in range(0, len(docs), 4)]
        start = time.perf_counter()
        engine.embed_texts(chunks, task="Document")
        info["speeds"]["text"] = len(chunks) / (time.perf_counter() - start)
        if "image" in kinds:
            images = make_images()
            engine.embed_images(images[:1])
            start = time.perf_counter()
            vecs["image"] = engine.embed_images(images)
            info["speeds"]["image"] = len(images) / (time.perf_counter() - start)
        if "audio" in kinds:
            clips = make_audio()
            engine.embed_audio(clips[:1])
            start = time.perf_counter()
            vecs["audio"] = engine.embed_audio(clips)
            info["speeds"]["audio"] = len(clips) / (time.perf_counter() - start)
        stats = engine.memory_stats()
        info["device"] = stats.get("device")
        info["dtype"] = stats.get("dtype")
        if engine_common.BACKEND == "torch":
            from .engine_torch import accelerator_name

            info["device"] = accelerator_name(engine.device or "cpu")
    finally:
        engine.unload()
    info["speeds"] = {k: round(v, 2) for k, v in info["speeds"].items()}
    return vecs, info


def _measure_in_child(env_extra: dict[str, str], kinds: tuple[str, ...], timeout: float = 900) -> tuple[
        dict[str, np.ndarray], dict[str, Any]]:
    with tempfile.TemporaryDirectory(prefix="evsearch-tune-") as tmp:
        out = Path(tmp) / "vecs.npz"
        env = {**os.environ, **env_extra, "TRANSFORMERS_VERBOSITY": "error"}
        cmd = [sys.executable, "-m", "evsearch.runtime_pick", "measure", str(out), ",".join(kinds)]
        flags = {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)} if sys.platform == "win32" else {}
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout,
                              encoding="utf-8", errors="replace", **flags)
        if proc.returncode != 0 or not out.exists():
            tail = "\n".join((proc.stderr or proc.stdout or "").strip().splitlines()[-12:])
            raise RuntimeError(f"Runtime check failed ({env_extra.get('EVSEARCH_BACKEND')}):\n{tail}")
        with np.load(out) as data:
            vecs = {k: data[k] for k in data.files}
        info = json.loads(proc.stdout.strip().splitlines()[-1])
    return vecs, info


# --- accuracy check ------------------------------------------------------------------------------

def reference() -> Optional[dict[str, np.ndarray]]:
    """PyTorch fp32 vectors for the test set (built with ``python -m evsearch.runtime_pick reference``)."""
    try:
        with resources.files("evsearch.assets").joinpath("runtime_check_ref.npz").open("rb") as fh:
            with np.load(fh) as data:
                return {k: _trim(data[k].astype(np.float32) * data[k + "__scale"].astype(np.float32)[:, None])
                        for k in data.files if not k.endswith("__scale")}
    except (FileNotFoundError, OSError):
        return None


def _trim(v: np.ndarray, dim: int = CHECK_DIM) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)[:, :dim]
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)


def _quantize(vecs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for k, v in vecs.items():
        v = _trim(v)
        scale = np.abs(v).max(axis=1) / 127.0
        out[k] = np.round(v / scale[:, None]).astype(np.int8)
        out[k + "__scale"] = scale.astype(np.float32)
    return out


def _rank_check(ref_q: np.ndarray, ref_d: np.ndarray, q: np.ndarray, d: np.ndarray, self_match: bool) -> dict[str, Any]:
    sr = ref_q @ ref_d.T
    sv = q @ d.T
    if self_match:  # each item is a query against the others
        np.fill_diagonal(sr, -np.inf)
        np.fill_diagonal(sv, -np.inf)
    k = min(TOP_K, ref_d.shape[0] - (1 if self_match else 0))
    ra = np.argsort(-sr, 1)[:, :k]
    rb = np.argsort(-sv, 1)[:, :k]
    # A result that swapped into the top k counts as kept when the reference scores it within
    # NEAR_TIE of the k-th result: with only a handful of items those swaps are coin flips.
    kept = []
    for i, (a, b) in enumerate(zip(ra, rb)):
        kth = sr[i, a[-1]]
        kept.append(sum(1 for j in b if j in set(a) or sr[i, j] >= kth - NEAR_TIE) / k)
    overlap = float(np.mean(kept))
    real, near = 0, 0
    for i in range(len(ra)):
        if ra[i, 0] != rb[i, 0]:
            if sr[i, ra[i, 0]] - sr[i, ra[i, 1]] > NEAR_TIE:
                real += 1
            else:
                near += 1
    return {"top5_overlap": round(overlap, 3), "top1_changes": real, "near_ties": near}


def gate(kind: str, ref: dict[str, np.ndarray], vecs: dict[str, np.ndarray]) -> dict[str, Any]:
    """Would a user see different search results? Same top results, small slack for near ties."""
    vecs = {k: _trim(v, ref[k].shape[1]) for k, v in vecs.items() if k in ref}
    if kind == "text":
        cos = np.concatenate([(ref["text_docs"] * vecs["text_docs"]).sum(1),
                              (ref["text_queries"] * vecs["text_queries"]).sum(1)])
        result = _rank_check(ref["text_queries"], ref["text_docs"], vecs["text_queries"], vecs["text_docs"], False)
    else:
        cos = (ref[kind] * vecs[kind]).sum(1)
        result = _rank_check(ref[kind], ref[kind], vecs[kind], vecs[kind], True)
    result["similarity_min"] = round(float(cos.min()), 5)
    floor_ok = result["similarity_min"] >= FLOOR[kind]
    result["passed"] = bool(
        (floor_ok or not FLOOR_DECIDES[kind]) and result["top5_overlap"] >= MIN_OVERLAP and result["top1_changes"] == 0
    )
    if not floor_ok and not FLOOR_DECIDES[kind]:
        result["warning"] = f"similarity {result['similarity_min']} is below {FLOOR[kind]}"
    return result


# --- this computer ----------------------------------------------------------------------------------

def _windows_gpus() -> list[dict[str, str]]:
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion | ConvertTo-Json"],
            capture_output=True, text=True, timeout=30, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        data = json.loads(proc.stdout or "[]")
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return []
    rows = data if isinstance(data, list) else [data]
    return [{"name": str(r.get("Name")), "driver": str(r.get("DriverVersion"))} for r in rows if isinstance(r, dict)]


def fingerprint(devices: list[Any]) -> dict[str, Any]:
    from .llama_runtime import LLAMA_BUILD

    fp: dict[str, Any] = {
        "devices": [{"name": d.description, "total_mib": d.total_mib} for d in devices],
        "evsearch": evsearch_version(),
        "llama_cpp": LLAMA_BUILD,
        "torch_installed": _torch_installed(),
    }
    if sys.platform == "win32":
        fp["drivers"] = _windows_gpus()
    return fp


def _torch_installed() -> bool:
    from importlib.util import find_spec

    from . import torch_install

    if torch_install.incomplete():
        return False  # Adding it was cut short, so it may look installed with files missing.
    try:
        return find_spec("torch") is not None
    except (ImportError, ValueError):
        return False


def library_mix(time_budget: float = 8.0, max_files: int = 300_000) -> dict[str, Any]:
    """Count the watched folders' files by kind; text only until folders are chosen."""
    from .store import classify_file
    from .watch_settings import load_watch_config

    try:
        config, saved = load_watch_config()
    except (OSError, ValueError):
        saved = False
    if not saved:
        return {"counts": {"text": 1}, "source": "default"}
    counts = {"text": 0, "image": 0, "audio": 0}
    deadline = time.monotonic() + time_budget
    seen = 0
    for root in config.folders:
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if not d.startswith(".")]
            for name in filenames:
                kind = classify_file(Path(name))
                if kind in ("text", "code"):
                    counts["text"] += 1
                elif kind in ("image", "video"):
                    counts["image"] += 1
                elif kind == "audio":
                    counts["audio"] += 1
                seen += 1
            if seen >= max_files or time.monotonic() > deadline:
                return {"counts": counts, "source": "sampled"}
    if not any(counts.values()):
        counts["text"] = 1
    return {"counts": counts, "source": "counted"}


def _shares(mix: dict[str, Any]) -> dict[str, float]:
    counts = mix.get("counts") or {"text": 1}
    total = sum(counts.values()) or 1
    return {k: counts.get(k, 0) / total for k in KINDS}


def index_seconds(speeds: dict[str, float], mix: dict[str, Any]) -> Optional[float]:
    """Relative time to index this library (per 1,000 files) at these speeds."""
    total = 0.0
    for kind, share in _shares(mix).items():
        if share <= 0:
            continue
        speed = speeds.get(kind)
        if not speed:
            return None
        total += 1000 * share / speed
    return total


def card_estimate(devices: list[Any], llama_speeds: dict[str, float]) -> Optional[dict[str, Any]]:
    for d in devices:
        for key, row in CARD_TABLE.items():
            if key.lower() in d.description.lower():
                speeds = {k: round(llama_speeds[k] * r, 2) for k, r in row["ratio"].items() if k in llama_speeds}
                return {"card": key, "torch": row["torch"], "speeds": speeds, "estimated": True}
    return None


# --- the pick ---------------------------------------------------------------------------------------

def _llama_env(flavor: str, files: dict[str, str]) -> dict[str, str]:
    return {"EVSEARCH_BACKEND": "llama", "EVSEARCH_LLAMA_FLAVOR": flavor,
            "EVSEARCH_LLAMA_MODEL_QUANT": files["model"], "EVSEARCH_LLAMA_MMPROJ_QUANT": files["mmproj"]}


def _say(msg: str, quiet: bool) -> None:
    if not quiet:
        print(msg, file=sys.stderr, flush=True)


def _mix_shifted(old: dict[str, Any], new: dict[str, Any]) -> bool:
    a, b = _shares(old), _shares(new)
    return any(abs(a[k] - b[k]) > 0.25 for k in KINDS)


def tune(*, if_needed: bool = False, quiet: bool = False) -> dict[str, Any]:
    """Check llama.cpp (and PyTorch when installed) on this computer and save the pick."""
    from . import llama_runtime as lr

    if sys.platform == "darwin":
        raise RuntimeError("On a Mac evsearch uses MLX; there's nothing to tune.")
    ref = reference()
    if ref is None:
        raise RuntimeError("The runtime test set's reference vectors are missing from this install.")

    vulkan = lr.ensure_server("vulkan", quiet=quiet)
    devices = [d for d in lr.list_devices(vulkan) if (d.free_mib or 0) >= MIN_GPU_FREE_MIB]
    fp = fingerprint(devices)
    old = load_choice()
    if if_needed and old and old.get("fingerprint") == fp:
        mix = library_mix()
        if not _mix_shifted(old.get("mix") or {}, mix):
            return old

    flavor = "vulkan" if devices else "cpu"
    if flavor == "cpu":
        _say("No graphics card llama.cpp can use; checking the CPU build.", quiet)
        lr.ensure_server("cpu", quiet=quiet)
    files = {"model": lr.DEFAULT_QUANT, "mmproj": lr.DEFAULT_QUANT}
    for kind in ("model", "mmproj"):
        lr.gguf_file(kind, files[kind])
    lr.tokenizer_path()

    _say("Checking llama.cpp on this computer (about half a minute) ...", quiet)
    vecs, info = _measure_in_child(_llama_env(flavor, files), KINDS)
    gates = {k: gate(k, ref, vecs) for k in KINDS}
    retry = {}
    if not gates["text"]["passed"]:
        retry["model"] = "BF16"
    if not (gates["image"]["passed"] and gates["audio"]["passed"]):
        retry["mmproj"] = "BF16"
    if retry:
        files = {**files, **retry}
        _say(f"Q8 files missed the accuracy check; trying {', '.join(retry)} in BF16 ...", quiet)
        for kind, quant in retry.items():
            lr.gguf_file(kind, quant)
        vecs, info = _measure_in_child(_llama_env(flavor, files), KINDS)
        gates = {k: gate(k, ref, vecs) for k in KINDS}

    llama = {
        "flavor": flavor,
        "device": devices[0].description if devices else "CPU",
        "files": files,
        "parallel": 1,
        "speeds": info["speeds"],
        "load_seconds": info["load_seconds"],
        "accuracy": gates,
        "passed": all(g["passed"] for g in gates.values()),
    }
    mix = library_mix()
    llama_time = index_seconds(llama["speeds"], mix)

    torch_entry: Optional[dict[str, Any]] = None
    if _torch_installed():
        _say("Checking PyTorch too ...", quiet)
        try:
            tvecs, tinfo = _measure_in_child({"EVSEARCH_BACKEND": "torch"}, KINDS)
            tgates = {k: gate(k, ref, tvecs) for k in KINDS}
            torch_entry = {"speeds": tinfo["speeds"], "device": tinfo.get("device"), "dtype": tinfo.get("dtype"),
                           "load_seconds": tinfo["load_seconds"], "accuracy": tgates,
                           "passed": all(g["passed"] for g in tgates.values()), "estimated": False}
        except Exception as exc:  # A broken PyTorch install mustn't stop the pick.
            torch_entry = {"error": str(exc).splitlines()[0][:300], "passed": False, "estimated": False}
    else:
        torch_entry = card_estimate(devices, llama["speeds"])

    gain = None
    if torch_entry and torch_entry.get("speeds") and llama_time:
        torch_time = index_seconds(torch_entry["speeds"], mix)
        if torch_time:
            gain = llama_time / torch_time - 1

    runtime = "llama"
    offer: dict[str, Any] = {"pytorch": False}
    if torch_entry is not None and not torch_entry.get("estimated"):
        if torch_entry.get("passed") and (gain is not None and gain >= PYTORCH_MIN_GAIN or not llama["passed"]):
            runtime = "torch"
        reason = (f"PyTorch indexes this library {gain:.0%} faster" if runtime == "torch" and gain is not None
                  else "PyTorch isn't enough faster here" if torch_entry.get("passed")
                  else "PyTorch didn't pass the accuracy check here")
    elif torch_entry is not None and gain is not None and gain >= PYTORCH_MIN_GAIN and not compiled_executable():
        offer = {"pytorch": True, "torch": torch_entry["torch"], "gain_percent": round(100 * gain),
                 "download_gb": PYTORCH_DOWNLOAD_GB}
        reason = f"PyTorch would index this library about {gain:.0%} faster on a {torch_entry['card']}"
    else:
        reason = "llama.cpp is the best fit for this computer"
    if not llama["passed"] and runtime == "llama":
        reason += "; llama.cpp missed the accuracy check on " + ", ".join(k for k, g in gates.items() if not g["passed"])

    choice = {
        "version": CHOICE_VERSION,
        "runtime": runtime,
        "reason": reason,
        "picked_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "fingerprint": fp,
        "mix": mix,
        "llama": llama,
        "torch": torch_entry,
        "gain_percent": None if gain is None else round(100 * gain),
        "offer": offer,
    }
    save_choice(choice)
    return choice


def summary_lines(choice: dict[str, Any]) -> list[str]:
    lines = [f"Runtime: {describe_choice(choice)}", f"Why: {choice.get('reason')}"]
    offer = choice.get("offer") or {}
    if offer.get("pytorch"):
        lines.append(f"PyTorch would be about {offer['gain_percent']}% faster for this library "
                     f"(a {offer['download_gb']} GB download).")
    for kind, g in ((choice.get("llama") or {}).get("accuracy") or {}).items():
        mark = "ok" if g["passed"] else "MISSED"
        lines.append(f"  {kind}: {mark} (similarity {g['similarity_min']}, top-5 overlap {g['top5_overlap']}, "
                     f"top-1 changes {g['top1_changes']}, near ties {g['near_ties']})")
    return lines


def _main(argv: list[str]) -> int:
    if len(argv) >= 2 and argv[0] in ("measure", "reference"):
        kinds = tuple(argv[2].split(",")) if len(argv) > 2 else KINDS
        vecs, info = measure(kinds)
        if argv[0] == "reference":  # 8 bits per value keeps the packaged file small; cosine error ~1e-5
            np.savez_compressed(argv[1], **_quantize(vecs))
        else:
            np.savez(argv[1], **vecs)
        print(json.dumps(info), flush=True)
        return 0
    print("usage: python -m evsearch.runtime_pick measure|reference OUT.npz [kinds]", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
