"""Detached, bounded preflight/T4 runner. Prints a private local run directory.

CPU: uv run python scripts/run_colab_audio_probe_v2.py preflight
T4 : uv run python scripts/run_colab_audio_probe_v2.py gpu /path/to/preflight-run

Follow supervisor.log and training.log in that directory. A separate stop lease
survives the caller and the supervisor; cancellation is via the run's cancel file.
Never run concurrent allocations on this account while this guard is active.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import select
import shlex
import signal
import subprocess
import sys
import tempfile
import time


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TRAIN = HERE / "colab_train_audio_probe_v2.py"
SESSION = "evsearch-probe-v2"
REMOTE = "/content/probe_v2_supervised"
CLASSES = "en pt es fr de it nl pl ru uk tr ar hi zh ja ko vi other_speech music_vocals non_speech".split()
POLL = 20
STALE = 240
HARD_GPU = 40 * 60
HARD_CPU = 30 * 60
DEADLINE = float("inf")


def redact(msg: str) -> str:
    msg = re.sub(r"(?i)((?:colab-runtime-proxy-token|access_token|refresh_token|client_secret|code_verifier)=)[^&\s'\"]+", r"\1<redacted>", msg)
    return re.sub(r"(?i)(authorization:\s*bearer\s+)\S+", r"\1<redacted>", msg)


def say(msg: str) -> None:
    print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), redact(msg), flush=True)


def kill_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait(timeout=5)


def invoke(run: Path, argv: list[str], limit: float, *, cleanup: bool = False) -> str:
    limit = min(limit, DEADLINE - time.monotonic()) if not cleanup else limit
    if limit <= 0 or (not cleanup and (run / "cancel").exists()):
        raise RuntimeError("Cancelled or hard deadline exceeded")
    say(f"command: {shlex.join(argv)}" if "--" not in argv else f"command: {shlex.join(argv[:argv.index('--')])} -- <remote command>")
    provisioning = argv[:4] == ["uv", "run", "colab", "new"]
    env = {**os.environ, "COLAB_CLI_ASSIGN_RETRIES": "0"} if provisioning else None
    with tempfile.TemporaryFile(mode="w+b", dir=run) as log:
        proc = subprocess.Popen(argv, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, process_group=0, env=env)
        try:
            if provisioning:
                (run / "allocating-pid").write_text(str(proc.pid))
            end = time.monotonic() + limit
            while proc.poll() is None:
                if time.monotonic() >= end or (not cleanup and (run / "cancel").exists()):
                    raise TimeoutError(f"Deadline/cancellation during {argv[:4]}")
                time.sleep(0.5)
            log.seek(0)
            out = log.read().decode(errors="replace")
            if out.strip():
                say(out.strip())
            if proc.returncode:
                raise RuntimeError(f"Command exit {proc.returncode}: {argv[:4]}")
            return out
        finally:
            if proc.poll() is None:
                kill_group(proc)


def colab(run: Path, *args: str, limit: float = 45, cleanup: bool = False) -> str:
    return invoke(run, ["uv", "run", "colab", *args], limit, cleanup=cleanup)


def check_counts(report: dict) -> None:
    splits = report["split_class_counts"]
    if set(splits) != {"train", "val", "test"} or any(
        set(counts) != set(CLASSES) or min(counts.values()) < 1 for counts in splits.values()
    ):
        raise ValueError("Preflight did not cover all 20 classes in each split")
    sources = report["source_counts"]
    if any(sources.get(key, 0) < n for key, n in {"fleurs": 6305, "minds14": 900, "marsyas/gtzan": 700,
                                                "esc50": 860, "synth_music_noise": 180}.items()):
        raise ValueError(f"Dataset is incomplete: {sources}")
    if report["esc50_fold_counts"] != {str(i): 180 if i < 4 else 160 for i in range(1, 6)}:
        raise ValueError("Unexpected ESC-50 fold counts")
    if not 0 < report["peak_rss_mib"] < 6144 or report["fd_end"] - report["fd_start"] > 16:
        raise ValueError("Unsafe ingestion RSS or descriptor growth")


def tail(path: Path, size: int = 16384) -> str:
    if not path.exists():
        return ""
    with path.open("rb") as f:
        f.seek(max(0, path.stat().st_size - size))
        return f.read(size).decode(errors="replace")


def preflight(run: Path) -> None:
    script_sha = hashlib.sha256(TRAIN.read_bytes()).hexdigest()
    with (run / "training.log").open("wb") as log:
        proc = subprocess.Popen(
            ["uv", "run", "--with", "psutil", "--with", "soundfile>=0.13", "--with", "scipy", "--with", "datasets",
             "python", "-u", str(TRAIN), "--ingestion-only", "--preflight-json", str(run / "preflight.json")],
            cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, process_group=0,
        )
        heartbeat = None
        last_progress = time.monotonic()
        try:
            while proc.poll() is None:
                new = re.findall(r"^PROGRESS (\S+ \d+)", tail(run / "training.log"), re.M)
                now = time.monotonic()
                if new and new[-1] != heartbeat:
                    heartbeat, last_progress = new[-1], now
                    say(heartbeat)
                if now >= DEADLINE or now - last_progress > STALE or (run / "cancel").exists():
                    raise TimeoutError("CPU preflight made no progress, timed out, or was cancelled")
                time.sleep(5)
            if proc.returncode:
                raise RuntimeError(f"CPU preflight exit {proc.returncode}:\n{tail(run / 'training.log', 5000)}")
        finally:
            if proc.poll() is None:
                kill_group(proc)
    check_counts(json.loads((run / "preflight.json").read_text()))
    (run / "preflight.sha256").write_text(script_sha + "\n")
    say("CPU preflight validated")


def stop(run: Path) -> None:
    # One stop immediately, then small bounded retries for transport errors.
    last_error = None
    for attempt in range(3):
        try:
            colab(run, "stop", "-s", SESSION, limit=45, cleanup=True)
            sessions = colab(run, "sessions", limit=30, cleanup=True)
            if "No active sessions found on server" not in sessions:
                raise RuntimeError("Colab still lists active sessions; check for an orphaned allocation")
            (run / "STOPPED").touch()
            say("Stop confirmed by Colab sessions")
            return
        except (RuntimeError, TimeoutError) as exc:
            last_error = exc
            if attempt < 2:
                time.sleep(3)
    raise RuntimeError(f"Could not confirm Colab stop: {last_error}")


def stop_lease(run: Path, fd: int, expires: float, owner: int) -> None:
    # The parent keeps the only write end. EOF includes SIGKILL/abnormal exit.
    # If its hard timer goes first, interrupt it before cleanup to prevent new SSH.
    ready, _, _ = select.select([fd], [], [], max(0, expires - time.monotonic()))
    os.close(fd)
    if (run / "STOPPED").exists():
        return
    if not ready:
        try:
            os.kill(owner, signal.SIGTERM)
        except ProcessLookupError:
            pass
        # Give the owning supervisor a chance to run its normal stop handler.
        for _ in range(12):
            if (run / "STOPPED").exists():
                return
            time.sleep(5)
    elif (run / "allocating").exists():
        # A killed supervisor may leave `new` waiting on assignment persistence.
        # Allow the original request window to close, then terminate its process group.
        until = float((run / "allocating").read_text())
        time.sleep(min(125, max(0, until - time.monotonic())))
        try:
            os.killpg(int((run / "allocating-pid").read_text()), signal.SIGKILL)
        except (FileNotFoundError, ProcessLookupError):
            pass
    say("Independent lease cleanup")
    stop(run)


# Remote process is detached from the launch shell and SSH. Only progress markers emitted
# by real application work (not timestamps/heartbeats) advance the watchdog.
LAUNCH = r'''
set -eu
cd /content/probe_v2_supervised
if ! command -v uv >/dev/null; then
    curl --proto '=https' --fail --silent --show-error --location --max-time 30 \
        https://astral.sh/uv/0.13.10/install.sh -o uv-install.sh
    UV_UNMANAGED_INSTALL="$PWD/bin" sh uv-install.sh
    export PATH="$PWD/bin:$PATH"
fi
# Use Colab's CUDA build of torch; overlay current model/data tooling without modifying
# system packages. Preserve the deployed kernel's base site-packages after the overlay.
export COLAB_BASE_SITES=$(uv run --no-project python -c 'import json, site; print(json.dumps(site.getsitepackages()))')
nohup bash -c '
    set +e
    PYTHONUNBUFFERED=1 uv run --no-project \
        --with datasets==5.2.0 --with transformers==5.24.1 \
        --with psutil --with "soundfile>=0.13" --with scipy --with scikit-learn \
        python -u -c "$1"
    rc=$?
    printf "%s\n" "$rc" > exit.tmp
    mv exit.tmp exit
    exit "$rc"
' bash 'import json, os, pathlib, runpy, site, sys; pathlib.Path("worker.pid").write_text(str(os.getpid())); [site.addsitedir(p) for p in json.loads(os.environ["COLAB_BASE_SITES"]) if p not in sys.path]; runpy.run_path("colab_train_audio_probe_v2.py", run_name="__main__")' </dev/null >training.log 2>&1 &
echo "$!" > pid
'''
OBSERVE = r'''
set -eu
cd /content/probe_v2_supervised
pid=$(<pid)
if test -f exit; then
    printf 'EXIT %s\n' "$(<exit)"
elif ps -p "$pid" -o stat= | grep -q '^[^Z]'; then
    printf 'ALIVE %s\n' "$pid"
    ps -o pid=,ppid=,stat=,rss=,etime=,comm= -p "$pid" --ppid "$pid"
    if test -s worker.pid; then
        worker=$(<worker.pid)
        printf 'WORKER PID %s\n' "$worker"
        if test -r "/proc/$worker/status"; then
            grep -E '^(Name|State|VmRSS|VmHWM):' "/proc/$worker/status" || true
        else
            echo 'Worker disappeared (waiting for exit marker)'
        fi
    fi
else
    echo DEAD
fi
stat -c 'LOG_BYTES %s' training.log
# Each line includes the Python worker RSS and kernel-reported hwm at that milestone.
grep '^PROGRESS ' training.log | tail -1 || true
tail -c 12000 training.log
'''


def ssh(run: Path, command: str, *, limit: float = 40) -> str:
    # With -- CMD (NOT an interactive/proxy session), ssh never allocates a replacement.
    return colab(run, "ssh", "-s", SESSION, "--", "bash", "-c", command, limit=limit)


def train_remote(run: Path) -> None:
    (run / "allocating").write_text(str(time.monotonic() + 125))
    colab(run, "new", "-s", SESSION, "--gpu", "T4", limit=120)
    (run / "allocating").unlink()
    ssh(run, f"set -eu; mkdir {REMOTE}; df -h /content; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader")
    colab(run, "upload", "-s", SESSION, str(TRAIN), f"{REMOTE}/{TRAIN.name}")
    colab(run, "upload", "-s", SESSION, str(HERE / "mlx_parity_ref.npz"), "/content/mlx_parity_ref.npz")
    ssh(run, LAUNCH, limit=120)
    seen = None
    last_progress = time.monotonic()
    transport_errors = 0
    while True:
        try:
            obs = ssh(run, OBSERVE)
            transport_errors = 0
            (run / "training.log").write_text(redact(obs))
        except (TimeoutError, RuntimeError):
            transport_errors += 1
            if transport_errors >= 3 or time.monotonic() - last_progress > STALE:
                raise
        else:
            if re.search(r"^DEAD$", obs, re.M):
                raise RuntimeError("Remote process died without an exit status")
            rss = re.search(r"^VmRSS:\s+(\d+) kB$", obs, re.M)
            if rss and int(rss[1]) > 10 * 1024 * 1024:
                raise RuntimeError("Remote worker exceeded the 10 GiB RSS safety limit")
            status = re.search(r"^EXIT (\d+)$", obs, re.M)
            marks = re.findall(r"^PROGRESS (\S+ \d+)", obs, re.M)
            if marks and marks[-1] != seen:
                seen = marks[-1]
                last_progress = time.monotonic()
            if status:
                if status[1] != "0" or seen != "export-complete 2":
                    raise RuntimeError(f"Training failed/incomplete, remote exit={status[1]}")
                break
        if time.monotonic() >= DEADLINE or time.monotonic() - last_progress > STALE:
            raise TimeoutError(f"Remote application stalled at {seen}")
        if (run / "cancel").exists():
            raise RuntimeError("Cancelled")
        time.sleep(POLL)
    for artifact in ("audio_lid_probe_v2.npz", "audio_lid_report_v2.json"):
        colab(run, "download", "-s", SESSION, f"/content/{artifact}", str(run / artifact), limit=45)


def publish(run: Path, expected: dict) -> None:
    import numpy as np

    report = json.loads((run / "audio_lid_report_v2.json").read_text())
    check_counts(report["ingestion"])
    for key in ("split_class_counts", "source_counts", "esc50_fold_counts", "esc50_revision"):
        if report["ingestion"][key] != expected[key]:
            raise ValueError(f"Remote ingestion disagrees with CPU preflight at {key}")
    if report["format_version"] != "2" or report["classes"] != CLASSES:
        raise ValueError("Invalid report format/taxonomy")
    parity = report["parity_cosines"]
    if set(parity) != {"f1", "f2"} or not all(0.9999 <= c <= 1.000001 for c in parity.values()):
        raise ValueError("Training did not pass PyTorch/MLX parity")
    for key in ("test_accuracy", "test_macro_f1", "test_en_pr_auc", "test_ece", "slice_5s_accuracy", "slice_5s_macro_f1"):
        if not math.isfinite(report[key]) or not 0 <= report[key] <= 1:
            raise ValueError(f"Invalid metric {key}")
    if not 0 < report["slice_5s_n"] <= report["n_test"]:
        raise ValueError("Invalid 5 s slice support")
    cm = np.asarray(report["confusion_matrix"])
    if cm.shape != (20, 20) or cm.sum() != report["n_test"] or abs(np.trace(cm)/cm.sum() - report["test_accuracy"]) > 0.000051:
        raise ValueError("Inconsistent test confusion matrix")
    with np.load(run / "audio_lid_probe_v2.npz", allow_pickle=False) as f:
        if f["format_version"].item() != "2" or f["classes"].tolist() != CLASSES or json.loads(f["metadata_json"].item()) != report:
            raise ValueError("NPZ and JSON metadata disagree")
        if f["window_seconds"].item() != 5.0 or f["hop_seconds"].item() != 2.5:
            raise ValueError("Invalid window/hop")
        for key, shape in (("W_eff", (20, 3072)), ("b_eff", (20,)), ("class_thresholds", (20,))):
            arr = f[key]
            if arr.shape != shape or arr.dtype != np.float32 or not np.isfinite(arr).all():
                raise ValueError(f"Invalid array {key}")
        if not np.all((f["class_thresholds"] >= 0.65) & (f["class_thresholds"] <= 0.95)) or not np.any(f["W_eff"]):
            raise ValueError("Invalid thresholds or empty coefficients")
    targets = {
        "audio_lid_probe_v2.npz": ROOT / "src/evsearch/assets/audio_lid_probe_v2.npz",
        "audio_lid_report_v2.json": ROOT / "reports/audio_lid_report_v2.json",
    }
    if any(path.exists() for path in targets.values()):
        raise FileExistsError(f"Refusing to overwrite existing v2 files; validated downloads are in {run}")
    (ROOT / "reports").mkdir(exist_ok=True)
    published = []
    try:
        for name, target in targets.items():
            # Link a closed same-directory staging file to avoid partial files or clobbering.
            with tempfile.NamedTemporaryFile(dir=target.parent) as f:
                f.write((run / name).read_bytes())
                f.flush()
                os.chmod(f.name, 0o644)
                os.link(f.name, target)
                published.append(target)
                say(f"Published {target}")
    except BaseException:
        for target in published:
            target.unlink()
        raise


def gpu(run: Path, preflight_run: Path, lock_fd: int) -> None:
    sha = (preflight_run / "preflight.sha256").read_text().strip()
    if sha != hashlib.sha256(TRAIN.read_bytes()).hexdigest():
        raise ValueError("Run CPU preflight for this exact revision before allocating T4")
    expected = json.loads((preflight_run / "preflight.json").read_text())
    check_counts(expected)
    if not (HERE / "mlx_parity_ref.npz").is_file():
        raise FileNotFoundError("Missing required scripts/mlx_parity_ref.npz")
    if any((ROOT / p).exists() for p in ("src/evsearch/assets/audio_lid_probe_v2.npz", "reports/audio_lid_report_v2.json")):
        raise FileExistsError("v2 output paths are not both free")
    sessions = colab(run, "sessions", limit=40)
    if "No active sessions found on server" not in sessions:
        raise RuntimeError("Account must have no active sessions before allocation")
    read_fd, write_fd = os.pipe()
    with (run / "lease.log").open("wb") as log:
        subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "_lease", str(run), str(read_fd),
                          str(DEADLINE + 10), str(os.getpid())],
                         stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                         start_new_session=True, pass_fds=(read_fd, lock_fd))
    os.close(read_fd)
    try:
        train_remote(run)
    finally:
        try:
            stop(run)  # Always stop before validation/publication or any local follow-up.
        finally:
            os.close(write_fd)
    publish(run, expected)


def signal_abort(sig: int, _frame: object) -> None:
    raise RuntimeError(f"Interrupted by signal {sig}")


def main() -> None:
    global DEADLINE
    if len(sys.argv) > 1 and sys.argv[1] == "_lease":
        stop_lease(Path(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]))
        return
    if len(sys.argv) > 1 and sys.argv[1] == "_worker":
        mode, run = sys.argv[2], Path(sys.argv[3])
        signal.signal(signal.SIGTERM, signal_abort)
        signal.signal(signal.SIGINT, signal_abort)
        DEADLINE = time.monotonic() + (HARD_GPU if mode == "gpu" else HARD_CPU)
        (run / "supervisor.pid").write_text(str(os.getpid()) + "\n")
        try:
            if mode == "gpu":
                lock_path = Path.home() / ".cache" / "audio-probe-v2-colab.lock"
                lock_path.parent.mkdir(parents=True, exist_ok=True)
                with lock_path.open("a") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    gpu(run, Path(sys.argv[4]), lock.fileno())
            else:
                preflight(run)
        except BaseException:
            (run / "FAILED").touch()
            raise
        else:
            (run / "SUCCEEDED").touch()
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("preflight", "gpu"))
    parser.add_argument("preflight_run", nargs="?", type=Path)
    args = parser.parse_args()
    if (args.mode == "gpu") != (args.preflight_run is not None):
        parser.error("gpu requires a validated preflight run directory; preflight takes no path")
    run = Path(tempfile.mkdtemp(prefix=f"audio-probe-v2-{args.mode}-"))
    argv = [sys.executable, str(Path(__file__).resolve()), "_worker", args.mode, str(run)]
    if args.preflight_run:
        argv.append(str(args.preflight_run.resolve()))
    with (run / "supervisor.log").open("wb") as log:
        proc = subprocess.Popen(argv, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True)
    print(f"{run}\nDetached supervisor PID {proc.pid}; cancel by creating {run / 'cancel'}", flush=True)


if __name__ == "__main__":
    main()
