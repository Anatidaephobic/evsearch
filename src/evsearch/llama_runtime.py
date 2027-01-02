"""llama.cpp runtime: download, start and talk to ``llama-server`` (no PyTorch, no MLX).

evsearch runs Google's EmbeddingGemma 2 through ggml-org's official GGUF files and
llama.cpp's prebuilt ``llama-server``. The Vulkan build is the default on Windows
and Linux because one 30 MB download runs on NVIDIA, AMD and Intel cards alike; the
CPU build is used when no Vulkan device is found.

Everything lives under ``~/.local/share/evsearch`` (``EVSEARCH_DATA_DIR`` overrides it):
the server build in ``runtimes/``, its log in ``logs/``, and the saved runtime choice
in ``runtime.json`` (see :mod:`evsearch.runtime_pick`). Model files go through the
Hugging Face cache like the other backends.
"""

from __future__ import annotations

import atexit
import base64
import functools
import hashlib
import http.client
import io
import json
import os
import platform
import re
import secrets
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

LLAMA_BUILD = "b13435"
_RELEASE_URL = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_BUILD}/"

# (platform key, flavor) -> (asset name, sha256). Pinned to one tested release.
_ASSETS: dict[tuple[str, str], tuple[str, str]] = {
    ("win-x64", "vulkan"): (
        f"llama-{LLAMA_BUILD}-bin-win-vulkan-x64.zip",
        "3944d9c22ea564b768eff65086dd701686912b9d4c4f88306dff6fe9c35fffc4",
    ),
    ("win-x64", "cpu"): (
        f"llama-{LLAMA_BUILD}-bin-win-cpu-x64.zip",
        "370cb8d2d0c1735a5fb83eec6d4a6916f39566b9fbb864baee9f0d409b47189c",
    ),
    ("win-arm64", "vulkan"): (
        f"llama-{LLAMA_BUILD}-bin-win-vulkan-arm64.zip",
        "b8fa762e2f71820b6a65097eb5a9cdef511e2dc034b1e46863fc2bdb7da24d2d",
    ),
    ("win-arm64", "cpu"): (
        f"llama-{LLAMA_BUILD}-bin-win-cpu-arm64.zip",
        "0d8731086664c9c93d9008b5652a0c817513252336f4433da2f58c6c3a4d548c",
    ),
    ("linux-x64", "vulkan"): (
        f"llama-{LLAMA_BUILD}-bin-ubuntu-vulkan-x64.tar.gz",
        "ee501b9984abf969c13f98bf05b71046f8d15020fcf7049af11bc17769afc2e4",
    ),
    ("linux-x64", "cpu"): (
        f"llama-{LLAMA_BUILD}-bin-ubuntu-x64.tar.gz",
        "019514439e3397a7c83686c3529132bfe75787e6fd9893214a1416b84763f045",
    ),
    ("linux-arm64", "vulkan"): (
        f"llama-{LLAMA_BUILD}-bin-ubuntu-vulkan-arm64.tar.gz",
        "3b9613b5b50d0c5ee24569d3d41596fb12e646ced50109d9040982dc6a529394",
    ),
    ("linux-arm64", "cpu"): (
        f"llama-{LLAMA_BUILD}-bin-ubuntu-arm64.tar.gz",
        "9a892f7a3741e116fcdb0ab6f1de3cf72ece97fb143572b575ca48fe7840c40a",
    ),
}

GGUF_REPO = "ggml-org/embeddinggemma-2-GGUF"
QUANTS = ("Q8_0", "BF16")
DEFAULT_QUANT = "Q8_0"
# The tokenizer comes from Google's own repo so token ids match the PyTorch backend exactly.
TOKENIZER_REPO = "google/embeddinggemma-2"
_TOKENIZER_FILES = ("tokenizer*", "special_tokens_map.json", "config.json")

# One sequence per slot, up to the engine's 8192-token limit, in a single micro-batch
# (embeddings are non-causal, so the whole sequence must fit in one ubatch).
_CTX = 8192


def data_dir() -> Path:
    override = os.environ.get("EVSEARCH_DATA_DIR")
    return Path(override).expanduser() if override else Path.home() / ".local" / "share" / "evsearch"


def platform_key() -> Optional[str]:
    machine = platform.machine().lower()
    arch = "arm64" if machine in ("arm64", "aarch64") else "x64" if machine in ("amd64", "x86_64") else None
    if arch is None:
        return None
    if sys.platform == "win32":
        return f"win-{arch}"
    if sys.platform.startswith("linux"):
        return f"linux-{arch}"
    return None


def _exe_name() -> str:
    return "llama-server.exe" if sys.platform == "win32" else "llama-server"


def runtime_dir(flavor: str) -> Path:
    return data_dir() / "runtimes" / f"llama.cpp-{LLAMA_BUILD}-{flavor}"


def find_server(flavor: str) -> Optional[Path]:
    """The installed ``llama-server`` for ``flavor`` (``vulkan`` or ``cpu``), if any."""
    root = runtime_dir(flavor)
    if not root.is_dir():
        return None
    for path in sorted(root.rglob(_exe_name())):
        if path.is_file():
            return path
    return None


def installed_flavors() -> list[str]:
    return [f for f in ("vulkan", "cpu") if find_server(f) is not None]


def _download(url: str, dest: Path, sha256: Optional[str] = None) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    digest = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=60) as resp, tmp.open("wb") as out:
        while True:
            block = resp.read(1 << 20)
            if not block:
                break
            digest.update(block)
            out.write(block)
    if sha256 and digest.hexdigest() != sha256:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Download of {url} didn't match its expected checksum")
    tmp.replace(dest)


def ensure_server(flavor: str = "vulkan", *, quiet: bool = False) -> Path:
    """Download and unpack ``llama-server`` for this platform if it isn't there yet."""
    found = find_server(flavor)
    if found is not None:
        return found
    key = platform_key()
    if key is None or (key, flavor) not in _ASSETS:
        raise RuntimeError(f"No prebuilt llama.cpp {flavor} build for {sys.platform} {platform.machine()}")
    asset, sha = _ASSETS[(key, flavor)]
    root = runtime_dir(flavor)
    if not quiet:
        print(f"Downloading llama.cpp {LLAMA_BUILD} ({flavor}) ...", file=sys.stderr)
    with tempfile.TemporaryDirectory(prefix="evsearch-llama-") as tmp:
        archive = Path(tmp) / asset
        _download(_RELEASE_URL + asset, archive, sha)
        staging = Path(tmp) / "unpacked"
        staging.mkdir()
        if asset.endswith(".zip"):
            with zipfile.ZipFile(archive) as zf:
                _safe_extract_zip(zf, staging)
        else:
            with tarfile.open(archive) as tf:
                tf.extractall(staging, filter="data")
        if root.exists():
            shutil.rmtree(root)
        root.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(staging), str(root))
    found = find_server(flavor)
    if found is None:
        raise RuntimeError(f"The llama.cpp {flavor} download has no {_exe_name()}")
    if sys.platform != "win32":
        for exe in found.parent.iterdir():
            if exe.is_file() and exe.name.startswith("llama-"):
                exe.chmod(exe.stat().st_mode | 0o111)
    return found


def _safe_extract_zip(zf: zipfile.ZipFile, dest: Path) -> None:
    base = dest.resolve()
    for member in zf.infolist():
        target = (dest / member.filename).resolve()
        if base not in target.parents and target != base:
            raise RuntimeError(f"Unsafe path in archive: {member.filename}")
    zf.extractall(dest)


def gguf_file(kind: str, quant: str = DEFAULT_QUANT, *, download: bool = True) -> Optional[Path]:
    """Path of the text model (``kind='model'``) or image/audio projector (``'mmproj'``)."""
    if quant not in QUANTS:
        raise ValueError(f"quant must be one of {QUANTS}, got {quant!r}")
    name = f"embeddinggemma-2-{quant}.gguf" if kind == "model" else f"mmproj-embeddinggemma-2-{quant}.gguf"
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    from .engine_common import pinned_revision

    revision = pinned_revision(GGUF_REPO)
    try:
        return Path(hf_hub_download(GGUF_REPO, name, revision=revision, local_files_only=True))
    except LocalEntryNotFoundError:
        if not download:
            return None
    return Path(hf_hub_download(GGUF_REPO, name, revision=revision))


def tokenizer_path(*, download: bool = True) -> Path:
    """Local folder with Google's tokenizer for EmbeddingGemma 2 (a few MB, no weights)."""
    from huggingface_hub import snapshot_download

    from .engine_common import pinned_revision

    revision = pinned_revision(TOKENIZER_REPO)
    patterns = list(_TOKENIZER_FILES)
    try:
        return Path(snapshot_download(TOKENIZER_REPO, revision=revision, allow_patterns=patterns, local_files_only=True))
    except Exception:
        if not download:
            raise
    return Path(snapshot_download(TOKENIZER_REPO, revision=revision, allow_patterns=patterns))


# --- devices -------------------------------------------------------------------------------------

@dataclass
class Device:
    name: str  # llama.cpp's id, e.g. "Vulkan0"
    description: str  # e.g. "AMD Radeon RX 5500 XT"
    total_mib: Optional[int]
    free_mib: Optional[int]
    integrated: Optional[bool] = None  # graphics built into the processor; None if llama.cpp didn't say


_DEVICE_LINE = re.compile(r"^\s*([A-Za-z]+\d+)\s*:\s*(.+?)\s*\((\d+)\s*MiB,\s*(\d+)\s*MiB free\)")
# Logged by the Vulkan build as it starts: "ggml_vulkan: 0 = Intel(R) UHD Graphics (Intel) | uma: 1 | ...".
_BUILT_IN_LINE = re.compile(r"ggml_vulkan:\s*(\d+) = .*\| uma: ([01]) \|")


def _no_window() -> dict[str, Any]:
    if sys.platform == "win32":
        return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)}
    return {}


def list_devices(server: Path) -> list[Device]:
    """GPUs that this ``llama-server`` build can use (empty for the CPU build or no driver)."""
    try:
        proc = subprocess.run(
            [str(server), "-lv", "5", "--list-devices"], capture_output=True, text=True, timeout=60,
            encoding="utf-8", errors="replace", **_no_window(),
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    out: list[Device] = []
    built_in: dict[str, bool] = {}
    for line in (proc.stderr + "\n" + proc.stdout).splitlines():
        if m := _DEVICE_LINE.match(line):
            out.append(Device(m.group(1), m.group(2), int(m.group(3)), int(m.group(4))))
        elif m := _BUILT_IN_LINE.search(line):
            built_in[f"Vulkan{m.group(1)}"] = m.group(2) == "1"
    for device in out:
        device.integrated = built_in.get(device.name)
    return out


def main_card(devices: Sequence[Device]) -> Optional[Device]:
    """The card llama.cpp puts a model on: built-in graphics only when there is nothing else."""
    return next((d for d in devices if not d.integrated), devices[0] if devices else None)


# --- server ----------------------------------------------------------------------------------------

def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class ForeignListener(RuntimeError):
    """Another program answered on llama-server's port, so nothing was sent to it."""


class _ChildConnection(http.client.HTTPConnection):
    """A connection that only goes ahead if our own llama-server is on the other end.

    Windows can let a second program listen on the same port. Without this check it could be
    handed the key and the text being indexed or searched.
    """

    def __init__(self, *args: Any, child_pid: int, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.child_pid = child_pid

    def connect(self) -> None:
        super().connect()
        from .windows_private import tcp_peer_pid

        if tcp_peer_pid(self.port, self.sock.getsockname()[1]) != self.child_pid:
            self.close()
            raise ForeignListener(f"Another program is listening on llama-server's port {self.port}.")


class _ChildHandler(urllib.request.HTTPHandler):
    def __init__(self, child_pid: int) -> None:
        super().__init__()
        self.child_pid = child_pid

    def http_open(self, req: urllib.request.Request) -> Any:
        return self.do_open(functools.partial(_ChildConnection, child_pid=self.child_pid), req)


class LlamaServer:
    """One ``llama-server`` child process on localhost: embeddings, or ``task_args``' work."""

    def __init__(
        self,
        server: Path,
        model: Path,
        *,
        mmproj: Optional[Path] = None,
        gpu: bool = True,
        parallel: int = 1,
        log_name: str = "llama-server.log",
        task_args: Optional[Sequence[str]] = None,
    ) -> None:
        self.server = server
        self.model = model
        self.mmproj = mmproj
        self.gpu = gpu
        self.parallel = max(1, int(parallel))
        self.task_args = None if task_args is None else list(task_args)
        self.port = _free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        # Other programs on this computer can reach the port too, so each run gets its own key.
        self._key = secrets.token_urlsafe(32)
        self.log_path = data_dir() / "logs" / log_name
        self._proc: Optional[subprocess.Popen[bytes]] = None
        # Kept after stop(), so a late request can't go to whoever has the port by then.
        self._child_pid: Optional[int] = None
        self._log: Any = None
        self.media_marker = "<__media__>"
        self.load_seconds = 0.0

    def start(self, timeout: float = 180.0) -> None:
        task = self.task_args if self.task_args is not None else [
            "--embeddings", "--pooling", "mean",
            "-c", str(_CTX * self.parallel), "-b", str(_CTX), "-ub", str(_CTX), "-np", str(self.parallel),
        ]
        args = [
            str(self.server), "-m", str(self.model), *task,
            "-ngl", "99" if self.gpu else "0", "--host", "127.0.0.1", "--port", str(self.port), "--no-webui",
        ]
        if self.mmproj is not None:
            args += ["--mmproj", str(self.mmproj)]
            if not self.gpu:
                args.append("--no-mmproj-offload")
        # The key goes in a file only this user can read, not on the command line, where other
        # users can see it. llama-server reads it once at start, so the file goes right after.
        fd, key_file = tempfile.mkstemp(prefix="evsearch-llama-", suffix=".key")
        try:
            with os.fdopen(fd, "w", encoding="ascii") as fh:
                fh.write(self._key)
            args += ["--api-key-file", key_file]
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log = self.log_path.open("wb")
            t0 = time.perf_counter()
            self._start_process(args, timeout)
        finally:
            Path(key_file).unlink(missing_ok=True)
        self.load_seconds = time.perf_counter() - t0
        try:
            self.media_marker = self._get("/props", timeout=5).get("media_marker") or self.media_marker
        except (OSError, ValueError):
            pass

    def _start_process(self, args: list[str], timeout: float) -> None:
        self._proc = subprocess.Popen(
            args, stdin=subprocess.DEVNULL, stdout=self._log, stderr=subprocess.STDOUT,
            cwd=str(self.server.parent), **_no_window(),
        )
        self._child_pid = self._proc.pid
        _live.add(self)
        deadline = time.monotonic() + timeout
        while True:
            if self._proc.poll() is not None:
                tail = self._log_tail()
                self.stop()
                raise RuntimeError(f"llama-server exited while starting (code {self._proc.returncode}):\n{tail}")
            try:
                if self._get("/health", timeout=2).get("status") == "ok":
                    break
            except (OSError, ValueError):
                pass
            except ForeignListener:
                self.stop()
                raise
            if time.monotonic() > deadline:
                tail = self._log_tail()
                self.stop()
                raise RuntimeError(f"llama-server didn't start within {timeout:.0f} s:\n{tail}")
            time.sleep(0.2)

    def _log_tail(self, lines: int = 15) -> str:
        try:
            if self._log is not None:
                self._log.flush()
            text = self.log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""
        return "\n".join(text.splitlines()[-lines:])

    def stop(self) -> None:
        proc, self._proc = self._proc, None
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(10)
        if self._log is not None:
            self._log.close()
            self._log = None
        _live.discard(self)

    @property
    def running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    @property
    def pid(self) -> Optional[int]:
        return self._proc.pid if self._proc is not None else None

    def _open(self, req: urllib.request.Request, *, timeout: float) -> Any:
        if sys.platform != "win32" or self._child_pid is None:
            return urllib.request.urlopen(req, timeout=timeout)
        # No proxy: this only ever talks to the helper on this computer.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _ChildHandler(self._child_pid))
        return opener.open(req, timeout=timeout)

    def _get(self, path: str, *, timeout: float) -> Any:
        req = urllib.request.Request(self.url + path, headers={"Authorization": f"Bearer {self._key}"})
        with self._open(req, timeout=timeout) as resp:
            return json.loads(resp.read())

    def _post(self, path: str, body: Any, *, timeout: float = 900) -> Any:
        req = urllib.request.Request(
            self.url + path, data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self._key}"},
        )
        try:
            with self._open(req, timeout=timeout) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:500]
            raise RuntimeError(f"llama-server error {exc.code}: {detail}") from exc

    @staticmethod
    def _rows(resp: Any, n: int) -> np.ndarray:
        rows = sorted(resp, key=lambda r: r.get("index", 0)) if isinstance(resp, list) else [resp]
        if len(rows) != n:
            raise RuntimeError(f"llama-server returned {len(rows)} embeddings for {n} inputs")
        out = np.stack([np.asarray(r["embedding"], dtype=np.float32).reshape(-1) for r in rows])
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)

    def post(self, path: str, body: Any, *, timeout: float = 900) -> Any:
        return self._post(path, body, timeout=timeout)

    def embed_token_ids(self, sequences: Sequence[Sequence[int]]) -> np.ndarray:
        """Mean-pooled, L2-normalized embeddings for already-tokenized sequences."""
        seqs = [[int(t) for t in s] for s in sequences]
        return self._rows(self._post("/embeddings", {"content": seqs}), len(seqs))

    def embed_media(self, prompt: str, media: Sequence[bytes]) -> np.ndarray:
        """One embedding for ``prompt`` with each media marker replaced by an image or audio file."""
        body = {"content": [{
            "prompt_string": prompt,
            "multimodal_data": [base64.b64encode(m).decode("ascii") for m in media],
        }]}
        return self._rows(self._post("/embeddings", body), 1)


_live: "set[LlamaServer]" = set()
_live_lock = threading.Lock()


@atexit.register
def _stop_all() -> None:
    with _live_lock:
        for srv in list(_live):
            try:
                srv.stop()
            except Exception:
                pass


def wav_bytes(waveform: np.ndarray, sr: int = 16000) -> bytes:
    """16-bit mono WAV of a float waveform, the way the runtime tests sent audio."""
    import wave

    pcm = (np.clip(np.asarray(waveform, dtype=np.float32), -1.0, 1.0) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()
