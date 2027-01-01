"""Downloads that can be followed, stopped and picked up again.

The launcher shows a progress bar for the big downloads. A download in the server's own process
reports through :func:`reporting`; one in a child process (the speed check, an index update)
writes to the file named in ``EVSEARCH_PROGRESS_FILE``, which the server reads.

:func:`fetch` keeps what it has in a ``.part`` file, so stopping loses nothing: the next try asks
for the rest. :func:`hf_file` does that for one file in the Hugging Face cache.
"""

from __future__ import annotations

import contextlib
import contextvars
import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

ENV_VAR = "EVSEARCH_PROGRESS_FILE"
_BLOCK = 1 << 20
_EVERY = 0.25  # Seconds between reports; the start and the end are always reported.


class Stopped(RuntimeError):
    """The download was stopped on purpose. What arrived is kept."""


_sink: contextvars.ContextVar[Optional[tuple[Callable[[dict[str, Any]], None], threading.Event]]] = \
    contextvars.ContextVar("evsearch_download_sink", default=None)


@contextlib.contextmanager
def reporting(on_progress: Callable[[dict[str, Any]], None], cancel: threading.Event) -> Iterator[None]:
    """Send this thread's download progress to ``on_progress``; ``cancel`` stops the download."""
    token = _sink.set((on_progress, cancel))
    try:
        yield
    finally:
        _sink.reset(token)


def read_progress(path: Path) -> Optional[dict[str, Any]]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def report(label: Optional[str], done: int = 0, total: Optional[int] = None) -> None:
    """Say how far a download is. ``label`` None says that nothing is downloading now."""
    state = {} if label is None else {"label": label, "done": done, "total": total}
    sink = _sink.get()
    if sink is not None:
        sink[0](state)
    target = os.environ.get(ENV_VAR)
    if target:
        path = Path(target)
        try:
            tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps(state), encoding="utf-8")
            os.replace(tmp, path)
        except OSError:
            pass  # A progress note is never worth failing a download over.


def _check_stop() -> None:
    sink = _sink.get()
    if sink is not None and sink[1].is_set():
        raise Stopped("The download was stopped.")


class _Redirects(urllib.request.HTTPRedirectHandler):
    """A token meant for one host is not passed on to wherever it redirects to."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and urllib.parse.urlsplit(newurl).netloc != urllib.parse.urlsplit(req.full_url).netloc:
            new.remove_header("Authorization")
        return new


def _open(url: str, headers: dict[str, str]) -> Any:
    # Plain urllib: `hf_file` is the one to mind HF_HUB_OFFLINE, and llama.cpp comes from GitHub,
    # which that switch doesn't cover.
    return urllib.request.build_opener(_Redirects).open(urllib.request.Request(url, headers=headers), timeout=60)


def fetch(url: str, dest: Path, *, label: str, sha256: Optional[str] = None, size: Optional[int] = None,
          headers: Optional[dict[str, str]] = None) -> None:
    """Download ``url`` to ``dest``, carrying on from an earlier try's ``dest.part``."""
    from filelock import FileLock

    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    # Two processes (a search and an index update) must not write the same file at once.
    with FileLock(str(part) + ".lock"):
        # Someone else finished it while we waited, or an earlier run got this far.
        if dest.is_file() and (size is None or dest.stat().st_size == size) and (not sha256 or _sha256(dest) == sha256):
            return
        for attempt in (1, 2):
            try:
                _fetch_once(url, part, label=label, size=size, headers=headers or {})
                if size is not None and part.stat().st_size != size:
                    raise OSError(f"Download of {url} ended early; try again to get the rest")
                if sha256 and _sha256(part) != sha256:
                    part.unlink(missing_ok=True)
                    if attempt == 1:
                        continue  # A damaged part from an earlier try: once more from the start.
                    raise RuntimeError(f"Download of {url} didn't match its expected checksum")
                os.replace(part, dest)
                return
            finally:
                report(None)


def _fetch_once(url: str, part: Path, *, label: str, size: Optional[int], headers: dict[str, str]) -> None:
    have = part.stat().st_size if part.is_file() else 0
    if size is not None and have > size:
        part.unlink()
        have = 0
    if size is not None and have == size:
        return
    _check_stop()
    ask = {**headers, "Accept-Encoding": "identity"}
    if have:
        ask["Range"] = f"bytes={have}-"
    try:
        response = _open(url, ask)
    except urllib.error.HTTPError as exc:
        if not (have and exc.code == 416):  # 416: nothing left after what we have.
            raise
        if size is None:
            return
        part.unlink()
        return _fetch_once(url, part, label=label, size=size, headers=headers)
    with response:
        if have and response.status != 206:
            have = 0  # The server sends the whole file again.
        length = response.headers.get("content-length")
        total = size if size is not None else (have + int(length) if length else None)
        done, last = have, 0.0
        report(label, done, total)
        with part.open("ab" if have else "wb") as out:
            # read1 returns what has arrived, so Stop doesn't wait for a whole block.
            while block := response.read1(_BLOCK):
                out.write(block)
                done += len(block)
                _check_stop()
                if time.monotonic() - last >= _EVERY:
                    last = time.monotonic()
                    report(label, done, total)
        report(label, done, total)
        if total is not None and done < total:
            raise OSError(f"Download of {url} ended early; try again to get the rest")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(_BLOCK):
            _check_stop()
            digest.update(block)
    return digest.hexdigest()


def hf_file(repo: str, name: str, *, revision: Optional[str], label: str) -> Path:
    """One file from the Hugging Face Hub, in the usual cache, resumable and with progress.

    The file is fetched here and put where the cache keeps it; ``hf_hub_download`` then finds it
    there and only links it. Already cached files are returned without going online.
    """
    from huggingface_hub import constants, get_hf_file_metadata, hf_hub_download, hf_hub_url
    from huggingface_hub.errors import LocalEntryNotFoundError
    from huggingface_hub.file_download import repo_folder_name
    from huggingface_hub.utils import build_hf_headers

    try:
        return Path(hf_hub_download(repo, name, revision=revision, local_files_only=True))
    except LocalEntryNotFoundError:
        if constants.HF_HUB_OFFLINE:
            raise
    url = hf_hub_url(repo, name, revision=revision)
    try:
        meta = get_hf_file_metadata(url)
    except Exception:
        meta = None  # The library's own download says what is wrong.
    if meta is not None and meta.etag and meta.size is not None:
        blob = Path(constants.HF_HUB_CACHE) / repo_folder_name(repo_id=repo, repo_type="model") / "blobs" / meta.etag
        if not blob.is_file():
            # Large files are named after their SHA-256, so they can be checked.
            sha = meta.etag if len(meta.etag) == 64 else None
            fetch(url, blob, label=label, size=meta.size, sha256=sha, headers=build_hf_headers())
    return Path(hf_hub_download(repo, name, revision=revision))


@contextlib.contextmanager
def watching(folder: Path, label: str) -> Iterator[None]:
    """Progress for a download a library does itself: how big ``folder`` has grown."""
    finished = threading.Event()
    context = contextvars.copy_context()

    def size() -> int:
        total = 0
        for path in Path(folder).glob("blobs/*"):
            with contextlib.suppress(OSError):
                total += path.stat().st_size
        return total

    def watch() -> None:
        while not finished.wait(0.5):
            context.run(report, label, size(), None)

    report(label, size(), None)
    thread = threading.Thread(target=watch, name="evsearch-download-progress", daemon=True)
    thread.start()
    try:
        yield
    finally:
        finished.set()
        thread.join(2)
        report(None)
