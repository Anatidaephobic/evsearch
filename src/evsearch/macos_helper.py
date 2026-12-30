"""Bundle setup and weight-free stdio client for the native macOS helper."""

from __future__ import annotations

import json
import math
import os
import plistlib
import shlex
import shutil
import stat
import subprocess
from collections.abc import Iterable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from . import fs_guards
from ._compiled import compiled_executable

HELPER_SWIFT_PATH = Path(__file__).with_name("swift") / "EvsearchHelper.swift"
DEFAULT_HELPER_APP = Path.home() / "Applications" / "EvsearchHelper.app"
DEFAULT_SIGNER_CN = "Evsearch Local Signer"
DEFAULT_LAUNCHAGENT_LABEL = "local.evsearch.watch"
DEFAULT_LAUNCHAGENT_PLIST = Path.home() / "Library" / "LaunchAgents" / f"{DEFAULT_LAUNCHAGENT_LABEL}.plist"
CATCH_UP_LAUNCHAGENT_LABEL = "local.evsearch.watch-catchup"
MAX_HTML_RENDER_BYTES = 2 * 1024 * 1024
DEFAULT_PDF_RENDER_EDGE = 1600
MAX_PDF_RENDER_EDGE = 2048

_EXECUTABLE = Path("Contents/MacOS/EvsearchHelper")
_DEFAULT_CALENDAR_INTERVALS = ({"Hour": 2, "Minute": 0}, {"Hour": 13, "Minute": 0})
_DEFAULT_LOG_DIR = Path.home() / "Library" / "Logs" / "evsearch"
_FRAMEWORKS = ("Foundation", "AppKit", "Vision", "WebKit", "IOKit", "CoreGraphics", "PDFKit")


@dataclass(frozen=True)
class SystemTelemetry:
    """Native power, thermal, and input telemetry; the legacy CPU field is a load average."""

    low_power: bool
    thermal_state: str
    on_battery: bool
    non_self_cpu_load: float | None
    num_cores: int
    hid_idle_seconds: float | None


@dataclass(frozen=True)
class PdfPageInfo:
    """One 1-based page's text and a best-effort artwork hint for routing."""

    page_number: int
    text: str
    has_visual_layout: bool


def _xml_plist(values: dict[str, Any]) -> str:
    return plistlib.dumps(values, fmt=plistlib.FMT_XML).decode("utf-8")


def _absolute(path: fs_guards.PathLike) -> Path:
    return Path(path).expanduser().absolute()


def render_info_plist(*, bundle_identifier: str = "local.evsearch.helper", version: str = "0.2.0") -> str:
    """Render an agent-style app's Info.plist without touching the filesystem."""
    return _xml_plist({
        "CFBundleExecutable": _EXECUTABLE.name,
        "CFBundleIdentifier": bundle_identifier,
        "CFBundleInfoDictionaryVersion": "6.0",
        "CFBundleName": _EXECUTABLE.name,
        "CFBundlePackageType": "APPL",
        "CFBundleShortVersionString": version,
        "CFBundleVersion": version,
        "LSUIElement": True,
    })


def render_launchd_plist(
    *,
    helper_executable: fs_guards.PathLike,
    watch_args: Sequence[fs_guards.PathLike],
    calendar_intervals: Iterable[Mapping[str, int]] = _DEFAULT_CALENDAR_INTERVALS,
    label: str = DEFAULT_LAUNCHAGENT_LABEL,
    log_dir: fs_guards.PathLike = _DEFAULT_LOG_DIR,
) -> str:
    """Render a scheduled LaunchAgent; ``watch_args`` starts with its target executable."""
    args = [os.fspath(arg) for arg in watch_args]
    if not args or not args[0]:
        raise ValueError("watch_args must start with the target executable")
    end = args.index("--") if "--" in args else len(args)
    budget_indices = [i for i, arg in enumerate(args[:end])
                      if arg == "--max-minutes" or arg.startswith("--max-minutes=")]
    if budget_indices:
        if len(budget_indices) != 1:
            raise ValueError("duplicate --max-minutes in watch_args")
        i = budget_indices[0]
        if args[i] == "--max-minutes=10":
            args[i:i + 1] = ["--max-minutes", "10"]
        elif args[i:min(i + 2, end)] != ["--max-minutes", "10"]:
            raise ValueError("scheduled watch jobs require --max-minutes 10")
    else:
        args[end:end] = ["--max-minutes", "10"]
    logs = _absolute(log_dir)
    return _xml_plist({
        "Label": label,
        "ProgramArguments": [str(_absolute(helper_executable)), "exec", "--", *args],
        "StartCalendarInterval": [dict(interval) for interval in calendar_intervals],
        "ProcessType": "Background",
        "LowPriorityBackgroundIO": True,
        "Nice": 19,
        "StandardOutPath": str(logs / f"{label}.out.log"),
        "StandardErrorPath": str(logs / f"{label}.err.log"),
    })


def render_catch_up_plist(
    *,
    helper_executable: fs_guards.PathLike,
    watch_args: Sequence[fs_guards.PathLike],
    label: str = CATCH_UP_LAUNCHAGENT_LABEL,
    log_dir: fs_guards.PathLike = _DEFAULT_LOG_DIR,
) -> str:
    """The hourly catch-up LaunchAgent: `watch --catch-up` at :05 past every hour.

    The run does nothing unless the index has a backlog, picks its own time budget and priority (low
    while you might be using the Mac, normal overnight), and keeps the Mac awake with caffeinate while
    it works. launchd runs a missed hour once the Mac wakes; it never wakes the Mac itself.
    """
    from .windows_platform import _catch_up_args

    args = _catch_up_args(watch_args)
    logs = _absolute(log_dir)
    return _xml_plist({
        "Label": label,
        "ProgramArguments": [str(_absolute(helper_executable)), "exec", "--", *args],
        "StartCalendarInterval": [{"Minute": 5}],
        "ProcessType": "Standard",
        "StandardOutPath": str(logs / f"{label}.out.log"),
        "StandardErrorPath": str(logs / f"{label}.err.log"),
    })


def compile_helper_app(
    app_dir: fs_guards.PathLike,
    *,
    swiftc: fs_guards.PathLike = "/usr/bin/swiftc",
    sign_identity: str | None = None,
) -> Path:
    """Build only at ``app_dir`` and optionally sign using an existing identity."""
    app = _absolute(app_dir)
    executable = app / _EXECUTABLE
    executable.parent.mkdir(parents=True, exist_ok=True)
    (app / "Contents" / "Info.plist").write_text(render_info_plist(), encoding="utf-8")
    command = [os.fspath(swiftc), "-O", "-swift-version", "6", "-warnings-as-errors",
               str(HELPER_SWIFT_PATH), "-o", str(executable)]
    for framework in _FRAMEWORKS:
        command.extend(("-framework", framework))
    subprocess.run(command, check=True)
    if sign_identity is not None:
        subprocess.run(["/usr/bin/codesign", "--force", "--sign", sign_identity, str(app)], check=True)
    return executable


def build_setup_plan(
    *,
    app_dir: fs_guards.PathLike = DEFAULT_HELPER_APP,
    plist_path: fs_guards.PathLike = DEFAULT_LAUNCHAGENT_PLIST,
    watch_paths: Iterable[fs_guards.PathLike] = (Path.home() / "Documents",),
    db_path: fs_guards.PathLike = Path.home() / ".local/share/evsearch/index_v2.db",
    signer_cn: str = DEFAULT_SIGNER_CN,
    rule_args: Sequence[str] = (),
    preflight_paths: Optional[Iterable[fs_guards.PathLike]] = None,
) -> dict[str, Any]:
    """Return setup artifacts and instructions; never build, sign, or install anything.

    `rule_args` are the folder-rule flags carried into the LaunchAgent's watch command.
    `preflight_paths` are the folders to check access to, when they aren't `watch_paths`
    (a command that reads saved settings with --config names no folders itself).
    """
    app, plist, db = map(_absolute, (app_dir, plist_path, db_path))
    helper = app / _EXECUTABLE
    roots = [str(_absolute(path)) for path in watch_paths]
    checked = roots if preflight_paths is None else [str(_absolute(path)) for path in preflight_paths]
    # launchd does not inherit the interactive shell's PATH.
    evsearch = _absolute(compiled_executable() or shutil.which("evsearch") or Path.home() / ".local/bin/evsearch")
    watch_args = [evsearch, "watch", "--db", db, *map(str, rule_args), "--", *roots]
    launchd = render_launchd_plist(helper_executable=helper, watch_args=watch_args)
    catch_up = render_catch_up_plist(helper_executable=helper, watch_args=watch_args)
    catch_up_plist = plist.with_name(f"{CATCH_UP_LAUNCHAGENT_LABEL}.plist")
    return {
        "app_dir": str(app),
        "helper_executable": str(helper),
        "plist_path": str(plist),
        "watch_paths": roots,
        "db_path": str(db),
        "signer_cn": signer_cn,
        "info_plist": render_info_plist(),
        "launchd_plist": launchd,
        "catch_up_plist_path": str(catch_up_plist),
        "catch_up_launchd_plist": catch_up,
        "instructions": [
            f"In Keychain Access, use Certificate Assistant to create a Self Signed Root "
            f"with Certificate Type Code Signing, named {signer_cn!r}, in the login Keychain. "
            "Reuse that identity on rebuilds.",
            f"Compile the app, then sign it with {shlex.join(['/usr/bin/codesign', '--force', '--sign', signer_cn, str(app)])}.",
            f"Add {app} in System Settings → Privacy & Security → Full Disk Access before scheduling the job.",
            f"Verify each scan root after granting access: {shlex.join([str(helper), 'preflight', *checked])}. "
            "Do not schedule the watch if any root is unreadable.",
            f"Create {_DEFAULT_LOG_DIR} and {plist.parent}, save the LaunchAgent plist at {plist}, then run "
            f'launchctl bootstrap "gui/$(id -u)" {shlex.quote(str(plist))}.',
            f"Optional, to build a first index faster: save the catch-up plist at {catch_up_plist} and run "
            f'launchctl bootstrap "gui/$(id -u)" {shlex.quote(str(catch_up_plist))}. It only works while the '
            "index has a backlog, as your catch_up setting says (overnight by default: leave the Mac plugged "
            "in and awake overnight; it keeps itself awake once a run starts).",
        ],
    }


def _local_file(path: fs_guards.PathLike) -> tuple[Path, os.stat_result]:
    path = _absolute(path)
    if fs_guards.is_dataless(path):
        raise ValueError(f"refusing dataless file: {path}")
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"expected a local regular file: {path}")
    return path, info


def _positive_int(value: int, name: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


class HelperClient:
    """One persistent helper subprocess per context; requests are synchronous and serial."""

    def __init__(
        self,
        helper_executable: fs_guards.PathLike = DEFAULT_HELPER_APP / _EXECUTABLE,
        *,
        command: Sequence[fs_guards.PathLike] | None = None,
    ) -> None:
        self._command = [os.fspath(arg) for arg in command] if command is not None else [
            str(_absolute(helper_executable)), "stdio",
        ]
        self._process: subprocess.Popen[str] | None = None
        self._request_id = 0

    def __enter__(self) -> HelperClient:
        if self._process is not None:
            raise RuntimeError("macOS helper is already running")
        self._process = subprocess.Popen(
            self._command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding="utf-8",
        )  # Inherit stderr so diagnostics never block on an unread pipe.
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        """Signal EOF and reap the subprocess, escalating if it does not exit."""
        process, self._process = self._process, None
        if process is None:
            return
        assert process.stdin is not None and process.stdout is not None
        try:
            with suppress(BrokenPipeError):
                process.stdin.close()
            try:
                process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
        finally:
            process.stdout.close()

    def _request(self, cmd: str, **fields: Any) -> dict[str, Any]:
        process = self._process
        if process is None:
            raise RuntimeError("macOS helper is not running; use HelperClient as a context manager")
        assert process.stdin is not None and process.stdout is not None
        self._request_id += 1
        request = {"id": self._request_id, "cmd": cmd, **fields}
        try:
            process.stdin.write(json.dumps(request, allow_nan=False) + "\n")
            process.stdin.flush()
            line = process.stdout.readline()
        except BrokenPipeError as exc:
            raise RuntimeError(f"macOS helper closed its input during {cmd}") from exc
        except UnicodeDecodeError as exc:
            raise RuntimeError(f"invalid macOS helper response encoding for {cmd}") from exc
        if not line:
            raise RuntimeError(f"unexpected EOF from macOS helper during {cmd}")
        try:
            response = json.loads(line)
        except ValueError as exc:
            raise RuntimeError(f"invalid macOS helper JSON response for {cmd}") from exc
        if (not isinstance(response, dict) or type(response.get("id")) is not int
                or response["id"] != self._request_id or type(response.get("ok")) is not bool):
            raise RuntimeError(f"invalid macOS helper response envelope for {cmd}")
        if not response["ok"]:
            raise RuntimeError(f"macOS helper {cmd}: {response.get('error', 'unknown error')}")
        result = response.get("result")
        if not isinstance(result, dict):
            raise RuntimeError(f"invalid macOS helper response result for {cmd}")
        return result

    def ping(self) -> bool:
        return self._request("ping").get("pong") is True

    def telemetry(self) -> SystemTelemetry:
        return SystemTelemetry(**self._request("telemetry"))

    def preflight(self, paths: Iterable[fs_guards.PathLike]) -> dict[str, dict[str, Any]]:
        return self._request("preflight", paths=[os.fspath(path) for path in paths])["results"]

    def ocr_image(self, path: fs_guards.PathLike, *, level: str = "fast") -> str:
        """Recognize text with Vision; opt in to accurate recognition with ``level="accurate"``."""
        if not isinstance(level, str) or level not in {"fast", "accurate"}:
            raise ValueError("OCR level must be fast or accurate")
        path, _ = _local_file(path)
        return self._request("ocr", path=str(path), level=level)["text"]

    def render_html(
        self,
        html_path: fs_guards.PathLike,
        out_dir: fs_guards.PathLike,
        *,
        max_viewports: int = 2,
        timeout_sec: float = 3.0,
    ) -> dict[str, Any]:
        html_path, info = _local_file(html_path)
        if info.st_size > MAX_HTML_RENDER_BYTES:
            raise ValueError(f"HTML file size exceeds {MAX_HTML_RENDER_BYTES} bytes: {html_path}")
        if type(max_viewports) is not int or max_viewports < 1:
            raise ValueError("max_viewports must be a positive integer")
        if not math.isfinite(timeout_sec) or timeout_sec <= 0:
            raise ValueError("timeout_sec must be positive and finite")
        return self._request(
            "render_html", path=str(html_path), out_dir=str(_absolute(out_dir)),
            max_viewports=min(max_viewports, 2), timeout_sec=min(timeout_sec, 3.0),
        )

    def pdf_page_count(self, pdf_path: fs_guards.PathLike) -> int:
        """Count pages without extracting text or rendering any pages."""
        path, _ = _local_file(pdf_path)
        return self._request("pdf_page_count", path=str(path))["page_count"]

    def extract_pdf_page(self, pdf_path: fs_guards.PathLike, page_number: int) -> PdfPageInfo:
        """Read text and an artwork hint from one 1-based page without rasterizing it."""
        page_number = _positive_int(page_number, "page_number")
        path, _ = _local_file(pdf_path)
        return PdfPageInfo(**self._request("extract_pdf_page", path=str(path), page_number=page_number))

    def render_pdf_page(
        self,
        pdf_path: fs_guards.PathLike,
        page_number: int,
        out_dir: fs_guards.PathLike,
        *,
        max_edge: int = DEFAULT_PDF_RENDER_EDGE,
    ) -> Path:
        """Render one 1-based page at up to 144 DPI and at most 2048 px per side.

        The caller owns the PNG; unlink it when done or use a TemporaryDirectory.
        """
        page_number = _positive_int(page_number, "page_number")
        max_edge = _positive_int(max_edge, "max_edge")
        path, _ = _local_file(pdf_path)
        return Path(self._request(
            "render_pdf_page", path=str(path), page_number=page_number,
            out_dir=str(_absolute(out_dir)), max_edge=min(max_edge, MAX_PDF_RENDER_EDGE),
        )["image"])
