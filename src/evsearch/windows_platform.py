"""Windows replacements for the macOS helper's telemetry and the launchd schedule.

Everything here is weight-free and safe to import on any platform. Functions
that call Win32 APIs return conservative defaults elsewhere, and the Task
Scheduler XML is plain text so it can be rendered and tested on macOS/Linux.
"""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
from collections.abc import Iterable, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from . import fs_guards
from ._compiled import compiled_executable
from .macos_helper import SystemTelemetry

DEFAULT_TASK_NAME = "evsearch-watch"
_DEFAULT_TIMES = ("02:00", "13:00")
_TASK_NS = "http://schemas.microsoft.com/windows/2004/02/mit/task"


def _local_app_data() -> Path:
    base = os.environ.get("LOCALAPPDATA")
    return Path(base) if base else Path.home() / "AppData" / "Local"


class _GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", ctypes.c_uint32), ("Data2", ctypes.c_uint16), ("Data3", ctypes.c_uint16),
        ("Data4", ctypes.c_ubyte * 8),
    ]


# FOLDERID_Documents, {FDD39AD0-238F-46AF-ADB4-6C85480369C7}.
_FOLDERID_DOCUMENTS = (0xFDD39AD0, 0x238F, 0x46AF, (0xAD, 0xB4, 0x6C, 0x85, 0x48, 0x03, 0x69, 0xC7))


def documents_dir() -> Path:
    """Return the user's Documents folder, following OneDrive or Group Policy redirection.

    On Windows, Known Folder Move often relocates Documents to
    ``%OneDrive%\\Documents``, so ``~/Documents`` may not exist. Elsewhere this is
    ``~/Documents``.
    """
    fallback = Path.home() / "Documents"
    if sys.platform != "win32":
        return fallback
    try:
        guid = _GUID(*_FOLDERID_DOCUMENTS[:3], (ctypes.c_ubyte * 8)(*_FOLDERID_DOCUMENTS[3]))
        shell32 = ctypes.WinDLL("shell32")
        ole32 = ctypes.WinDLL("ole32")
        shell32.SHGetKnownFolderPath.argtypes = [
            ctypes.POINTER(_GUID), ctypes.c_uint32, ctypes.c_void_p, ctypes.POINTER(ctypes.c_wchar_p),
        ]
        shell32.SHGetKnownFolderPath.restype = ctypes.c_long
        ole32.CoTaskMemFree.argtypes = [ctypes.c_void_p]
        out = ctypes.c_wchar_p()
        if shell32.SHGetKnownFolderPath(ctypes.byref(guid), 0, None, ctypes.byref(out)) != 0:
            return fallback
        try:
            return Path(out.value) if out.value else fallback
        finally:
            ole32.CoTaskMemFree(ctypes.cast(out, ctypes.c_void_p))
    except (AttributeError, OSError):
        return fallback


DEFAULT_TASK_XML = _local_app_data() / "evsearch" / f"{DEFAULT_TASK_NAME}.xml"
DEFAULT_LOG_DIR = _local_app_data() / "evsearch" / "logs"


class _SYSTEM_POWER_STATUS(ctypes.Structure):
    _fields_ = [
        ("ACLineStatus", ctypes.c_ubyte),
        ("BatteryFlag", ctypes.c_ubyte),
        ("BatteryLifePercent", ctypes.c_ubyte),
        ("SystemStatusFlag", ctypes.c_ubyte),  # 1 = battery saver on
        ("BatteryLifeTime", ctypes.c_uint32),
        ("BatteryFullLifeTime", ctypes.c_uint32),
    ]


class _LASTINPUTINFO(ctypes.Structure):
    _fields_ = [("cbSize", ctypes.c_uint32), ("dwTime", ctypes.c_uint32)]


def power_from_status(ac_line_status: int, system_status_flag: int) -> tuple[bool, bool]:
    """Return (low_power, on_battery) from SYSTEM_POWER_STATUS fields.

    ACLineStatus 0 is battery, 1 is AC and 255 is unknown (desktops report 1
    or 255); only an explicit 0 counts as battery so a desktop never holds.
    """
    return bool(system_status_flag & 1), ac_line_status == 0


def idle_seconds_from_ticks(now_ms: int, last_input_ms: int) -> float:
    """Both values are 32-bit millisecond tick counts that wrap every ~49.7 days."""
    return ((now_ms - last_input_ms) & 0xFFFFFFFF) / 1000.0


def system_telemetry() -> SystemTelemetry:
    """Power and input idle telemetry. Windows has no user-level thermal API."""
    low_power = on_battery = False
    idle: float | None = None
    if sys.platform == "win32":  # pragma: no cover - exercised on Windows
        kernel32 = ctypes.WinDLL("kernel32")
        status = _SYSTEM_POWER_STATUS()
        if kernel32.GetSystemPowerStatus(ctypes.byref(status)):
            low_power, on_battery = power_from_status(status.ACLineStatus, status.SystemStatusFlag)
        info = _LASTINPUTINFO(ctypes.sizeof(_LASTINPUTINFO), 0)
        # Only meaningful in the interactive session; a service session reports failure.
        if ctypes.WinDLL("user32").GetLastInputInfo(ctypes.byref(info)):
            kernel32.GetTickCount.restype = ctypes.c_uint32
            idle = idle_seconds_from_ticks(kernel32.GetTickCount(), info.dwTime)
    return SystemTelemetry(
        low_power=low_power, thermal_state="nominal", on_battery=on_battery,
        non_self_cpu_load=None, num_cores=os.cpu_count() or 8, hid_idle_seconds=idle,
    )


def telemetry_dict() -> dict[str, Any]:
    return asdict(system_telemetry())


def _scheduled_args(watch_args: Sequence[fs_guards.PathLike]) -> list[str]:
    args = [os.fspath(arg) for arg in watch_args]
    if not args or not args[0]:
        raise ValueError("watch_args must start with the target executable")
    end = args.index("--") if "--" in args else len(args)
    budget = [i for i, arg in enumerate(args[:end]) if arg == "--max-minutes" or arg.startswith("--max-minutes=")]
    if len(budget) > 1:
        raise ValueError("duplicate --max-minutes in watch_args")
    if budget:
        i = budget[0]
        if args[i] == "--max-minutes=10":
            args[i:i + 1] = ["--max-minutes", "10"]
        elif args[i:min(i + 2, end)] != ["--max-minutes", "10"]:
            raise ValueError("scheduled watch jobs require --max-minutes 10")
    else:
        args[end:end] = ["--max-minutes", "10"]
    return args


def _catch_up_args(watch_args: Sequence[fs_guards.PathLike]) -> list[str]:
    """The hourly catch-up command: `watch --catch-up ...`. It sets its own time budget."""
    args = [os.fspath(arg) for arg in watch_args]
    if not args or not args[0]:
        raise ValueError("watch_args must start with the target executable")
    end = args.index("--") if "--" in args else len(args)
    if any(arg == "--max-minutes" or arg.startswith("--max-minutes=") for arg in args[:end]):
        raise ValueError("catch-up jobs choose their own time budget; leave out --max-minutes")
    if "--catch-up" not in args[:end]:
        args[end:end] = ["--catch-up"]
    return args


def render_task_xml(
    *,
    watch_args: Sequence[fs_guards.PathLike],
    times: Iterable[str] = _DEFAULT_TIMES,
    start_date: str = "2026-01-01",
    description: str = "evsearch background indexing slice (10 minutes, AC power only).",
    catch_up: bool = False,
) -> str:
    """Render a Task Scheduler 1.2 definition equivalent to the macOS LaunchAgent.

    Twice-daily slices, at most 10 minutes each, only on AC power, below-normal
    priority, never two at once, and only while the user is signed in so input
    idle telemetry and the user's own folders are available.

    With `catch_up`, the hourly catch-up task instead: `watch --catch-up` every hour at :05, for up
    to 8 hours, at normal task priority (the run lowers its own priority when it should), still
    only on AC power and never two at once.
    """
    args = _catch_up_args(watch_args) if catch_up else _scheduled_args(watch_args)
    command, arguments = args[0], subprocess.list2cmdline(args[1:])
    triggers = []
    if catch_up:
        triggers.append(
            "    <CalendarTrigger>\n"
            "      <Repetition><Interval>PT1H</Interval><Duration>P1D</Duration>"
            "<StopAtDurationEnd>false</StopAtDurationEnd></Repetition>\n"
            f"      <StartBoundary>{start_date}T00:05:00</StartBoundary>\n"
            "      <Enabled>true</Enabled>\n"
            "      <ScheduleByDay><DaysInterval>1</DaysInterval></ScheduleByDay>\n"
            "    </CalendarTrigger>"
        )
        times = ()
    for at in times:
        hour, _, minute = at.partition(":")
        if not (hour.isdigit() and minute.isdigit() and int(hour) < 24 and int(minute) < 60):
            raise ValueError(f"invalid HH:MM time: {at!r}")
        triggers.append(
            "    <CalendarTrigger>\n"
            f"      <StartBoundary>{start_date}T{int(hour):02d}:{int(minute):02d}:00</StartBoundary>\n"
            "      <Enabled>true</Enabled>\n"
            "      <ScheduleByDay><DaysInterval>1</DaysInterval></ScheduleByDay>\n"
            "    </CalendarTrigger>"
        )
    return (
        '<?xml version="1.0" encoding="UTF-16"?>\n'
        f'<Task version="1.2" xmlns="{_TASK_NS}">\n'
        "  <RegistrationInfo>\n"
        f"    <Description>{escape(description)}</Description>\n"
        "  </RegistrationInfo>\n"
        "  <Triggers>\n" + "\n".join(triggers) + "\n  </Triggers>\n"
        "  <Principals>\n"
        '    <Principal id="Author">\n'
        "      <LogonType>InteractiveToken</LogonType>\n"
        "      <RunLevel>LeastPrivilege</RunLevel>\n"
        "    </Principal>\n"
        "  </Principals>\n"
        "  <Settings>\n"
        "    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>\n"
        "    <DisallowStartIfOnBatteries>true</DisallowStartIfOnBatteries>\n"
        "    <StopIfGoingOnBatteries>true</StopIfGoingOnBatteries>\n"
        "    <AllowHardTerminate>true</AllowHardTerminate>\n"
        "    <StartWhenAvailable>false</StartWhenAvailable>\n"
        "    <RunOnlyIfNetworkAvailable>false</RunOnlyIfNetworkAvailable>\n"
        "    <IdleSettings>\n"
        "      <StopOnIdleEnd>false</StopOnIdleEnd>\n"
        "      <RestartOnIdle>false</RestartOnIdle>\n"
        "    </IdleSettings>\n"
        "    <AllowStartOnDemand>true</AllowStartOnDemand>\n"
        "    <Enabled>true</Enabled>\n"
        "    <Hidden>false</Hidden>\n"
        "    <RunOnlyIfIdle>false</RunOnlyIfIdle>\n"
        "    <WakeToRun>false</WakeToRun>\n"
        f"    <ExecutionTimeLimit>{'PT8H' if catch_up else 'PT15M'}</ExecutionTimeLimit>\n"
        f"    <Priority>{5 if catch_up else 7}</Priority>\n"
        "  </Settings>\n"
        '  <Actions Context="Author">\n'
        "    <Exec>\n"
        f"      <Command>{escape(command)}</Command>\n"
        f"      <Arguments>{escape(arguments)}</Arguments>\n"
        "    </Exec>\n"
        "  </Actions>\n"
        "</Task>\n"
    )


def build_setup_plan(
    *,
    task_xml_path: fs_guards.PathLike = DEFAULT_TASK_XML,
    watch_paths: Iterable[fs_guards.PathLike] | None = None,
    db_path: fs_guards.PathLike = Path.home() / ".local/share/evsearch/index_v2.db",
    task_name: str = DEFAULT_TASK_NAME,
    rule_args: Sequence[str] = (),
) -> dict[str, Any]:
    """Return the scheduled-task definition and instructions; never registers anything.

    `rule_args` are the folder-rule flags (--include, --include-system, --allow, --deny) to carry
    into the scheduled command, so the task indexes what the dry run showed.
    """
    rule_args = [str(arg) for arg in rule_args]
    xml_path = Path(task_xml_path).expanduser().absolute()
    db = Path(db_path).expanduser().absolute()
    if watch_paths is None:
        watch_paths = (documents_dir(),)
    roots = [str(Path(path).expanduser().absolute()) for path in watch_paths]
    # Task Scheduler does not inherit a virtualenv's PATH; pin the console script.
    found = compiled_executable() or shutil.which("evsearch")
    evsearch = str(Path(found).absolute()) if found else str(Path(sys.executable).with_name("evsearch.exe"))
    watch_args = [evsearch, "watch", "--db", str(db), *rule_args, "--", *roots]
    xml = render_task_xml(watch_args=watch_args)
    catch_up_xml = render_task_xml(
        watch_args=watch_args, catch_up=True,
        description="evsearch catch-up: extra indexing while a first index has a backlog (AC power only).",
    )
    catch_up_name = f"{task_name} catch-up"
    catch_up_path = xml_path.with_name(xml_path.stem + "-catchup" + xml_path.suffix)
    create = subprocess.list2cmdline(["schtasks", "/Create", "/TN", task_name, "/XML", str(xml_path)])
    create_catch_up = subprocess.list2cmdline(["schtasks", "/Create", "/TN", catch_up_name, "/XML", str(catch_up_path)])
    return {
        "task_name": task_name,
        "task_xml_path": str(xml_path),
        "catch_up_task_name": catch_up_name,
        "catch_up_task_xml_path": str(catch_up_path),
        "catch_up_task_xml": catch_up_xml,
        "watch_paths": roots,
        "db_path": str(db),
        "rule_args": rule_args,
        "evsearch_executable": evsearch,
        "task_xml": xml,
        "instructions": [
            "Optional, for OCR of screenshots and rendered PDFs: pip install \"evsearch[windows-ocr]\" "
            "and add an OCR language in Settings > Time & language > Language & region.",
            "Install ffmpeg for audio and video (for example: winget install Gyan.FFmpeg).",
            f"Check a dry run first: {subprocess.list2cmdline([evsearch, 'watch', '--dry-run', '--db', str(db), *rule_args, '--', *roots])}",
            f"Register the twice-daily task from a normal (not elevated) terminal: {create}",
            f"Optional, to build a first index faster: register the hourly catch-up task too: {create_catch_up}. "
            "It only works while the index has a backlog, as your catch_up setting says (overnight by "
            "default: leave the computer on and plugged in overnight).",
            f"Remove them later with: schtasks /Delete /TN {task_name} /F and "
            f"{subprocess.list2cmdline(['schtasks', '/Delete', '/TN', catch_up_name, '/F'])}",
        ],
    }


def write_task_xml(plan: dict[str, Any]) -> Path:
    """Write the plan's task XML as UTF-16, which schtasks expects for /XML."""
    path = Path(plan["task_xml_path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(plan["task_xml"], encoding="utf-16")
    if plan.get("catch_up_task_xml"):
        Path(plan["catch_up_task_xml_path"]).write_text(plan["catch_up_task_xml"], encoding="utf-16")
    return path
