"""Linux replacements for the macOS helper's telemetry and the launchd schedule.

Everything here is weight-free and safe to import on any platform. Readers
take their ``/sys`` root as an argument so they can be tested against a fake
tree, and the systemd units are plain text, so they render and test anywhere.

Telemetry sources, all readable without privileges:

* Power: ``/sys/class/power_supply`` (AC adapters and system batteries; a
  wireless mouse's battery has ``scope=Device`` and is ignored).
* Low power: ``/sys/firmware/acpi/platform_profile`` reads ``low-power`` when
  the power saver profile is on (power-profiles-daemon, TLP, tuned).
* Thermal: ``/sys/class/thermal`` zones against their own trip points.
* Input idle: GNOME's ``org.gnome.Mutter.IdleMonitor`` over D-Bus, else the
  X11 screensaver extension. Neither exists on other Wayland desktops, so idle
  is reported as unknown there rather than guessed.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import re
import shlex
import shutil
import subprocess
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from . import fs_guards
from ._compiled import compiled_executable
from .macos_helper import SystemTelemetry

DEFAULT_UNIT_NAME = "evsearch-watch"
_DEFAULT_TIMES = ("02:00", "13:00")
SYS_ROOT = Path("/sys")
# Variables a scheduled run needs to find the same model and backend as the shell.
# Secrets such as HF_TOKEN are never copied into a unit file.
_CARRIED_ENV = ("HF_HOME", "HF_HUB_CACHE", "EVSEARCH_BACKEND", "EVSEARCH_DEVICE", "EVSEARCH_DTYPE", "EVSEARCH_MODEL")


def _config_home(env: Mapping[str, str] | None = None) -> Path:
    env = os.environ if env is None else env
    base = env.get("XDG_CONFIG_HOME", "")
    return Path(base) if base and Path(base).is_absolute() else Path.home() / ".config"


# --- Documents ----------------------------------------------------------------------

_USER_DIR_LINE = re.compile(r'^\s*XDG_DOCUMENTS_DIR\s*=\s*"((?:[^"\\]|\\.)*)"\s*$')


def documents_dir(env: Mapping[str, str] | None = None, home: Path | None = None) -> Path:
    """The XDG Documents folder, which desktops localize (``~/Documentos``, ``~/Dokumente``).

    Reads ``XDG_DOCUMENTS_DIR`` from the environment, then from
    ``$XDG_CONFIG_HOME/user-dirs.dirs`` (written by xdg-user-dirs). A folder set
    to the home itself means "disabled" in that spec, so it falls back to
    ``~/Documents`` rather than watching the whole home.
    """
    env = os.environ if env is None else env
    home = Path.home() if home is None else home
    fallback = home / "Documents"

    def resolve(value: str) -> Path | None:
        value = value.replace('\\"', '"').replace("\\\\", "\\")
        if value.startswith("$HOME"):
            path = Path(str(home) + value[len("$HOME"):])
        elif value.startswith("/"):
            path = Path(value)
        else:
            return None
        return None if path == home else path

    if value := env.get("XDG_DOCUMENTS_DIR"):
        if (path := resolve(value)) is not None:
            return path
    config = Path(env["XDG_CONFIG_HOME"]) if env.get("XDG_CONFIG_HOME") else home / ".config"
    try:
        lines = (config / "user-dirs.dirs").read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        return fallback
    for line in lines:
        if match := _USER_DIR_LINE.match(line):
            return resolve(match.group(1)) or fallback
    return fallback


# --- Power and thermal --------------------------------------------------------------

def _read(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def read_power_supplies(sys_root: Path = SYS_ROOT) -> list[dict[str, str]]:
    """Each power supply's type, online, status and scope attributes (those it has)."""
    supplies = []
    try:
        entries = sorted((sys_root / "class" / "power_supply").iterdir())
    except OSError:
        return supplies
    for entry in entries:
        fields = {name: value for name in ("type", "online", "status", "scope")
                  if (value := _read(entry / name)) is not None}
        if fields:
            supplies.append(fields)
    return supplies


def on_battery_from_supplies(supplies: Iterable[Mapping[str, str]]) -> bool:
    """True only when a system battery is discharging and no AC adapter is online.

    Desktops have no battery and report False. Batteries in peripherals
    (``scope=Device``) are not the system's.
    """
    supplies = list(supplies)
    mains_online = any(s.get("type") in {"Mains", "USB", "USB_C", "USB_PD"} and s.get("online") == "1"
                       for s in supplies)
    discharging = any(s.get("type") == "Battery" and s.get("scope", "System") != "Device"
                      and s.get("status") == "Discharging" for s in supplies)
    return discharging and not mains_online


def low_power_from_profile(profile: str | None) -> bool:
    """The ACPI platform profile that power saver modes select."""
    return (profile or "").strip().lower() == "low-power"


def read_thermal_zones(sys_root: Path = SYS_ROOT) -> list[tuple[int, list[tuple[str, int]]]]:
    """Each zone's temperature and trip points, in millidegrees Celsius."""
    zones = []
    try:
        entries = sorted((sys_root / "class" / "thermal").glob("thermal_zone*"))
    except OSError:
        return zones
    for zone in entries:
        temp = _read(zone / "temp")
        if temp is None or not temp.lstrip("-").isdigit():
            continue
        trips = []
        for trip_type in sorted(zone.glob("trip_point_*_type")):
            kind = _read(trip_type)
            value = _read(trip_type.with_name(trip_type.name.replace("_type", "_temp")))
            if kind and value and value.lstrip("-").isdigit():
                trips.append((kind, int(value)))
        zones.append((int(temp), trips))
    return zones


def thermal_state_from_zones(zones: Iterable[tuple[int, Iterable[tuple[str, int]]]]) -> str:
    """Map zones onto macOS thermal states, by the trip points each zone itself declares.

    At or above a ``critical`` trip is critical, a ``hot`` trip serious (Watch
    holds for both), a ``passive`` trip fair (the kernel is already throttling).
    Trips at or below 0 C are placeholders some firmware reports, and are ignored.
    """
    rank = {"nominal": 0, "fair": 1, "serious": 2, "critical": 3}
    level = {"passive": "fair", "hot": "serious", "critical": "critical"}
    state = "nominal"
    for temp, trips in zones:
        for kind, trip in trips:
            mapped = level.get(kind)
            if mapped and trip > 0 and temp >= trip and rank[mapped] > rank[state]:
                state = mapped
    return state


# --- Input idle ------------------------------------------------------------------------

_MUTTER_IDLE = (
    "--session", "--dest", "org.gnome.Mutter.IdleMonitor",
    "--object-path", "/org/gnome/Mutter/IdleMonitor/Core",
    "--method", "org.gnome.Mutter.IdleMonitor.GetIdletime",
)
_GDBUS_REPLY = re.compile(r"^\(\s*(?:uint64\s+)?(\d+)\s*,?\s*\)$")


def parse_gdbus_idle(output: str) -> float | None:
    """Seconds from ``gdbus call`` output such as ``(uint64 12345,)`` (milliseconds)."""
    match = _GDBUS_REPLY.match(output.strip())
    return int(match.group(1)) / 1000.0 if match else None


def _mutter_idle_seconds() -> float | None:
    gdbus = shutil.which("gdbus")
    if gdbus is None:
        raise FileNotFoundError("gdbus not installed")
    result = subprocess.run([gdbus, "call", *_MUTTER_IDLE], stdin=subprocess.DEVNULL,
                            capture_output=True, text=True, timeout=2, check=False)
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or "GNOME idle monitor unavailable")
    return parse_gdbus_idle(result.stdout)


class _XScreenSaverInfo(ctypes.Structure):
    _fields_ = [("window", ctypes.c_ulong), ("state", ctypes.c_int), ("kind", ctypes.c_int),
                ("til_or_since", ctypes.c_ulong), ("idle", ctypes.c_ulong), ("event_mask", ctypes.c_ulong)]


class _X11Idle:
    """XScreenSaverQueryInfo on the session's display; one connection per process."""

    def __init__(self, display_name: str) -> None:
        xlib_name, xss_name = ctypes.util.find_library("X11"), ctypes.util.find_library("Xss")
        if not (xlib_name and xss_name):
            raise FileNotFoundError("libX11 or libXss not installed")
        self._x = ctypes.CDLL(xlib_name)
        self._xss = ctypes.CDLL(xss_name)
        self._x.XOpenDisplay.argtypes = [ctypes.c_char_p]
        self._x.XOpenDisplay.restype = ctypes.c_void_p
        self._x.XDefaultRootWindow.argtypes = [ctypes.c_void_p]
        self._x.XDefaultRootWindow.restype = ctypes.c_ulong
        self._xss.XScreenSaverAllocInfo.restype = ctypes.POINTER(_XScreenSaverInfo)
        self._xss.XScreenSaverQueryInfo.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.POINTER(_XScreenSaverInfo)]
        self._display = self._x.XOpenDisplay(display_name.encode())
        if not self._display:
            raise OSError(f"cannot open X display {display_name}")
        self._info = self._xss.XScreenSaverAllocInfo()

    def __call__(self) -> float | None:
        root = self._x.XDefaultRootWindow(self._display)
        if not self._xss.XScreenSaverQueryInfo(self._display, root, self._info):
            return None
        return self._info.contents.idle / 1000.0


class IdleReader:
    """The first idle source that answers, remembered for the life of the process."""

    def __init__(self, env: Mapping[str, str] | None = None) -> None:
        self._env = os.environ if env is None else env
        self._source: Any = None
        self.name = "unknown"
        self._probed = False

    def _probe(self) -> None:
        self._probed = True
        try:
            _mutter_idle_seconds()
            self._source, self.name = _mutter_idle_seconds, "gnome-mutter"
            return
        except Exception:  # noqa: BLE001 - not GNOME, no session bus, or no gdbus
            pass
        display = self._env.get("DISPLAY")
        if display:
            try:
                self._source, self.name = _X11Idle(display), "x11-screensaver"
            except Exception:  # noqa: BLE001 - no X server or no libXss
                self._source = None

    def __call__(self) -> float | None:
        if not self._probed:
            self._probe()
        if self._source is None:
            return None
        try:
            return self._source()
        except Exception:  # noqa: BLE001 - session ended or bus restarted; report unknown
            return None


_idle_reader: IdleReader | None = None


def idle_seconds() -> float | None:
    global _idle_reader
    if _idle_reader is None:
        _idle_reader = IdleReader()
    return _idle_reader()


def system_telemetry(sys_root: Path = SYS_ROOT, *, idle: Any = None) -> SystemTelemetry:
    """Power, thermal and input idle telemetry; missing sources read as nominal or unknown."""
    idle_fn = idle_seconds if idle is None else idle
    return SystemTelemetry(
        low_power=low_power_from_profile(_read(sys_root / "firmware" / "acpi" / "platform_profile")),
        thermal_state=thermal_state_from_zones(read_thermal_zones(sys_root)),
        on_battery=on_battery_from_supplies(read_power_supplies(sys_root)),
        non_self_cpu_load=None,
        num_cores=os.cpu_count() or 8,
        hid_idle_seconds=idle_fn() if sys.platform.startswith("linux") or idle is not None else None,
    )


def telemetry_dict() -> dict[str, Any]:
    return asdict(system_telemetry())


# --- systemd user timer -----------------------------------------------------------------

_SPECIAL = re.compile(r'[\s"\'\\;$%]')


def systemd_quote(arg: str) -> str:
    """Quote one ExecStart word for systemd (not a shell): ``%`` and ``$`` are doubled."""
    escaped = arg.replace("%", "%%").replace("$", "$$")
    if not escaped or _SPECIAL.search(arg):
        return '"' + escaped.replace("\\", "\\\\").replace('"', '\\"') + '"'
    return escaped


def _scheduled_args(watch_args: Sequence[fs_guards.PathLike]) -> list[str]:
    from .windows_platform import _scheduled_args as shared

    return shared(watch_args)


def _check_times(times: Iterable[str]) -> list[str]:
    checked = []
    for at in times:
        hour, _, minute = at.partition(":")
        if not (hour.isdigit() and minute.isdigit() and int(hour) < 24 and int(minute) < 60):
            raise ValueError(f"invalid HH:MM time: {at!r}")
        checked.append(f"{int(hour):02d}:{int(minute):02d}")
    return checked


def render_service_unit(
    *,
    watch_args: Sequence[fs_guards.PathLike],
    environment: Mapping[str, str] | None = None,
    description: str = "evsearch background indexing slice (10 minutes, AC power only)",
    catch_up: bool = False,
) -> str:
    """A oneshot user service equivalent to the macOS LaunchAgent's job.

    It starts only on AC power, runs at the lowest CPU and I/O priority, and is
    stopped after 15 minutes as on Windows. systemd never starts a second copy
    of a oneshot service that is still running.
    """
    if catch_up:
        from .windows_platform import _catch_up_args

        args = _catch_up_args(watch_args)
    else:
        args = _scheduled_args(watch_args)
    lines = [
        "[Unit]",
        f"Description={description}",
        "Documentation=https://github.com/Anatidaephobic/evsearch/blob/main/README.md",
        "ConditionACPower=true",
        "",
        "[Service]",
        "Type=oneshot",
        f"ExecStart={' '.join(systemd_quote(arg) for arg in args)}",
    ]
    for key, value in sorted((environment or {}).items()):
        lines.append(f"Environment={systemd_quote(f'{key}={value}')}")
    if catch_up:
        # The run sets its own priority (low while you might be using the computer, normal overnight)
        # and its own time budget (up to the end of the overnight hours).
        lines += ["TimeoutStartSec=8h", ""]
    else:
        lines += [
            "Nice=19",
            "CPUSchedulingPolicy=idle",
            "IOSchedulingClass=idle",
            "TimeoutStartSec=15min",
            "",
        ]
    return "\n".join(lines)


def render_timer_unit(
    *, times: Iterable[str] = _DEFAULT_TIMES, unit_name: str = DEFAULT_UNIT_NAME, hourly: bool = False,
) -> str:
    """Twice-daily calendar timer (or hourly at :05 for catch-up). Missed runs are skipped
    (``Persistent=false``), as on Windows."""
    calendar = ["OnCalendar=*-*-* *:05:00"] if hourly else [f"OnCalendar=*-*-* {at}:00" for at in _check_times(times)]
    lines = [
        "[Unit]",
        f"Description=Run {unit_name}.service {'every hour' if hourly else 'twice a day'}",
        "",
        "[Timer]",
        *calendar,
        "Persistent=false",
        "AccuracySec=1min",
        f"Unit={unit_name}.service",
        "",
        "[Install]",
        "WantedBy=timers.target",
        "",
    ]
    return "\n".join(lines)


def _carried_environment(env: Mapping[str, str]) -> dict[str, str]:
    return {key: env[key] for key in _CARRIED_ENV if env.get(key)}


def build_setup_plan(
    *,
    unit_dir: fs_guards.PathLike | None = None,
    watch_paths: Iterable[fs_guards.PathLike] | None = None,
    db_path: fs_guards.PathLike = Path.home() / ".local/share/evsearch/index_v2.db",
    unit_name: str = DEFAULT_UNIT_NAME,
    rule_args: Sequence[str] = (),
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Return the systemd user units and instructions; never writes or enables anything.

    `rule_args` are the folder-rule flags (--include, --include-system, --allow, --deny) to carry
    into the scheduled command, so the timer indexes what the dry run showed.
    """
    env = os.environ if env is None else env
    rule_args = [str(arg) for arg in rule_args]
    units = Path(unit_dir).expanduser().absolute() if unit_dir else _config_home(env) / "systemd" / "user"
    db = Path(db_path).expanduser().absolute()
    if watch_paths is None:
        watch_paths = (documents_dir(env),)
    roots = [str(Path(path).expanduser().absolute()) for path in watch_paths]
    # A user unit does not inherit the shell's PATH or virtualenv; pin the console script.
    found = compiled_executable() or shutil.which("evsearch")
    evsearch = str(Path(found).absolute()) if found else str(Path(sys.executable).with_name("evsearch"))
    carried = _carried_environment(env)
    watch_args = [evsearch, "watch", "--db", str(db), *rule_args, "--", *roots]
    service = render_service_unit(watch_args=watch_args, environment=carried)
    timer = render_timer_unit(unit_name=unit_name)
    service_path, timer_path = units / f"{unit_name}.service", units / f"{unit_name}.timer"
    catch_up_name = f"{unit_name}-catchup"
    catch_up_service = render_service_unit(
        watch_args=watch_args, environment=carried, catch_up=True,
        description="evsearch catch-up: extra indexing while a first index has a backlog (AC power only)",
    )
    catch_up_timer = render_timer_unit(unit_name=catch_up_name, hourly=True)
    catch_up_service_path = units / f"{catch_up_name}.service"
    catch_up_timer_path = units / f"{catch_up_name}.timer"
    dry_run = shlex.join([evsearch, "watch", "--dry-run", "--db", str(db), *rule_args, "--", *roots])
    return {
        "unit_name": unit_name,
        "service_path": str(service_path),
        "timer_path": str(timer_path),
        "watch_paths": roots,
        "db_path": str(db),
        "rule_args": rule_args,
        "evsearch_executable": evsearch,
        "environment": carried,
        "service_unit": service,
        "timer_unit": timer,
        "catch_up_unit_name": catch_up_name,
        "catch_up_service_path": str(catch_up_service_path),
        "catch_up_timer_path": str(catch_up_timer_path),
        "catch_up_service_unit": catch_up_service,
        "catch_up_timer_unit": catch_up_timer,
        "instructions": [
            "Optional, for OCR of screenshots and scanned PDFs: install tesseract from your distribution "
            "(apt install tesseract-ocr, dnf install tesseract, pacman -S tesseract) or "
            "pip install \"evsearch[linux-ocr]\" for RapidOCR.",
            "For HTML pages, install Chromium or Google Chrome (or set EVSEARCH_HTML_BROWSER).",
            "Install ffmpeg for audio and video from your distribution.",
            f"Check a dry run first: {dry_run}",
            f"Enable the twice-daily timer (no root needed): systemctl --user daemon-reload && "
            f"systemctl --user enable --now {unit_name}.timer",
            f"Optional, to build a first index faster: systemctl --user enable --now {catch_up_name}.timer. "
            "It only works while the index has a backlog, as your catch_up setting says (overnight by "
            "default: leave the computer on and plugged in overnight).",
            f"Check it with: systemctl --user list-timers {unit_name}.timer; "
            f"read its runs with: journalctl --user -u {unit_name}.service",
            f"Remove it later with: systemctl --user disable --now {unit_name}.timer {catch_up_name}.timer, "
            f"then delete {service_path}, {timer_path}, {catch_up_service_path} and {catch_up_timer_path}",
        ],
    }


def write_units(plan: dict[str, Any]) -> list[Path]:
    """Write the plan's service and timer files; enabling them is left to the user."""
    written = []
    files = [("service_path", "service_unit"), ("timer_path", "timer_unit"),
             ("catch_up_service_path", "catch_up_service_unit"), ("catch_up_timer_path", "catch_up_timer_unit")]
    for key, text in ((key, plan[unit]) for key, unit in files if plan.get(unit)):
        path = Path(plan[key])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        written.append(path)
    return written
