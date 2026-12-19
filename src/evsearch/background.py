"""Background updates that the app can turn on and off, with no terminal.

Windows registers the Task Scheduler tasks for the signed-in user; Linux enables the systemd
user timers. Both run `evsearch watch --config ...`, so they pick up the saved folders on every
run. macOS needs a signed helper and Full Disk Access, which can't be done from here yet.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

Runner = Callable[..., "subprocess.CompletedProcess[str]"]


def _run(command: Sequence[str], runner: Optional[Runner] = None) -> "subprocess.CompletedProcess[str]":
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
    run = runner or subprocess.run
    try:
        return run(list(command), capture_output=True, text=True, creationflags=flags, check=False, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return subprocess.CompletedProcess(list(command), 127, "", str(exc))


def supported(platform: str = sys.platform) -> bool:
    return platform == "win32" or platform.startswith("linux")


def _windows_names() -> tuple[str, str]:
    from .windows_platform import DEFAULT_TASK_NAME

    return DEFAULT_TASK_NAME, f"{DEFAULT_TASK_NAME} catch-up"


def _linux_names() -> tuple[str, str]:
    from .linux_platform import DEFAULT_UNIT_NAME

    return f"{DEFAULT_UNIT_NAME}.timer", f"{DEFAULT_UNIT_NAME}-catchup.timer"


def status(*, platform: str = sys.platform, runner: Optional[Runner] = None) -> dict[str, Any]:
    """Whether background updates are on. Never changes anything."""
    if not supported(platform):
        return {"supported": False, "enabled": False}
    if platform == "win32":
        name, _ = _windows_names()
        enabled = _run(["schtasks", "/Query", "/TN", name], runner).returncode == 0
    else:
        timer, _ = _linux_names()
        result = _run(["systemctl", "--user", "is-enabled", timer], runner)
        enabled = result.returncode == 0 and result.stdout.strip() == "enabled"
    return {"supported": True, "enabled": enabled}


def _check(result: "subprocess.CompletedProcess[str]", what: str) -> None:
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip().splitlines()
        raise RuntimeError(f"Couldn't {what}: {detail[-1] if detail else f'exit {result.returncode}'}")


def enable(*, config_path: Path, db_path: Path, platform: str = sys.platform,
           runner: Optional[Runner] = None) -> dict[str, Any]:
    """Register the twice-daily update and the catch-up run for the saved folders."""
    if not supported(platform):
        raise RuntimeError("Background updates can't be turned on from the app on this system yet.")
    rule_args = ["--config", str(config_path)]
    if platform == "win32":
        from .windows_platform import build_setup_plan, write_task_xml

        plan = build_setup_plan(watch_paths=[], db_path=db_path, rule_args=rule_args)
        write_task_xml(plan)
        for name, xml in ((plan["task_name"], plan["task_xml_path"]),
                          (plan["catch_up_task_name"], plan["catch_up_task_xml_path"])):
            _check(_run(["schtasks", "/Create", "/TN", name, "/XML", xml, "/F"], runner),
                   "add the background task")
    else:
        from .linux_platform import build_setup_plan, write_units

        plan = build_setup_plan(watch_paths=[], db_path=db_path, rule_args=rule_args)
        write_units(plan)
        _check(_run(["systemctl", "--user", "daemon-reload"], runner), "reload systemd")
        _check(_run(["systemctl", "--user", "enable", "--now", *_linux_names()], runner),
               "turn on the background timer")
    return status(platform=platform, runner=runner)


def disable(*, platform: str = sys.platform, runner: Optional[Runner] = None) -> dict[str, Any]:
    """Remove the scheduled updates. Leaves the index and saved folders alone."""
    if not supported(platform):
        return status(platform=platform, runner=runner)
    if platform == "win32":
        for name in _windows_names():
            # A missing task is fine: it's already off.
            _run(["schtasks", "/Delete", "/TN", name, "/F"], runner)
    else:
        _run(["systemctl", "--user", "disable", "--now", *_linux_names()], runner)
    return status(platform=platform, runner=runner)
