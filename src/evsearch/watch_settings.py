"""Saved Watch settings and the last-run report, shared by the CLI and the HTTP server.

The settings file holds what a person chooses for Watch (folders, folder rules,
scope, time cap, battery). ``evsearch watch --config`` reads it, and the server's
``/v1/watch/config`` endpoints read and write it. Index identity (model, dim and
database path) stays on the command line, because changing it needs a new index.

The run report sits next to the index as ``<db>.watch-report.json``, beside the
existing ``<db>.watch.lock``. Every real Watch slice started from the CLI (by
hand, by the scheduler or by the server) writes it, so status reads are cheap
and never touch the Watch lock.
"""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

CONFIG_VERSION = 1
REPORT_VERSION = 1
DEFAULT_WATCH_CONFIG_PATH = Path.home() / ".local" / "share" / "evsearch" / "watch_config.json"
VALID_SCOPES = ("personal", "code")
# A "running" report older than its time cap plus this grace is treated as interrupted.
RUNNING_GRACE_SECONDS = 120.0
UNCAPPED_RUNNING_LIMIT_SECONDS = 24 * 3600.0


def default_watch_config_path() -> Path:
    override = os.environ.get("EVSEARCH_WATCH_CONFIG")
    return Path(override).expanduser() if override else DEFAULT_WATCH_CONFIG_PATH


def default_watch_root() -> Path:
    """~/Documents, the redirected Documents known folder on Windows, or XDG Documents on Linux."""
    if sys.platform.startswith("linux"):
        from .linux_platform import documents_dir as linux_documents_dir

        return linux_documents_dir()
    from .windows_platform import documents_dir

    return documents_dir()


def _now_iso(ts: Optional[float] = None) -> str:
    return datetime.fromtimestamp(time.time() if ts is None else ts, tz=timezone.utc).isoformat(timespec="seconds")


def _iso_in(seconds: float) -> str:
    return _now_iso(time.time() + seconds)


def _parse_iso(value: Any) -> Optional[float]:
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value).timestamp()
    except ValueError:
        return None


def _abs(path: str | Path) -> Path:
    text = str(path).strip()
    if not text:
        raise ValueError("Folder paths cannot be blank.")
    expanded = Path(text).expanduser()
    if not expanded.is_absolute():
        raise ValueError(f"Use a full path, not a relative one: {text}")
    return expanded.absolute()


def _unique_paths(values: Iterable[str | Path], what: str) -> tuple[Path, ...]:
    if isinstance(values, (str, bytes)):
        raise ValueError(f"`{what}` must be a list of paths.")
    seen: dict[str, Path] = {}
    for value in values:
        if not isinstance(value, (str, Path)):
            raise ValueError(f"`{what}` must be a list of paths.")
        path = _abs(value)
        seen.setdefault(str(path), path)
    return tuple(seen.values())


@dataclass(frozen=True)
class SavedWatchConfig:
    """What a person chooses for Watch; validated on construction via `from_dict`."""

    folders: tuple[Path, ...]
    allow: tuple[Path, ...] = ()
    deny: tuple[Path, ...] = ()
    include: tuple[str, ...] = ()
    scope: str = "personal"
    max_minutes: float = 10.0
    on_battery: bool = False
    # "low": Watch runs at low process priority and keeps going while other apps are busy (they come
    # first). "normal": normal priority, pausing while other programs keep the CPU nearly full.
    priority: str = "low"
    # Extra runs while a first index has a backlog: "overnight" (default), "idle" or "off".
    catch_up: str = "overnight"
    overnight_hours: tuple[int, int] = (1, 7)  # Local hours [start, end), may wrap past midnight.

    @classmethod
    def default(cls) -> "SavedWatchConfig":
        return cls(folders=(default_watch_root().absolute(),))

    @classmethod
    def from_dict(cls, data: Any) -> "SavedWatchConfig":
        if not isinstance(data, dict):
            raise ValueError("Watch settings must be a JSON object.")
        known = {"version", "folders", "allow", "deny", "include", "scope", "max_minutes", "on_battery",
                 "priority", "catch_up", "overnight_hours"}
        if unknown := sorted(set(data) - known):
            raise ValueError(f"Unknown Watch setting(s): {', '.join(unknown)}.")
        version = data.get("version", CONFIG_VERSION)
        if version != CONFIG_VERSION:
            raise ValueError(f"Unsupported Watch settings version {version!r} (expected {CONFIG_VERSION}).")
        folders = _unique_paths(data.get("folders") or (), "folders")
        if not folders:
            raise ValueError("Choose at least one folder to watch.")
        include = data.get("include") or []
        if not isinstance(include, list) or not all(isinstance(x, str) for x in include):
            raise ValueError("`include` must be a list of category names.")
        from .fs_guards import INCLUDE_CATEGORIES, normalize_include

        chosen = normalize_include(include)
        scope = data.get("scope", "personal")
        if scope not in VALID_SCOPES:
            raise ValueError(f"`scope` must be one of: {', '.join(VALID_SCOPES)}.")
        max_minutes = data.get("max_minutes", 10.0)
        if isinstance(max_minutes, bool) or not isinstance(max_minutes, (int, float)):
            raise ValueError("`max_minutes` must be a number.")
        if not math.isfinite(float(max_minutes)) or float(max_minutes) < 0:
            # Zero means no time cap: the run goes until done and waits out busy-CPU pauses.
            raise ValueError("`max_minutes` must be zero (no cap) or a positive number.")
        on_battery = data.get("on_battery", False)
        if not isinstance(on_battery, bool):
            raise ValueError("`on_battery` must be true or false.")
        from .catch_up import CATCH_UP_MODES
        from .priority import PRIORITIES

        priority = data.get("priority", "low")
        if priority not in PRIORITIES:
            raise ValueError(f"`priority` must be one of: {', '.join(PRIORITIES)}.")
        catch_up = data.get("catch_up", "overnight")
        if catch_up not in CATCH_UP_MODES:
            raise ValueError(f"`catch_up` must be one of: {', '.join(CATCH_UP_MODES)}.")
        hours = data.get("overnight_hours", [1, 7])
        if (not isinstance(hours, (list, tuple)) or len(hours) != 2
                or not all(isinstance(h, int) and not isinstance(h, bool) and 0 <= h <= 23 for h in hours)
                or hours[0] == hours[1]):
            raise ValueError("`overnight_hours` must be two different whole hours from 0 to 23, "
                             "like [1, 7] for 01:00 to 07:00.")
        allow = _unique_paths(data.get("allow") or (), "allow")
        deny = _unique_paths(data.get("deny") or (), "deny")
        if clash := sorted({str(p) for p in allow} & {str(p) for p in deny}):
            raise ValueError(f"A path can't be both allowed and denied: {', '.join(clash)}.")
        return cls(
            folders=folders,
            allow=allow,
            deny=deny,
            include=tuple(c for c in INCLUDE_CATEGORIES if c in chosen),
            scope=scope,
            max_minutes=float(max_minutes),
            on_battery=on_battery,
            priority=priority,
            catch_up=catch_up,
            overnight_hours=(int(hours[0]), int(hours[1])),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": CONFIG_VERSION,
            "folders": [str(p) for p in self.folders],
            "allow": [str(p) for p in self.allow],
            "deny": [str(p) for p in self.deny],
            "include": list(self.include),
            "scope": self.scope,
            "max_minutes": self.max_minutes,
            "on_battery": self.on_battery,
            "priority": self.priority,
            "catch_up": self.catch_up,
            "overnight_hours": list(self.overnight_hours),
        }


def atomic_write_json(path: Path, payload: Any) -> None:
    """Write JSON next to `path` and swap it in, so a reader never sees half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
            fh.write("\n")
        for attempt in range(20):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:
                # Windows refuses the swap while a reader has the target open; readers are brief.
                if attempt == 19:
                    raise
                time.sleep(0.05)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _read_json(path: Path) -> Any:
    for attempt in range(20):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.05)
    return None


def load_watch_config(path: Optional[Path] = None) -> tuple[SavedWatchConfig, bool]:
    """Return the saved settings and whether the file exists (defaults when it doesn't)."""
    path = path or default_watch_config_path()
    if not path.is_file():
        return SavedWatchConfig.default(), False
    try:
        data = _read_json(path)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Watch settings at {path} aren't valid JSON: {exc}") from exc
    return SavedWatchConfig.from_dict(data), True


def save_watch_config(config: SavedWatchConfig, path: Optional[Path] = None) -> Path:
    path = path or default_watch_config_path()
    atomic_write_json(path, config.to_dict())
    return path


def rule_entries(roots: Sequence[Path], allow: Sequence[Path], deny: Sequence[Path]) -> list[dict[str, str]]:
    """Each allow/deny entry and whether it can match anything under the watched roots."""
    from . import fs_guards

    tables = fs_guards.platform_tables()
    folded_roots = [tables.fold(fs_guards._watch_path(root)) for root in roots]
    entries = []
    for flag, paths in (("allow", allow), ("deny", deny)):
        for path in paths:
            folded = tables.fold(fs_guards._watch_path(path))
            if not any(folded.is_relative_to(root) or root.is_relative_to(folded) for root in folded_roots):
                status = "outside_roots"
            elif not os.path.lexists(path):
                status = "missing"
            else:
                status = "applies"
            entries.append({"flag": flag, "path": str(path), "status": status})
    return entries


# --- Run report ------------------------------------------------------------------


def report_path(db_path: Path) -> Path:
    db_path = Path(db_path).expanduser()
    return db_path.with_name(db_path.name + ".watch-report.json")


@dataclass
class RunReport:
    """One Watch slice, written when it starts and again when it ends."""

    state: str  # "running", "finished", "failed"; "cancelled" when the server stopped it
    started_at: str
    trigger: str = "cli"
    pid: int = field(default_factory=os.getpid)
    finished_at: Optional[str] = None
    duration_seconds: Optional[float] = None
    roots: list[str] = field(default_factory=list)
    scope: str = "personal"
    db_path: str = ""
    config_path: Optional[str] = None
    max_minutes: float = 10.0
    stats: Optional[dict[str, Any]] = None
    error: Optional[str] = None
    files_indexed: Optional[int] = None
    files_indexed_at_start: Optional[int] = None
    # Indexing speed in this run, for the catch-up estimate. Only for runs that added enough files.
    files_per_minute: Optional[float] = None
    catch_up: Optional[str] = None  # Why a catch-up run ran ("catching up overnight"), else None.
    priority: Optional[str] = None
    version: int = REPORT_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def start_report(
    db_path: Path, *, roots: Sequence[Path], scope: str, max_minutes: float,
    config_path: Optional[Path] = None, trigger: Optional[str] = None, catch_up: Optional[str] = None,
    priority: Optional[str] = None,
) -> RunReport:
    report = RunReport(
        state="running",
        started_at=_now_iso(),
        trigger=trigger or os.environ.get("EVSEARCH_WATCH_TRIGGER") or "cli",
        roots=[str(r) for r in roots],
        scope=scope,
        db_path=str(db_path),
        config_path=str(config_path) if config_path else None,
        max_minutes=float(max_minutes),
        files_indexed_at_start=_files_indexed(db_path),
        catch_up=catch_up,
        priority=priority,
    )
    _write_report(db_path, report)
    return report


# Watch stores a synthetic ".folder_gist" row (kind "folder") for folders of
# pictures. It is searchable but is not a file, so counts shown to people skip it.
REAL_FILES = "kind IS NOT 'folder'"


def _files_indexed(db_path: Path) -> Optional[int]:
    if not Path(db_path).is_file():
        return None
    import sqlite3

    try:
        with sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True, timeout=2.0) as conn:
            return int(conn.execute(f"SELECT COUNT(*) FROM files WHERE {REAL_FILES}").fetchone()[0])
    except sqlite3.Error:
        return None


def finish_report(
    db_path: Path, report: RunReport, *, stats: Optional[dict[str, Any]] = None, error: Optional[str] = None,
) -> RunReport:
    started = _parse_iso(report.started_at) or time.time()
    now = time.time()
    report.state = "failed" if error else "finished"
    report.finished_at = _now_iso(now)
    report.duration_seconds = round(max(0.0, now - started), 2)
    report.stats = stats
    report.error = error
    report.files_indexed = _files_indexed(db_path)
    added = (report.files_indexed or 0) - (report.files_indexed_at_start or 0)
    if not error and added >= 20 and report.duration_seconds >= 60:
        report.files_per_minute = round(added / (report.duration_seconds / 60.0), 1)
    _write_report(db_path, report)
    return report


def close_report(db_path: Path, report: dict[str, Any], *, state: str, error: Optional[str] = None) -> None:
    """Close a "running" report on behalf of a process that ended without writing its own."""
    started = _parse_iso(report.get("started_at")) or time.time()
    now = time.time()
    closed = {**report, "state": state, "finished_at": _now_iso(now),
              "duration_seconds": round(max(0.0, now - started), 2), "error": error}
    try:
        atomic_write_json(report_path(db_path), closed)
    except OSError as exc:
        print(f"Couldn't save the Watch run report: {exc}", file=sys.stderr)


def _write_report(db_path: Path, report: RunReport) -> None:
    try:
        atomic_write_json(report_path(db_path), report.to_dict())
    except OSError as exc:
        # The report is a convenience for status readers; never fail the slice over it.
        print(f"Couldn't save the Watch run report: {exc}", file=sys.stderr)


def stop_path(db_path: Path) -> Path:
    db_path = Path(db_path).expanduser()
    return db_path.with_name(db_path.name + ".watch-stop")


def request_stop(db_path: Path) -> None:
    """Ask the update that is running, whoever started it, to save its place and end."""
    stop_path(db_path).write_text("", encoding="utf-8")


def read_report(db_path: Path, *, now: Optional[float] = None) -> Optional[dict[str, Any]]:
    """The last report, with a "running" one that outlived its time cap marked "interrupted"."""
    path = report_path(db_path)
    if not path.is_file():
        return None
    try:
        data = _read_json(path)
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    if data.get("state") == "running":
        started = _parse_iso(data.get("started_at"))
        cap = float(data.get("max_minutes") or 0) * 60.0
        limit = (cap + RUNNING_GRACE_SECONDS) if cap > 0 else UNCAPPED_RUNNING_LIMIT_SECONDS
        if started is None or (now if now is not None else time.time()) - started > limit:
            data["state"] = "interrupted"
    return data


def plain_hold_reason(reason: Any) -> str:
    """Turn a Watch hold reason (`thermal=...,low_power=...`) into words for a person."""
    text = str(reason or "")
    if "another Watch" in text:
        return "another Watch run is using the index"
    fields = dict(part.split("=", 1) for part in text.split(",") if "=" in part)
    if fields.get("low_power") == "True":
        return "Low Power Mode is on"
    if fields.get("on_battery") == "True":
        return "the computer is on battery"
    if fields.get("thermal_state") in {"serious", "critical"} or fields.get("thermal") in {"serious", "critical"}:
        return "the computer is too hot"
    return text or "the computer was busy"


def report_problems(report: Optional[dict[str, Any]]) -> list[str]:
    """Plain-language problems in a report, for a status line or widget."""
    if not report:
        return []
    problems: list[str] = []
    state = report.get("state")
    if state == "failed":
        problems.append(f"The last run failed: {report.get('error') or 'unknown error'}")
    elif state == "interrupted":
        problems.append("The last run stopped before it could finish (the process ended early).")
    stats = report.get("stats") or {}
    if stats.get("held") and stats.get("hold_reason"):
        problems.append(f"The last run paused because {plain_hold_reason(stats['hold_reason'])}.")
    quarantined = int(stats.get("files_quarantined") or 0)
    if quarantined:
        names = [Path(path).name for path in (stats.get("quarantined_files") or [])[:3]]
        listed = f": {', '.join(names)}" + (", …" if quarantined > len(names) else "") if names else ""
        problems.append(
            f"{quarantined} file{'s' if quarantined != 1 else ''} couldn't be read and "
            f"{'were' if quarantined != 1 else 'was'} set aside{listed}. They're tried again once they change."
        )
    waiting = int(stats.get("audio_waiting_files") or 0)
    if waiting:
        hint = stats.get("ffmpeg_install_hint")
        how = "" if not hint else f" (install it with {hint})" if hint.startswith("your ") else f" (install it with `{hint}`)"
        many = waiting != 1
        problems.append(
            f"The sound in {waiting} audio or video file{'s' if many else ''} is waiting for ffmpeg{how}. "
            f"{'They are' if many else 'It is'} indexed on the next run after ffmpeg is installed."
        )
    return problems
