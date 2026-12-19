"""Weight-free, bounded producer for Watch and its discovery preview."""

from __future__ import annotations

import errno
import stat
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

from . import _fsio, _iwork, fs_guards
from ._watch_dir import ChangedDirectory, read_page, read_uncapped_page
from ._watch_reconcile import directory_stamp
from ._watch_state import RootScan, WatchState

_ENTRIES_PER_STEP = 32
_CURSOR_VERSION = 1
_UNAVAILABLE = {"unreadable", "missing", "mount", "dataless"}


def configured_policies(
    roots: Iterable[Path | str], scope: str, db: Path, state: Path, *, include_system: bool = False,
    include: Iterable[str] = (), allow: Iterable[Path | str] = (), deny: Iterable[Path | str] = (),
) -> dict[str, fs_guards.WatchEligibility]:
    associated = (db, *(db.with_name(db.name + suffix) for suffix in ("-wal", "-shm", "-journal", ".watch.lock")))
    policies = {}
    for root in roots:
        policy = fs_guards.WatchEligibility(
            root, scope, associated, (state,), include_system=include_system,
            include=tuple(include), allow=tuple(allow), deny=tuple(deny),
        )
        policies[str(policy.root)] = policy
    return policies


@dataclass
class DiscoveryBatch:
    files: int = 0
    skips: Counter[str] = field(default_factory=Counter)


def advance(
    state: WatchState,
    scan: RootScan,
    policy: fs_guards.WatchEligibility,
    classify: Callable[[Path], str | None],
    *,
    expired: Callable[[], bool],
    quarantined: Callable[[Path], bool],
    uncapped: bool = False,
) -> DiscoveryBatch:
    """Checkpoint one small directory step, including during a dataset prepass."""
    stats = DiscoveryBatch()
    task = state.next_directory(scan)
    if task is None:
        return stats
    directory = Path(task.path)
    why, st = policy.check(directory)
    if why is not None or st is None or not stat.S_ISDIR(st.st_mode):
        reason = why or "not_directory"
        stats.skips[reason] += 1
        state.commit_directory(scan, task, checkpoint={}, status="unavailable" if reason in _UNAVAILABLE else "excluded")
        return stats

    stamp = directory_stamp(st)
    at_root = directory == policy.root
    previous = task.checkpoint
    fresh = {
        "version": _CURSOR_VERSION, "stamp": stamp, "at": 0, "used": 0, "proof": None,
        "stage": "entries" if at_root else "dataset", "totals": {},
    }
    if previous and (previous.get("stamp") != stamp or previous.get("version") != _CURSOR_VERSION):
        state.reset_directory(scan, task)
        stats.skips["changed_directory"] += 1
        return stats
    plan = dict(previous or fresh)
    try:
        if plan.get("portable") and uncapped:
            page = read_uncapped_page(directory, stamp, plan["at"])
        elif plan.get("portable"):
            raise OSError(errno.ENOTSUP, "Portable pagination is only for uncapped scans")
        else:
            try:
                page = read_page(directory, stamp, plan["at"], plan["proof"])
            except OSError as exc:
                if not uncapped or exc.errno != errno.ENOTSUP:
                    raise
                if previous:
                    raise ChangedDirectory from exc
                plan["portable"] = True
                page = read_uncapped_page(directory, stamp, 0)
        if plan["used"] > len(page.names):
            raise ChangedDirectory
        children = []
        files = []
        tallying = plan["stage"] == "dataset"
        totals = plan["totals"]
        pos = plan["used"]
        while pos < len(page.names) and pos - plan["used"] < _ENTRIES_PER_STEP and not expired():
            name = page.names[pos]
            pos += 1
            if any(0xD800 <= ord(ch) <= 0xDFFF for ch in name):
                stats.skips["invalid_path"] += 1  # SQLite paths must be representable as UTF-8.
                continue
            path = directory / name
            probe_iwork = not tallying and path.suffix.lower() in _iwork.EXTENSIONS
            if probe_iwork and quarantined(path):
                stats.skips["quarantine"] += 1
                continue
            reason, info = policy.check(path, parent_stat=st, markers=False, probe_iwork=probe_iwork)
            if reason is not None or info is None:
                if not tallying:
                    stats.skips[reason or "unreadable"] += 1
                    if reason in {"unreadable", "missing"} and info is None:
                        plan["partial"] = True
                    elif reason in _UNAVAILABLE and info is not None and stat.S_ISDIR(info.st_mode):
                        children.append(str(path))  # Persist the child's unavailable coverage.
                continue
            if stat.S_ISDIR(info.st_mode):
                if not tallying:
                    children.append(str(path))
                continue
            if tallying:
                # No content reads on the prepass, including ambiguous .ts files.
                if signal := fs_guards.media_dataset_signal(name):
                    modality, machine = signal
                    total, generated = totals.get(modality, [0, 0])
                    totals[modality] = [total + 1, generated + int(machine)]
                continue
            if path.suffix.lower() in {".srt", ".vtt"}:
                continue  # Embedded only as an approved dependency of a same-stem video.
            if not probe_iwork and quarantined(path):
                stats.skips["quarantine"] += 1
                continue
            if kind := classify(path):
                files.append((str(path), {"dir_stamp": stamp, "kind": kind}))
        if directory_stamp(_fsio.lstat(directory)) != stamp:
            raise ChangedDirectory
    except ChangedDirectory:
        state.reset_directory(scan, task)
        stats.skips["changed_directory"] += 1
        return stats
    except OSError as exc:
        stats.skips["unsupported_filesystem" if exc.errno == errno.ENOTSUP else "unreadable"] += 1
        state.commit_directory(scan, task, checkpoint={}, status="unavailable")
        return stats

    status = "pending"
    if pos == len(page.names) and page.eof:
        if tallying:
            if any(total >= 300 and generated * 10 >= total * 7 for total, generated in totals.values()):
                stats.skips["dataset"] += 1
                status = "excluded"
            else:
                plan = {**fresh, "stage": "entries", "portable": plan.get("portable", False)}
        else:
            status = "unavailable" if plan.get("partial") else "complete"
    elif pos == len(page.names):
        plan.update(at=page.next, used=0, proof=page.proof)
    else:
        plan.update(at=page.start, used=pos, proof=page.proof)
    if status != "pending":
        plan = {"stamp": stamp}
    state.commit_directory(scan, task, checkpoint=plan, status=status, children=children, files=files)
    stats.files = len(files)
    return stats
