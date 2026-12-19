"""Conservative, bounded Watch reconciliation. Not-seen is not deletion evidence.

A file is removed when it is confirmed missing, or when a rule now excludes it and
discovery covered the folders above it. Shared vectors stay while anything uses them.
"""

from __future__ import annotations

import os
import stat
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from . import _fsio, _iwork, fs_guards
from .fs_guards import _stat_is_dataless
from .store_v2 import StoreV2, sqlite_int


def directory_stamp(st: os.stat_result) -> list[int]:
    """Bind a directory checkpoint to the volume, inode and entry-list version."""
    return [st.st_dev, st.st_ino, st.st_mtime_ns, st.st_ctime_ns]


def move_file(
    store: StoreV2, path: Path, st: os.stat_result, dir_id: int, scope: str, rel_path: str,
) -> int | None:
    """Move a same-scope occurrence without re-embedding or breaking its chunk IDs."""
    if st.st_ino <= 0 or store.get_file(path) is not None:
        return None
    rows = store._conn.execute(
        "SELECT id, path FROM files WHERE dev=? AND ino=? AND scope=? AND kind!='folder' LIMIT 2",
        (sqlite_int(st.st_dev), sqlite_int(st.st_ino), scope),
    ).fetchall()
    if len(rows) != 1:
        return None  # Ambiguous hard-link history (or a file not previously indexed).
    file_id, previous = rows[0]
    try:
        os.lstat(previous)
    except FileNotFoundError:
        pass
    except OSError:
        return None
    else:
        return None  # The original is still present; the discovery may be a hard link.
    with store._conn:
        store._conn.execute(
            "UPDATE files SET path=?, dir_id=? WHERE id=? AND path=?",
            (str(path), dir_id, file_id, previous),
        )
        store._conn.execute(
            "UPDATE fts SET rel_path=? WHERE rowid IN (SELECT id FROM chunks WHERE file_id=?)",
            (rel_path, file_id),
        )
    return int(file_id)


_Coverage = Callable[[Path], tuple[str, dict[str, Any]] | None]


def _excluded(
    policy: fs_guards.WatchEligibility | None, path: Path, st: os.stat_result,
    parent: os.stat_result | None, *, markers: bool,
) -> bool | None:
    """True if a rule refuses ``path`` now, False if it is eligible, None if that can't be told."""
    if policy is None:
        return False
    iwork = parent is not None and path.suffix.lower() in _iwork.EXTENSIONS
    if parent is None:
        reason, _ = policy.check(path)
    else:
        reason, _ = policy.check(path, stat_result=st, parent_stat=parent, markers=markers, probe_iwork=iwork)
    if reason is None:
        return False
    if iwork and reason in {"path_rule", "unverified_iwork"}:
        return None  # The format check, not a location rule: a document can fail it for many reasons.
    return True if reason in fs_guards.EXCLUSION_REASONS else None


def _confirmed_gone(
    path: Path, root: Path, coverage: _Coverage, indexed_device: int,
    policy: fs_guards.WatchEligibility | None = None, memo: dict[Path, bool | None] | None = None,
) -> bool:
    """Walk toward an indexed path: true if it is missing or excluded, with authoritative evidence.

    Missing: ENOENT under a parent whose complete coverage still matches it. Excluded: a rule
    refuses the path, or a folder above it, now, and every folder above that one is covered.
    An interrupted walk, an error, another volume or a cloud placeholder is never evidence.
    """
    current = root
    try:
        st = current.lstat()
    except OSError:
        return False  # Missing roots and inaccessible volumes are never authoritative.
    device = st.st_dev
    if sqlite_int(device) != indexed_device:
        return False  # An unmounted volume may expose an ordinary directory at the mount point.
    covered = coverage(current)
    if covered is not None and covered[0] == "excluded":
        return bool(_excluded(policy, current, st, None, markers=True))
    if covered is None or covered[0] != "complete" or covered[1].get("stamp", [])[:2] != directory_stamp(st)[:2]:
        return False
    parts = path.relative_to(root).parts
    for depth, name in enumerate(parts, 1):
        if (not stat.S_ISDIR(st.st_mode) or st.st_dev != device
                or _stat_is_dataless(st)):
            return False
        child = current / name
        try:
            child_st = _fsio.lstat(child)  # Live folder times on Windows, as discovery stamps them.
        except FileNotFoundError:
            try:
                return covered[1].get("stamp") == directory_stamp(_fsio.lstat(current))
            except OSError:
                return False
        except OSError:
            return False
        child_covered = coverage(child) if stat.S_ISDIR(child_st.st_mode) else None
        complete = child_covered is not None and child_covered[0] == "complete"
        # Markers only for a folder discovery didn't finish: a complete one had none then,
        # and a marker added since changes the folder, so the next pass catches it.
        if complete and depth < len(parts) and memo is not None and child in memo:
            verdict = memo[child]  # Folders shared by the files of one review page.
        else:
            verdict = _excluded(policy, child, child_st, st, markers=stat.S_ISDIR(child_st.st_mode) and not complete)
            if complete and memo is not None:
                memo[child] = verdict
        if verdict is not False:
            return bool(verdict)
        if depth == len(parts):
            return False  # Still there and still eligible (or an unsupported kind).
        if not complete:
            # A folder that the media dataset check excluded, unchanged since then.
            return (policy is not None and child_covered is not None and child_covered[0] == "excluded"
                    and child_covered[1].get("stamp") == directory_stamp(child_st))
        current, st, covered = child, child_st, child_covered
    return False


def remember_file_vectors(store: StoreV2, file_id: int) -> None:
    """Remember only potentially orphaned keys, in SQLite rather than in RAM."""
    store._conn.execute(
        "INSERT OR IGNORE INTO watch_orphans SELECT chunk_key FROM chunks WHERE file_id=? AND chunk_key IS NOT NULL",
        (file_id,),
    )


def collect_vectors(store: StoreV2, *, limit: int = 128) -> tuple[int, bool]:
    keys = store._conn.execute("SELECT key FROM watch_orphans ORDER BY key LIMIT ?", (limit,)).fetchall()
    if not keys:
        return 0, True
    cur = store._conn.executemany(
        "DELETE FROM vectors WHERE chunk_key=? "
        "AND NOT EXISTS (SELECT 1 FROM chunks WHERE chunks.chunk_key=vectors.chunk_key) "
        "AND NOT EXISTS (SELECT 1 FROM directories WHERE directories.chunk_key=vectors.chunk_key)", keys,
    )
    store._conn.executemany("DELETE FROM watch_orphans WHERE key=?", keys)
    return int(cur.rowcount), len(keys) < limit


def review_files(
    store: StoreV2, root: Path, scope: str, after: str, coverage: _Coverage, *, limit: int = 64,
    stale_gist: Callable[[int, Path, int], bool] | None = None,
    policy: fs_guards.WatchEligibility | None = None, nested: Sequence[Path | str] = (),
) -> tuple[str, int, int, bool]:
    """Review a keyset page after moves; return cursor, deletions, GC count, and EOF.

    With ``policy``, files that its rules now exclude are removed too. Files under a
    ``nested`` root (another configured root inside this one) are only removed here
    when missing: that root's own rules decide whether they are excluded.
    """
    # Stored paths join with the native separator; the range is every path under it.
    prefix = str(root).rstrip(os.sep) + os.sep
    inner = tuple(os.path.normcase(str(p).rstrip(os.sep) + os.sep) for p in nested)
    rows = store._conn.execute(
        "SELECT id, path, kind, dev, CASE WHEN kind='folder' THEN json_extract(info_json, '$.watch_dev') END "
        "FROM files WHERE path>=? AND path<? AND path>? AND scope=? "
        "ORDER BY path LIMIT ?",
        (prefix, prefix[:-1] + chr(ord(os.sep) + 1), after, scope, limit),
    ).fetchall()
    deleted = pruned = 0
    memo: dict[Path, bool | None] = {}
    for fid, name, kind, dev, gist_device in rows:
        after = name
        actual = Path(name)
        if kind == "folder":  # Virtual .folder_gist has no corresponding directory entry.
            actual, dev = actual.parent, gist_device
        rules = None if os.path.normcase(name).startswith(inner) else policy
        if not _confirmed_gone(actual, root, coverage, dev, rules, memo if rules is policy else None) and not (
            kind == "folder" and dev is not None and stale_gist and stale_gist(fid, actual, dev)
        ):
            continue
        with (nullcontext() if store._conn.in_transaction else store._conn):
            remember_file_vectors(store, fid)
            store._conn.execute("DELETE FROM fts WHERE rowid IN (SELECT id FROM chunks WHERE file_id=?)", (fid,))
            store._conn.execute("DELETE FROM files WHERE id=?", (fid,))
            pruned += collect_vectors(store)[0]
        deleted += 1
    return after, deleted, pruned, len(rows) < limit
