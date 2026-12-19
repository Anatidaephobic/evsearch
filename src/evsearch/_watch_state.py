"""SQLite frontier, coverage and work queues for the bounded Watch crawler.

This module doesn't inspect the filesystem or modify the search index. A scan
handle identifies the current generation, not a snapshot of its mutable state.
The caller serializes slices and decides when coverage is safe to act on.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from .store_v2 import StoreV2

Payload = dict[str, Any]  # Opaque JSON object; the producer owns its format.
DirectoryStatus = Literal["pending", "complete", "excluded", "unavailable"]
ScanStatus = Literal["pending", "complete"]
FileStage = Literal["opening", "tail"]


@dataclass(frozen=True)
class RootScan:
    root: str
    scope: str
    generation: int
    state: ScanStatus  # `complete` means frontier exhausted, not authoritative or reviewed.


@dataclass(frozen=True)
class DirectoryTask:
    path: str
    checkpoint: Payload
    _token: tuple[int, int] = field(repr=False)  # Root ID and FIFO sequence.


@dataclass(frozen=True)
class QueuedFile:
    sequence: int
    path: str
    payload: Payload
    stage: FileStage


@dataclass(frozen=True)
class _Root:
    id: int
    generation: int
    state: ScanStatus
    sequence: int
    review_after: str | None
    reviewed: bool


class StaleWatchStateError(RuntimeError):
    """A generation or directory task has been superseded."""


def init_watch_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS watch_roots (
            id INTEGER PRIMARY KEY,
            scope TEXT NOT NULL,
            root TEXT NOT NULL,
            generation INTEGER NOT NULL DEFAULT 1,
            state TEXT NOT NULL DEFAULT 'pending' CHECK (state IN ('pending', 'complete')),
            sequence INTEGER NOT NULL DEFAULT 0,
            review_after TEXT,
            reviewed INTEGER NOT NULL DEFAULT 0,
            UNIQUE (scope, root)
        );

        CREATE TABLE IF NOT EXISTS watch_directories (
            root_id INTEGER NOT NULL REFERENCES watch_roots(id) ON DELETE CASCADE,
            path TEXT NOT NULL,
            parent TEXT,
            sequence INTEGER NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending'
                CHECK (status IN ('pending', 'complete', 'excluded', 'unavailable')),
            checkpoint TEXT NOT NULL DEFAULT '{}',
            was_reset INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (root_id, path)
        ) WITHOUT ROWID;

        CREATE INDEX IF NOT EXISTS watch_directory_fifo ON watch_directories(root_id, sequence)
            WHERE status = 'pending';
        CREATE INDEX IF NOT EXISTS watch_directory_unavailable ON watch_directories(root_id)
            WHERE status = 'unavailable';

        CREATE TABLE IF NOT EXISTS watch_files (
            root_id INTEGER NOT NULL REFERENCES watch_roots(id) ON DELETE CASCADE,
            sequence INTEGER NOT NULL,
            path TEXT NOT NULL,
            payload TEXT NOT NULL,
            stage TEXT NOT NULL DEFAULT 'opening' CHECK (stage IN ('opening', 'tail')),
            PRIMARY KEY (root_id, sequence),
            UNIQUE (root_id, path)
        ) WITHOUT ROWID;

        CREATE INDEX IF NOT EXISTS watch_file_stage_fifo ON watch_files(root_id, stage, sequence);

        CREATE TABLE IF NOT EXISTS watch_orphans (key TEXT PRIMARY KEY) WITHOUT ROWID;

        CREATE TABLE IF NOT EXISTS watch_replaced_probes (
            file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
            chunk_key TEXT NOT NULL REFERENCES vectors(chunk_key) ON DELETE CASCADE,
            metadata_json TEXT NOT NULL,
            PRIMARY KEY (file_id, chunk_key)
        ) WITHOUT ROWID;
        CREATE INDEX IF NOT EXISTS watch_replaced_probes_key ON watch_replaced_probes(chunk_key);
        """
    )


def _dump(payload: Payload) -> str:
    if not isinstance(payload, dict):
        raise TypeError("Watch payloads must be JSON objects")
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _stage_filter(stage: FileStage | None) -> tuple[str, tuple[str, ...]]:
    if stage is None:
        return "", ()
    if stage not in ("opening", "tail"):
        raise ValueError(f"Unknown file stage: {stage!r}")
    return " AND stage = ?", (stage,)


class WatchState:
    """Current-generation discovery state for each distinct (scope, root)."""

    def __init__(self, store: StoreV2) -> None:
        self._conn = store._conn

    @contextmanager
    def _write(self) -> Iterator[None]:
        if not self._conn.in_transaction:
            with self._conn:
                self._conn.execute("BEGIN IMMEDIATE")
                yield
            return
        # Compose with a review transaction or a caller-owned transaction without committing it.
        self._conn.execute("SAVEPOINT watch_state")
        try:
            yield
        except BaseException:
            self._conn.execute("ROLLBACK TO watch_state")
            raise
        finally:
            self._conn.execute("RELEASE watch_state")

    def _lookup(self, root: str, scope: str) -> _Root | None:
        row = self._conn.execute(
            "SELECT id, generation, state, sequence, review_after, reviewed FROM watch_roots"
            " WHERE scope = ? AND root = ?",
            (scope, root),
        ).fetchone()
        return _Root(*row) if row is not None else None

    def _root(self, scan: RootScan) -> _Root:
        root = self._lookup(scan.root, scan.scope)
        if root is None or root.generation != scan.generation:
            raise StaleWatchStateError(f"Stale scan generation for {scan.scope}:{scan.root}")
        return root

    def _seed(self, root_id: int, path: str, sequence: int) -> None:
        self._conn.execute(
            "INSERT INTO watch_directories(root_id, path, sequence) VALUES (?, ?, ?)",
            (root_id, path, sequence),
        )

    def begin(self, root: str, scope: str) -> RootScan:
        """Resume the existing generation, or create its initial directory task if absent."""
        record = self._lookup(root, scope)
        if record is not None:
            return RootScan(root, scope, record.generation, record.state)
        with self._write():
            record = self._lookup(root, scope)
            if record is not None:
                return RootScan(root, scope, record.generation, record.state)
            inserted = self._conn.execute("INSERT INTO watch_roots(scope, root) VALUES (?, ?)", (scope, root))
            assert inserted.lastrowid is not None
            self._seed(inserted.lastrowid, root, 0)
            return RootScan(root, scope, 1, "pending")

    def restart(self, scan: RootScan) -> RootScan:
        """Recycle a drained and reviewed generation; call only in a later slice."""
        with self._write():
            root = self._root(scan)
            if root.state != "complete" or not root.reviewed or self._conn.execute(
                "SELECT 1 FROM watch_files WHERE root_id = ? LIMIT 1", (root.id,),
            ).fetchone():
                raise ValueError("Cannot restart until the frontier, review and file queue are finished")
            self._conn.execute("DELETE FROM watch_directories WHERE root_id = ?", (root.id,))
            self._conn.execute(
                "UPDATE watch_roots SET generation = generation + 1, state = 'pending',"
                " sequence = sequence + 1, review_after = NULL, reviewed = 0 WHERE id = ?",
                (root.id,),
            )
            self._seed(root.id, scan.root, root.sequence + 1)
            return RootScan(scan.root, scan.scope, root.generation + 1, "pending")

    def next_directory(self, scan: RootScan) -> DirectoryTask | None:
        """Return the frontier head; `None` means the frontier is exhausted."""
        root = self._root(scan)
        row = self._conn.execute(
            "SELECT path, checkpoint, sequence FROM watch_directories"
            " WHERE root_id = ? AND status = 'pending' ORDER BY sequence LIMIT 1",
            (root.id,),
        ).fetchone()
        return None if row is None else DirectoryTask(row[0], json.loads(row[1]), (root.id, row[2]))

    def is_exhausted(self, scan: RootScan) -> bool:
        return self._root(scan).state == "complete"

    def commit_directory(
        self,
        scan: RootScan,
        task: DirectoryTask,
        *,
        checkpoint: Payload,
        status: DirectoryStatus = "pending",
        children: Iterable[str] = (),
        files: Iterable[tuple[str, Payload]] = (),
    ) -> None:
        """Atomically commit one bounded batch, rotating unfinished work behind its children."""
        self._commit_directory(scan, task, checkpoint, status, children, files, reset=False)

    def reset_directory(self, scan: RootScan, task: DirectoryTask) -> None:
        """Clear an obsolete checkpoint without discarding previously queued work.

        Descendant observations can no longer prove coverage in this generation,
        since they might precede the change. The reset directory itself can be
        covered by walking it afresh. The scheduler must revalidate file jobs.
        """
        self._commit_directory(scan, task, {}, "pending", (), (), reset=True)

    def _commit_directory(
        self,
        scan: RootScan,
        task: DirectoryTask,
        checkpoint: Payload,
        status: DirectoryStatus,
        children: Iterable[str],
        files: Iterable[tuple[str, Payload]],
        *,
        reset: bool,
    ) -> None:
        if status not in ("pending", "complete", "excluded", "unavailable"):
            raise ValueError(f"Unknown directory status: {status!r}")
        with self._write():
            root = self._root(scan)
            row = self._conn.execute(
                "SELECT sequence, was_reset FROM watch_directories WHERE root_id = ? AND path = ? AND status = 'pending'",
                (root.id, task.path),
            ).fetchone()
            if row is None or task._token != (root.id, row[0]):
                raise StaleWatchStateError(f"Stale directory task for {task.path}")

            sequence = root.sequence
            for path in children:
                cur = self._conn.execute(
                    "INSERT INTO watch_directories(root_id, path, parent, sequence) VALUES (?, ?, ?, ?)"
                    " ON CONFLICT(root_id, path) DO UPDATE SET sequence=excluded.sequence, checkpoint='{}',"
                    " status='pending', was_reset=1 WHERE ? AND watch_directories.parent=excluded.parent",
                    (root.id, path, task.path, sequence + 1, bool(row[1])),
                )
                sequence += cur.rowcount
            for path, payload in files:
                cur = self._conn.execute(
                    "INSERT INTO watch_files(root_id, sequence, path, payload) VALUES (?, ?, ?, ?)"
                    " ON CONFLICT(root_id, path) DO UPDATE SET sequence = excluded.sequence,"
                    " payload = excluded.payload, stage = 'opening' WHERE watch_files.payload <> excluded.payload",
                    (root.id, sequence + 1, path, _dump(payload)),
                )
                sequence += cur.rowcount

            sequence += 1
            self._conn.execute(
                "UPDATE watch_directories SET status = ?, checkpoint = ?, sequence = ?, was_reset = was_reset OR ?"
                " WHERE root_id = ? AND path = ?",
                (status, _dump(checkpoint), sequence, reset, root.id, task.path),
            )
            self._conn.execute(
                "UPDATE watch_roots SET sequence = ?, state = CASE WHEN EXISTS ("
                " SELECT 1 FROM watch_directories WHERE root_id = ? AND status = 'pending'"
                ") THEN 'pending' ELSE 'complete' END WHERE id = ?",
                (sequence, root.id, root.id),
            )

    def coverage(self, scan: RootScan, path: str) -> tuple[DirectoryStatus, Payload] | None:
        """Return exact directory evidence (not a file-presence proof).

        Withhold `complete` evidence if an ancestor is pending, excluded,
        unavailable or was reset. Review must also check the current filesystem.
        """
        root = self._root(scan)
        row = self._conn.execute(
            """
            WITH RECURSIVE lineage(path, parent, status, checkpoint, was_reset) AS (
                SELECT path, parent, status, checkpoint, was_reset
                FROM watch_directories WHERE root_id = ? AND path = ?
                UNION ALL
                SELECT d.path, d.parent, d.status, d.checkpoint, d.was_reset
                FROM lineage AS l JOIN watch_directories AS d ON d.path = l.parent
                WHERE d.root_id = ?
            )
            SELECT status, checkpoint FROM lineage
            WHERE path = ? AND (status <> 'complete' OR NOT EXISTS (
                SELECT 1 FROM lineage WHERE path <> ? AND (status <> 'complete' OR was_reset)
            ))
            """,
            (root.id, path, root.id, path, path),
        ).fetchone()
        return None if row is None else (row[0], json.loads(row[1]))

    @contextmanager
    def review_transaction(self, scan: RootScan) -> Iterator[sqlite3.Connection]:
        """Revalidate an exhausted generation and make a bounded review step atomic.

        Use the yielded connection for SQL changes; StoreV2 methods that commit
        internally must not be called inside this transaction. The caller can
        check coverage and advance its review cursor in the same transaction.
        """
        with self._write():
            self._review_root(scan)
            yield self._conn

    def _review_root(self, scan: RootScan) -> _Root:
        root = self._root(scan)
        if root.state != "complete":
            raise ValueError("Cannot review a generation with unfinished directories")
        return root

    def review_after(self, scan: RootScan) -> str | None:
        return self._root(scan).review_after

    def set_review_after(self, scan: RootScan, key: str | None) -> None:
        with self._write():
            root = self._review_root(scan)
            if root.reviewed and root.review_after != key:
                raise ValueError("Cannot advance the cursor of a reviewed generation")
            self._conn.execute("UPDATE watch_roots SET review_after = ? WHERE id = ?", (key, root.id))

    def mark_reviewed(self, scan: RootScan) -> None:
        with self._write():
            root = self._review_root(scan)
            self._conn.execute("UPDATE watch_roots SET reviewed = 1 WHERE id = ?", (root.id,))

    def is_reviewed(self, scan: RootScan) -> bool:
        return bool(self._root(scan).reviewed)

    def files(self, scan: RootScan, limit: int, *, stage: FileStage | None = None) -> list[QueuedFile]:
        """Peek at up to `limit` jobs in FIFO order; no job leaves the queue until acknowledged."""
        if limit < 0:
            raise ValueError("Queue read limit must be non-negative")
        root = self._root(scan)
        condition, args = _stage_filter(stage)
        rows = self._conn.execute(
            "SELECT sequence, path, payload, stage FROM watch_files WHERE root_id = ?"
            + condition + " ORDER BY sequence LIMIT ?",
            (root.id, *args, limit),
        )
        return [QueuedFile(sequence, path, json.loads(payload), stage) for sequence, path, payload, stage in rows]

    def has_unavailable(self, scan: RootScan) -> bool:
        root = self._root(scan)
        return self._conn.execute(
            "SELECT 1 FROM watch_directories WHERE root_id=? AND status='unavailable' LIMIT 1", (root.id,),
        ).fetchone() is not None

    def has_files(self, scan: RootScan, *, stage: FileStage | None = None, offset: int = 0) -> bool:
        root = self._root(scan)
        condition, args = _stage_filter(stage)
        return self._conn.execute(
            "SELECT 1 FROM watch_files WHERE root_id=?" + condition + " LIMIT 1 OFFSET ?", (root.id, *args, offset),
        ).fetchone() is not None

    def file_count(self, scan: RootScan, *, stage: FileStage | None = None) -> int:
        root = self._root(scan)
        condition, args = _stage_filter(stage)
        return self._conn.execute(
            "SELECT count(*) FROM watch_files WHERE root_id = ?" + condition, (root.id, *args),
        ).fetchone()[0]

    def defer(self, scan: RootScan, sequence: int, *, stage: FileStage | None = None) -> bool:
        """Rotate one job to the back of its stage (or transfer it to another stage)."""
        _stage_filter(stage)
        with self._write():
            root = self._root(scan)
            cur = self._conn.execute(
                "UPDATE watch_files SET sequence = ?, stage = coalesce(?, stage) WHERE root_id = ? AND sequence = ?",
                (root.sequence + 1, stage, root.id, sequence),
            )
            if cur.rowcount == 0:
                return False
            self._conn.execute("UPDATE watch_roots SET sequence = sequence + 1 WHERE id = ?", (root.id,))
            return True

    def finish(self, scan: RootScan, sequence: int) -> bool:
        """Acknowledge and remove a job; a later legitimate observation may enqueue it again."""
        with self._write():
            root = self._root(scan)
            return self._conn.execute(
                "DELETE FROM watch_files WHERE root_id = ? AND sequence = ?", (root.id, sequence),
            ).rowcount > 0
