"""Weight-free coverage of durable watch discovery state on temporary SQLite DBs."""

import sqlite3

import numpy as np
import pytest

from evsearch._watch_state import StaleWatchStateError, WatchState
from evsearch.store_v2 import ChunkInput, StoreV2


def test_batch_rollback_and_committed_replay_after_reopen(tmp_path):
    db = tmp_path / "index.db"
    with StoreV2(db) as store:
        watch = WatchState(store)
        scan = watch.begin("/root", "personal")
        task = watch.next_directory(scan)

        # Fail even after the directory checkpoint UPDATE has run, at the commit boundary.
        def deny_commit(op, operation, *_):
            if op == sqlite3.SQLITE_TRANSACTION and operation == "COMMIT":
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        store._conn.set_authorizer(deny_commit)
        try:
            with pytest.raises(sqlite3.DatabaseError, match="not authorized"):
                watch.commit_directory(
                    scan, task, checkpoint={"offset": 100}, children=["/root/sub"],
                    files=[("/root/a.md", {"mtime_ns": 100})],
                )
        finally:
            store._conn.set_authorizer(None)

    with StoreV2(db) as store:
        watch = WatchState(store)
        assert watch.begin("/root", "personal") == scan
        assert watch.next_directory(scan) == task
        assert watch.coverage(scan, "/root/sub") is None
        assert watch.file_count(scan) == 0
        watch.commit_directory(
            scan, task, checkpoint={"offset": 100}, children=["/root/sub"],
            files=[("/root/a.md", {"mtime_ns": 100})],
        )
        # Simulate losing the caller's acknowledgement after the commit succeeded.

    with StoreV2(db) as store:
        watch = WatchState(store)
        assert watch.begin("/root", "personal") == scan
        with pytest.raises(StaleWatchStateError):
            watch.commit_directory(scan, task, checkpoint={"offset": 100})
        child = watch.next_directory(scan)
        assert child.path == "/root/sub"
        watch.commit_directory(scan, child, checkpoint={}, status="complete")
        resumed = watch.next_directory(scan)
        assert resumed.path == "/root"
        assert resumed.checkpoint == {"offset": 100}
        watch.commit_directory(
            scan, resumed, checkpoint={}, status="complete", children=["/root/sub"],
            files=[("/root/a.md", {"mtime_ns": 100})],
        )
        assert watch.next_directory(scan) is None
        assert watch.coverage(scan, "/root/sub") == ("complete", {})
        assert [(item.path, item.payload) for item in watch.files(scan, 10)] == [
            ("/root/a.md", {"mtime_ns": 100}),
        ]


def test_reset_parent_requeues_a_rediscovered_child(tmp_path):
    with StoreV2(tmp_path / "index.db") as store:
        state = WatchState(store)
        scan = state.begin("/root", "personal")
        state.commit_directory(scan, state.next_directory(scan), checkpoint={"page": 1}, children=["/root/child"])
        child = state.next_directory(scan)
        assert child.path == "/root/child"
        state.commit_directory(scan, child, checkpoint={"stamp": [1]}, status="complete")
        state.reset_directory(scan, state.next_directory(scan))
        state.commit_directory(scan, state.next_directory(scan), checkpoint={},
                               children=["/root/child"], status="complete")
        child = state.next_directory(scan)
        assert child.path == "/root/child" and child.checkpoint == {}
        state.commit_directory(scan, child, checkpoint={"stamp": [2]}, status="complete")
        assert state.coverage(scan, "/root/child") is None  # No destructive review this generation.


def test_directory_checkpoint_token_and_conservative_coverage(tmp_path):
    with StoreV2(tmp_path / "coverage.db") as store:
        watch = WatchState(store)
        scan = watch.begin("/root", "personal")
        start = watch.next_directory(scan)
        watch.commit_directory(
            scan, start, checkpoint={"position": 40}, children=["/root/old", "/root/denied"],
        )
        assert watch.coverage(scan, "/root") == ("pending", {"position": 40})
        watch.commit_directory(scan, watch.next_directory(scan), checkpoint={}, status="complete")
        watch.commit_directory(scan, watch.next_directory(scan), checkpoint={}, status="unavailable")
        assert watch.next_directory(scan).checkpoint == {"position": 40}
        watch.reset_directory(scan, watch.next_directory(scan))
        reset = watch.next_directory(scan)
        assert reset.path == start.path and reset.checkpoint == start.checkpoint == {}
        with pytest.raises(StaleWatchStateError):
            watch.commit_directory(scan, start, checkpoint={})
        watch.commit_directory(
            scan, reset, checkpoint={"device": 42}, status="complete", children=["/root/excluded"],
        )
        assert not watch.is_exhausted(scan)
        watch.commit_directory(scan, watch.next_directory(scan), checkpoint={}, status="excluded")
        assert watch.is_exhausted(scan)
        assert watch.coverage(scan, "/root") == ("complete", {"device": 42})
        assert watch.coverage(scan, "/root/old") is None  # Ancestor restart invalidated authority.
        assert watch.coverage(scan, "/root/denied") == ("unavailable", {})
        assert watch.coverage(scan, "/root/excluded") == ("excluded", {})
        assert watch.coverage(scan, "/root/unseen") is None


def test_root_and_scope_isolation_generations_and_bounded_fifo(tmp_path):
    with StoreV2(tmp_path / "queue.db") as store:
        watch = WatchState(store)
        scan = watch.begin("/root", "personal")
        code = watch.begin("/root", "code")
        other = watch.begin("/other", "personal")
        task = watch.next_directory(scan)
        with pytest.raises(StaleWatchStateError):
            watch.commit_directory(code, task, checkpoint={}, status="unavailable")
        watch.commit_directory(
            scan, task, checkpoint={}, files=[(f"/root/{i}", {"i": i}) for i in range(3)],
        )
        initial = watch.files(scan, 2, stage="opening")
        assert [item.path for item in initial] == ["/root/0", "/root/1"]
        assert watch.files(scan, 0) == []
        with pytest.raises(ValueError):
            watch.files(scan, -1)
        assert watch.file_count(code) == watch.file_count(other) == 0
        assert watch.defer(scan, initial[0].sequence, stage="tail")
        assert not watch.defer(scan, initial[0].sequence)
        assert not watch.finish(scan, initial[0].sequence)
        assert [item.path for item in watch.files(scan, 3)] == ["/root/1", "/root/2", "/root/0"]
        assert [(item.path, item.stage) for item in watch.files(scan, 3, stage="tail")] == [
            ("/root/0", "tail"),
        ]
        assert watch.file_count(scan, stage="opening") == 2
        assert watch.file_count(scan) == 3
        assert watch.defer(scan, initial[1].sequence)
        rotated_1 = watch.files(scan, 2, stage="opening")[-1]
        assert rotated_1.path == "/root/1" and rotated_1.sequence != initial[1].sequence
        with pytest.raises(ValueError):
            watch.restart(scan)
        watch.commit_directory(
            scan, watch.next_directory(scan), checkpoint={}, status="complete",
            files=[("/root/1", {"i": 10}), ("/root/0", {"i": 0})],
        )
        assert not watch.finish(scan, rotated_1.sequence)  # New payload supersedes old work.
        assert watch.file_count(scan, stage="tail") == 1  # Unchanged payload retains stage.
        assert watch.begin("/root", "personal").state == "complete"
        watch.mark_reviewed(scan)
        with pytest.raises(ValueError):
            watch.restart(scan)
        for item in watch.files(scan, 3):
            assert watch.finish(scan, item.sequence)
            assert not watch.finish(scan, item.sequence)
        assert watch.file_count(scan) == 0
        assert watch.begin("/root", "personal").generation == scan.generation
        following = watch.restart(scan)
        assert following.generation == scan.generation + 1
        assert following.state == "pending"
        assert watch.coverage(following, "/root") == ("pending", {})
        assert not watch.is_reviewed(following)
        assert watch.review_after(following) is None
        with pytest.raises(StaleWatchStateError):
            watch.next_directory(scan)
        assert watch.begin("/root", "code") == code
        assert watch.begin("/other", "personal") == other
        assert watch.next_directory(other).path == "/other"


def test_review_transaction_revalidates_and_resume_survives_reopen(tmp_path):
    db = tmp_path / "review.db"
    with StoreV2(db) as store:
        watch = WatchState(store)
        scan = watch.begin("/root", "personal")
        with pytest.raises(ValueError):
            with watch.review_transaction(scan):
                pytest.fail("Unfinished generation cannot be finalized")
        watch.commit_directory(scan, watch.next_directory(scan), status="complete", checkpoint={"dev": 42})
        with pytest.raises(ValueError):
            watch.restart(scan)  # An empty queue doesn't mean review is complete.
        with watch.review_transaction(scan) as conn:
            assert watch.coverage(scan, "/root") == ("complete", {"dev": 42})
            conn.execute("INSERT INTO contexts VALUES ('/before', 'first batch')")
            watch.set_review_after(scan, "/root/first")
        with pytest.raises(RuntimeError, match="injected review fault"):
            with watch.review_transaction(scan) as conn:
                conn.execute("INSERT INTO contexts VALUES ('/failed', 'discarded batch')")
                watch.set_review_after(scan, "/root/second")
                watch.mark_reviewed(scan)
                raise RuntimeError("injected review fault")

    with StoreV2(db) as store:
        watch = WatchState(store)
        assert watch.begin("/root", "personal").generation == scan.generation
        assert not watch.is_reviewed(scan)
        assert watch.review_after(scan) == "/root/first"
        assert store.get_contexts_for_path("/before") == [("/before", "first batch")]
        assert store.get_contexts_for_path("/failed") == []
        watch.mark_reviewed(scan)
        watch.mark_reviewed(scan)

    with StoreV2(db) as store:
        watch = WatchState(store)
        assert watch.is_reviewed(scan)
        watch.restart(scan)
        with pytest.raises(StaleWatchStateError):
            with watch.review_transaction(scan):
                pytest.fail("Superseded generation cannot be finalized")


def test_additive_open_preserves_existing_index_and_parity(tmp_path):
    db = tmp_path / "old-v2.db"
    tables = ("files", "chunks", "fts", "vectors", "vector_signs", "directories", "meta", "contexts")

    def snapshot(store):
        return {
            table: store._conn.execute(
                f"SELECT {'rowid, ' if table == 'fts' else ''}* FROM {table} ORDER BY 1",
            ).fetchall()
            for table in tables
        }

    with StoreV2(db) as store:
        vector = np.array([1.0, 0.0], dtype=np.float32)
        store.set_golden_parity(vector, model_id="synthetic", runtime_version="test")
        store.set_context("/root", "legacy context")
        store.upsert_vector("legacy", vector)
        directory = store.upsert_directory("/root", "root", scope="code", chunk_key="legacy")
        file = store.upsert_file(
            dir_id=directory, path="/root/keep.py", dev=1, ino=2, mtime=3, size=4, kind="code", scope="code",
        )
        store.replace_file_chunks(file, [ChunkInput(0, "legacy", "text", body="keep searching")])
        before = snapshot(store)
        # Simulate the on-disk v2 schema before watch tables existed.
        with store._conn:
            for table in ("watch_files", "watch_directories", "watch_roots"):
                store._conn.execute(f"DROP TABLE {table}")

    with StoreV2(db) as store:
        watch = WatchState(store)
        scan = watch.begin("/root", "code")
        watch.commit_directory(scan, watch.next_directory(scan), checkpoint={}, status="unavailable")
        assert watch.coverage(scan, "/root") == ("unavailable", {})
        assert watch.is_exhausted(scan)
        assert snapshot(store) == before
