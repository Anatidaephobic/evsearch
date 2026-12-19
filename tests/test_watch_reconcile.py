"""Weight-free tests for conservative Watch reconciliation."""

import errno
import re
from pathlib import Path

import numpy as np

from evsearch import _fsio, fs_guards
from evsearch import _watch_reconcile as reconcile
from evsearch.store_v2 import ChunkInput, StoreV2


def test_reconcile_covered_move_delete_and_shared_gc(tmp_path, monkeypatch):
    root = tmp_path / "root"
    other = tmp_path / "other"
    blocked = root / "blocked"
    folder = root / "gone-folder"
    for path in (blocked, folder, other):
        path.mkdir(parents=True)
    with StoreV2(tmp_path / "test.db") as store:
        for key in ("move", "gone", "shared", "dir", "blocked", "volume"):
            store.upsert_vector(key, np.ones(32, dtype=np.float32))

        def add(path, key):
            path.write_text("regional weather notes")
            st = path.stat()
            directory = store.upsert_directory(path.parent, path.parent.name, chunk_key="dir")
            fid = store.upsert_file(
                dir_id=directory, path=path, dev=st.st_dev, ino=st.st_ino, mtime=st.st_mtime,
                size=st.st_size, kind="doc",
            )
            [cid] = store.replace_file_chunks(fid, [ChunkInput(0, key, "text", body=key)])
            return fid, cid

        src = root / "before.md"
        move_id, chunk_id = add(src, "move")
        deleted = folder / "erase.md"
        add(deleted, "gone")
        shared = root / "share1.md"
        add(shared, "shared")
        add(root / "share2.md", "shared")
        denied = blocked / "hidden.md"
        add(denied, "blocked")
        unavailable = other / "offline.md"
        add(unavailable, "volume")
        other.rename(tmp_path / "unmounted")
        deleted.unlink()
        folder.rmdir()
        shared.unlink()
        dst = root / "after.md"
        src.rename(dst)
        denied.unlink()

        st = dst.lstat()
        did = store.upsert_directory(root, root.name, chunk_key="dir")
        assert reconcile.move_file(store, dst, st, did, "personal", str(dst.relative_to(root))) == move_id
        assert store.get_neighbor_chunks(dst, 0)[0].id == chunk_id
        assert store.search_fts("after")

        real_lstat = Path.lstat
        def safe_lstat(path):
            if path == denied:
                raise PermissionError(errno.EPERM, "not accessible")
            return real_lstat(path)
        monkeypatch.setattr(Path, "lstat", safe_lstat)
        stamp = reconcile.directory_stamp(_fsio.lstat(root))
        coverage = lambda path: ("complete", {"stamp": stamp}) if path == root else None
        assert reconcile.review_files(store, root, "personal", "", lambda _: None)[1:] == (0, 0, True)
        assert reconcile.review_files(store, root, "personal", "", coverage)[1:] == (2, 1, True)
        assert reconcile.review_files(store, root, "personal", "", coverage)[1:] == (0, 0, True)
        assert not store.has_vector("gone")
        assert all(store.has_vector(key) for key in ("shared", "dir", "move", "blocked", "volume"))
        assert store.get_file(denied) and store.get_file(unavailable)
        assert reconcile.review_files(store, other, "personal", "", lambda _: None)[1:] == (0, 0, True)


def test_review_does_not_prune_after_directory_changes_or_follow_alias(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    src = root / "a.md"
    src.touch()
    st = src.lstat()
    with StoreV2(tmp_path / "test.db") as store:
        did = store.upsert_directory(root, root.name)
        fid = store.upsert_file(dir_id=did, path=src, dev=st.st_dev, ino=st.st_ino, mtime=st.st_mtime,
                                size=0, kind="doc")
        stamp = reconcile.directory_stamp(_fsio.lstat(root))
        src.unlink()
        (root / "new.md").touch()
        assert reconcile.review_files(store, root, "personal", "", lambda _: ("complete", {"stamp": stamp}))[1:] == (0, 0, True)
        assert store.get_file(fid)


def test_unmounted_volume_revealing_mountpoint_never_deletes_indexed_files(tmp_path):
    root = tmp_path / "mount-point"
    root.mkdir()
    stamp = reconcile.directory_stamp(_fsio.lstat(root))
    with StoreV2(tmp_path / "test.db") as store:
        did = store.upsert_directory(root, root.name)
        fid = store.upsert_file(dir_id=did, path=root / "offline.md", dev=stamp[0] + 1, ino=1, mtime=1,
                                size=1, kind="doc")
        result = reconcile.review_files(store, root, "personal", "", lambda _: ("complete", {"stamp": stamp}))
        assert result[1:] == (0, 0, True)
        assert store.get_file(fid)


def _indexed(store, path, key, text="regional weather notes"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    st = path.stat()
    store.upsert_vector(key, np.ones(32, dtype=np.float32))
    directory = store.upsert_directory(path.parent, path.parent.name)
    fid = store.upsert_file(
        dir_id=directory, path=path, dev=st.st_dev, ino=st.st_ino, mtime=st.st_mtime, size=st.st_size, kind="doc",
    )
    store.replace_file_chunks(fid, [ChunkInput(0, key, "text", body=text)])
    return fid


def _covered(*complete, excluded=(), stamped=()):
    """Coverage as discovery records it: complete folders carry their stamp, the dataset check too."""
    def coverage(path):
        if path in complete:
            return "complete", {"stamp": reconcile.directory_stamp(_fsio.lstat(path))}
        if path in stamped:
            return "excluded", {"stamp": reconcile.directory_stamp(_fsio.lstat(path))}
        if path in excluded:
            return "excluded", {}
        return None
    return coverage


def _review(store, root, coverage, policy, **kwargs):
    return reconcile.review_files(store, root, "personal", "", coverage, policy=policy, **kwargs)[1:]


def test_review_removes_files_a_rule_now_excludes_once_their_folders_are_covered(tmp_path):
    root = (tmp_path / "root").resolve()
    docs, cache = root / "docs", root / "cache"
    with StoreV2(tmp_path / "test.db") as store:
        denied = _indexed(store, docs / "private.md", "private")
        kept = _indexed(store, docs / "notes.md", "notes")
        shared = _indexed(store, cache / "copy.md", "shared")
        twin = _indexed(store, docs / "twin.md", "shared")
        (cache / "deep").mkdir()
        nested = _indexed(store, cache / "deep" / "file.md", "deep")
        policy = fs_guards.WatchEligibility(root, deny=[docs / "private.md", cache])

        # Without a policy, or before discovery covered the folders, nothing that exists is removed.
        assert _review(store, root, _covered(root, docs), None) == (0, 0, True)
        assert _review(store, root, _covered(root), policy) == (2, 1, True)  # cache: refused by name.
        assert store.get_file(denied) and store.get_file(kept) and store.get_file(twin)
        assert not store.get_file(shared) and not store.get_file(nested)
        assert store.has_vector("shared") and not store.has_vector("deep")  # twin.md still uses "shared".

        assert _review(store, root, _covered(root, docs), policy) == (1, 1, True)
        assert not store.get_file(denied) and store.get_file(kept) and store.get_file(twin)
        assert not store.has_vector("private") and store.has_vector("notes")


def test_review_needs_current_evidence_for_markers_and_datasets(tmp_path):
    root = (tmp_path / "root").resolve()
    marked, photos = root / "marked", root / "photos"
    with StoreV2(tmp_path / "test.db") as store:
        hidden = _indexed(store, marked / "a.md", "a")
        shot = _indexed(store, photos / "IMG_0001.md", "b")
        policy = fs_guards.WatchEligibility(root)
        coverage = _covered(root, excluded=(marked,), stamped=(photos,))

        # The marker is gone again and the dataset folder changed since discovery looked.
        stale = _covered(root, excluded=(marked,), stamped=(photos,))
        (photos / "new.md").write_text("added after the check")
        assert _review(store, root, lambda p: ("excluded", {"stamp": [0, 0, 0, 0]}) if p == photos else stale(p),
                       policy) == (0, 0, True)
        assert store.get_file(hidden) and store.get_file(shot)

        (marked / ".noindex").touch()
        assert _review(store, root, coverage, policy) == (2, 2, True)
        assert not store.get_file(hidden) and not store.get_file(shot)


def test_review_never_treats_unreachable_paths_as_excluded(tmp_path, monkeypatch):
    root = (tmp_path / "root").resolve()
    locked, cloud, inner = root / "locked", root / "cloud", root / "inner"
    with StoreV2(tmp_path / "test.db") as store:
        in_locked = _indexed(store, locked / "a.md", "a")
        in_cloud = _indexed(store, cloud / "b.md", "b")
        in_inner = _indexed(store, inner / "c.md", "c")
        pending = _indexed(store, root / "later" / "d.md", "d")
        policy = fs_guards.WatchEligibility(root, deny=[inner])

        real_lstat = Path.lstat

        def lstat(path):
            if path == locked:
                raise PermissionError(errno.EPERM, "not accessible")
            return real_lstat(path)

        monkeypatch.setattr(Path, "lstat", lstat)
        monkeypatch.setattr(fs_guards, "is_dataless", lambda path: Path(path) == cloud)
        coverage = _covered(root, cloud, excluded=(locked, cloud))
        # Another configured root inside this one decides for itself what is excluded there.
        assert _review(store, root, coverage, policy, nested=[inner]) == (0, 0, True)
        assert all(store.get_file(fid) for fid in (in_locked, in_cloud, in_inner, pending))
        # An interrupted walk (no complete coverage of the root) is not evidence either.
        assert _review(store, root, lambda p: ("pending", {}) if p == root else None, policy) == (0, 0, True)
        assert _review(store, root, coverage, policy) == (1, 1, True)
        assert not store.get_file(in_inner) and store.get_file(in_locked) and store.get_file(in_cloud)


def test_every_skip_reason_is_either_a_rule_or_unavailable():
    source = Path(fs_guards.__file__).read_text(encoding="utf-8")
    reasons = set(re.findall(r'(?:return|yield) \(?"([a-z_]+)"', source))
    reasons |= set(re.findall(r'else "([a-z_]+)"', source))
    assert {"denied", "noindex", "symlink", "dataless", "unverified_iwork", "container_root"} <= reasons
    assert not fs_guards.EXCLUSION_REASONS & fs_guards.UNAVAILABLE_REASONS
    # A new reason must be sorted into one of the two, or review would silently keep its files.
    assert reasons <= fs_guards.EXCLUSION_REASONS | fs_guards.UNAVAILABLE_REASONS, reasons
