"""Weight-free tests for the watch indexer's filesystem and scheduling policy."""

import builtins
import json
import os
import stat
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from evsearch import fs_guards as guards


def test_dataless_flags_and_unsupported_platform():
    assert guards.SF_DATALESS == 0x40000000
    for attrs, expected in [
        ({"st_flags": guards.SF_DATALESS | 1}, True),
        ({"st_flags": 1}, False),
        ({}, False),
    ]:
        with patch.object(guards.os, "lstat", return_value=SimpleNamespace(**attrs)) as lstat:
            assert guards.is_dataless("clip.ts") is expected
            lstat.assert_called_once_with("clip.ts")


def test_dataless_transport_stream_is_never_opened():
    with (
        patch.object(guards.os, "lstat", return_value=SimpleNamespace(st_flags=guards.SF_DATALESS)),
        patch("builtins.open") as open_file,
    ):
        assert not guards.is_mpeg_ts("cloud.ts")
        open_file.assert_not_called()


@pytest.mark.parametrize("offsets,expected", [
    ((0, 188, 376), True),
    ((4, 196, 388), True),
    ((0, 188), False),
    ((0, 188, 388), False),
    ((1, 189, 377), False),
    ((), False),
])
def test_transport_stream_signatures(tmp_path, offsets, expected):
    stream = tmp_path / "file.mts"
    data = bytearray(offsets[-1] + 1) if offsets else bytearray(b"export const x = 1;")
    for offset in offsets:
        data[offset] = 0x47
    stream.write_bytes(data)
    assert guards.is_mpeg_ts(stream) is expected


def _with_ctime(info, ctime_ns):
    fields = list(info[:10])
    fields[9] = ctime_ns // 1_000_000_000
    return os.stat_result(fields, {"st_mtime_ns": info.st_mtime_ns, "st_ctime_ns": ctime_ns})


@pytest.mark.parametrize(("windows", "expected"), [(True, True), (False, None)])
def test_transport_stream_at_ignores_a_stale_windows_ctime(tmp_path, windows, expected):
    stream = tmp_path / "clip.ts"
    data = bytearray(377)
    for offset in (0, 188, 376):
        data[offset] = 0x47
    stream.write_bytes(data)
    # A by-name stat on Windows can carry a ctime a tick off from the handle's.
    stale = _with_ctime(os.stat(stream), os.stat(stream).st_ctime_ns - 1_000_000)
    with guards._fsio.opened_dir(tmp_path) as fd, patch.object(guards._fsio, "IS_WINDOWS", windows):
        if expected is None:
            with pytest.raises(OSError, match="changed before"):
                guards.is_mpeg_ts_at(fd, stream.name, stale)
        else:
            assert guards.is_mpeg_ts_at(fd, stream.name, stale) is expected
            grown = os.stat_result(stale[:6] + (stale.st_size + 1,) + stale[7:],
                                   {"st_mtime_ns": stale.st_mtime_ns, "st_ctime_ns": stale.st_ctime_ns})
            with pytest.raises(OSError, match="changed before"):
                guards.is_mpeg_ts_at(fd, stream.name, grown)


def test_transport_stream_missing_and_symlink_are_not_opened(tmp_path):
    missing = tmp_path / "missing.ts"
    link = tmp_path / "link.ts"
    link.symlink_to(missing)
    with patch("builtins.open") as open_file:
        assert not guards.is_mpeg_ts(missing)
        assert not guards.is_mpeg_ts(link)
        open_file.assert_not_called()


@pytest.mark.parametrize("header,expected", [
    (b"Signature: 8a477f597d28d172789f06886806bc55", True),
    (b"Signature: 8a477f597d28d172789f06886806bc55\n# cached", True),
    (b" Signature: 8a477f597d28d172789f06886806bc55", False),
    (b"Signature: 8a477f597d28d172789f06886806bc5", False),
    (b"Signature: 8A477f597d28d172789f06886806bc55", False),
])
def test_cachedir_tag_exact_header(tmp_path, header, expected):
    (tmp_path / "CACHEDIR.TAG").write_bytes(header)
    assert guards.has_cachedir_tag(tmp_path) is expected


def test_missing_or_dataless_cachedir_tag(tmp_path):
    assert not guards.has_cachedir_tag(tmp_path)
    tag = tmp_path / "CACHEDIR.TAG"
    dir_info = tmp_path.lstat()
    with (
        patch.object(guards.os, "lstat", side_effect=[
            dir_info, SimpleNamespace(st_mode=stat.S_IFREG, st_flags=guards.SF_DATALESS),
        ]) as lstat,
        patch("builtins.open") as open_file,
    ):
        assert not guards.has_cachedir_tag(tmp_path)
        assert [args[0] for args, _ in lstat.call_args_list] == [tmp_path, tag]
        open_file.assert_not_called()


def test_local_prefix_and_directory_checks_use_one_lstat_per_path(tmp_path):
    tag = tmp_path / "CACHEDIR.TAG"
    tag.write_bytes(b"Signature: 8a477f597d28d172789f06886806bc55")
    clip = tmp_path / "000001.ts"
    clip.write_bytes((b"\x47" + b"\0" * 187) * 3)
    with patch.object(guards.os, "lstat", wraps=os.lstat) as lstat:
        assert guards.has_cachedir_tag(tmp_path)
        assert [args[0] for args, _ in lstat.call_args_list] == [tmp_path, tag]
        lstat.reset_mock()
        assert guards.is_machine_generated_media_dataset(tmp_path, 1)
        assert [Path(args[0]) for args, _ in lstat.call_args_list] == [tmp_path, clip]


@pytest.mark.parametrize("name,expected", [
    ("Photos.noindex", True), (".noindex", True), ("noindex", False),
    ("Photos.noindex.backup", False),
])
def test_noindex_directory_name(tmp_path, name, expected):
    directory = tmp_path / name
    directory.mkdir()
    assert guards.is_noindex_dir(directory) is expected


def test_noindex_marker_is_metadata_only(tmp_path):
    marker = tmp_path / ".noindex"
    with (
        patch.object(guards.os, "lstat", side_effect=[
            tmp_path.lstat(), SimpleNamespace(st_mode=stat.S_IFREG, st_flags=guards.SF_DATALESS),
        ]) as lstat,
        patch("builtins.open") as open_file,
    ):
        assert guards.is_noindex_dir(tmp_path)
        assert [args[0] for args, _ in lstat.call_args_list] == [tmp_path, marker]
        open_file.assert_not_called()


def test_noindex_requires_a_local_directory_and_regular_marker(tmp_path):
    suffix = tmp_path / "Photos.noindex"
    with patch.object(guards.os, "lstat", return_value=SimpleNamespace(
        st_mode=stat.S_IFDIR, st_flags=guards.SF_DATALESS,
    )) as lstat:
        assert not guards.is_noindex_dir(suffix)
        lstat.assert_called_once_with(suffix)
    suffix.touch()
    assert not guards.is_noindex_dir(suffix)
    marker = tmp_path / ".noindex"
    marker.mkdir()
    assert not guards.is_noindex_dir(tmp_path)
    marker.rmdir()
    marker.symlink_to(suffix)
    assert not guards.is_noindex_dir(tmp_path)
    marker.unlink()
    marker.touch()
    assert guards.is_noindex_dir(tmp_path)


def test_dataset_count_and_ratio_are_inclusive_and_per_modality(tmp_path):
    for i in range(210):
        (tmp_path / f"IMG_{i:04d}.JPG").touch()
    for i in range(89):
        (tmp_path / f"family photo {i}.png").touch()
    (tmp_path / "0123456789abcdef.wav").touch()
    assert not guards.is_machine_generated_media_dataset(tmp_path)
    (tmp_path / "vacation photo.png").touch()
    assert guards.is_machine_generated_media_dataset(tmp_path)
    (tmp_path / "yet another photo.png").touch()
    assert not guards.is_machine_generated_media_dataset(tmp_path)


def test_dataset_stems_and_scan_scope(tmp_path):
    for name in ("000123.png", "deadbeef1234.png", "550e8400-e29b-41d4-a716-446655440000.webp"):
        (tmp_path / name).touch()
    (tmp_path / "IMG_0004.png").mkdir()
    (tmp_path / "IMG_0005.png").symlink_to(tmp_path / "000123.png")
    (tmp_path / "IMG_0004.png" / "IMG_0006.png").touch()
    assert guards.is_machine_generated_media_dataset(tmp_path, 3, 1.0)
    assert not guards.is_machine_generated_media_dataset(tmp_path, 4, 1.0)
    assert not guards.is_machine_generated_media_dataset(tmp_path / "missing", 1)


def test_dataset_disambiguates_transport_streams(tmp_path):
    (tmp_path / "000123.ts").write_text("export const x = 1;")
    clip = tmp_path / "000124.mts"
    clip.write_bytes((b"\x47" + b"\0" * 187) * 3)
    (tmp_path / "IMG_0001.mov").touch()
    assert guards.is_machine_generated_media_dataset(tmp_path, 2, 1.0)
    assert not guards.is_machine_generated_media_dataset(tmp_path, 3, 1.0)


def test_watch_eligibility_gates_sniffing_and_checks_ancestors(tmp_path, monkeypatch):
    root = tmp_path / "scan"
    for folder in ("Cache", "Marked", "Example.photoslibrary", "gen/schemas", "node_modules"):
        (root / folder).mkdir(parents=True)
    (root / "Cache" / "CACHEDIR.TAG").write_bytes(b"Signature: 8a477f597d28d172789f06886806bc55")
    (root / "Marked" / ".noindex").touch()
    root.joinpath("Alias").symlink_to(root / "Marked", target_is_directory=True)
    denied = {
        root / "Cache" / "hidden.ts": "cachedir",
        root / "Marked" / "hidden.ts": "noindex",
        root / "Example.photoslibrary" / "hidden.ts": "package",
        root / "gen" / "schemas" / "hidden.ts": "path_rule",
        root / "node_modules" / "hidden.ts": "ignored_dir",
        root / "Alias" / "hidden.ts": "symlink",
        root / "link.ts": "symlink",
        root / ".env.hidden.ts": "path_rule",
        root / "cloud.ts": "dataless",
        root / "secret.key": "path_rule",
    }
    for path in denied:
        if path.parent.name != "Alias" and path.name != "link.ts":
            path.write_text("content that must not be opened")
    root.joinpath("link.ts").symlink_to(root / "cloud.ts")
    local = root / "local.ts"
    local.write_bytes((b"\x47" + b"\0" * 187) * 3)
    real_is_dataless = guards.is_dataless
    monkeypatch.setattr(guards, "is_dataless", lambda path: path.name == "cloud.ts" or real_is_dataless(path))
    policy = guards.WatchEligibility(root)

    with patch("builtins.open", wraps=builtins.open) as open_file:
        for path, expected in denied.items():
            reason, _ = policy.check(path)
            if reason is None:
                guards.is_mpeg_ts(path)
            assert reason == expected
        assert [call.args[0] for call in open_file.call_args_list] == [root / "Cache" / "CACHEDIR.TAG"]
        assert policy.check(local) == (None, local.lstat())
        assert guards.is_mpeg_ts(local)
        assert open_file.call_args.args[0] == local

    assert policy.check(tmp_path / "stray.ts") == ("outside_root", None)
    assert policy.check(root / "Marked" / ".." / "local.ts") == ("outside_root", None)
    assert guards.WatchEligibility(root / "Alias").check(root / "Alias")[0] == "symlink"
    assert guards.WatchEligibility(root / "Marked").check(root / "Marked")[0] == "noindex"
    assert guards.WatchEligibility(root / "Example.photoslibrary").check(root / "Example.photoslibrary")[0] == "package"


def test_watch_eligibility_denies_home_and_system_views_without_io(tmp_path):
    homes = tmp_path / "Users"
    home = homes / "Current"
    home.mkdir(parents=True)
    private = (
        (homes / "Another" / "Notes", "other_home"),
        # A case variant of the home is another home only where names are case-sensitive;
        # on Windows it is the same folder.
        *(((homes / "current" / "Notes", "other_home"),) if sys.platform != "win32" else ()),
        # App data in the home: ~/Library, or ~\AppData on Windows.
        (home / ("AppData" if sys.platform == "win32" else "Library") / "Notes", "home_library"),
        (home / "Backups.backupdb" / "Notes", "backup"),
        (Path("/Volumes/.timemachine/Mac/Notes"), "backup"),
        # macOS system trees. On Windows these driveless paths are folders on the
        # current drive (and a leading // is a network share), so they don't apply.
        *((
            (Path("/System/Volumes/Data/Users/Current/Documents"), "virtual_tree"),
            (Path("//System/Volumes/Data/Users/Current/Documents"), "virtual_tree"),
            (Path("/dev/disk0"), "device"),
            (Path("/private/var/db/dslocal"), "private_system"),
        ) if sys.platform != "win32" else ()),
        (Path("/"), "container_root"),
        # On Windows a driveless /Users is on the current drive, which need not hold the
        # profiles folder (CI checks out on D:), so name the system drive's folder.
        (Path(os.environ.get("SystemDrive", "C:") + "\\Users") if sys.platform == "win32" else Path("/Users"),
         "container_root"),
    )
    with patch.object(guards.os, "lstat") as lstat, patch("builtins.open") as open_file:
        for root, reason in private:
            assert guards.WatchEligibility(root, home=home).check(root) == (reason, None)
            # The system opt-in never lifts these views, homes, backups or container roots.
            assert guards.WatchEligibility(root, home=home, include_system=True).check(root) == (reason, None)
        # macOS and POSIX system trees; on Windows these are folders on the current drive.
        posix_system_trees = (Path("/System/Library"), Path("/Library/Documentation"), Path("/usr/share/man"), Path("/etc"))
        for root in posix_system_trees if sys.platform != "win32" else ():
            assert guards.WatchEligibility(root, home=home).check(root) == ("system_tree", None)
        lstat.assert_not_called()
        open_file.assert_not_called()
    documents = home / "Documents"
    documents.mkdir()
    assert guards.WatchEligibility(documents, home=home).check(documents)[0] is None


def test_watch_eligibility_active_exclusions_cover_aliases_and_descendants(tmp_path):
    root = tmp_path / "root"
    state = root / "state"
    state.mkdir(parents=True)
    alias = tmp_path / "alias"
    alias.symlink_to(root, target_is_directory=True)
    db = root / "Index.db"
    db.touch()
    policy = guards.WatchEligibility(
        root, excluded_paths=[alias / "Index.db", alias / "Index.db-wal"],
        excluded_trees=[alias / "state"],
    )
    with patch.object(guards.os, "lstat") as lstat:
        for path in (db, root / "Index.db-wal", state, state / "journal.json"):
            assert policy.check(path) == ("excluded", None)
        lstat.assert_not_called()
    note = root / "state of play.md"
    note.touch()
    assert policy.check(note)[0] is None
    license_file = root / "LICENSE.md"
    license_file.touch()
    assert policy.check(license_file)[0] is None
    assert guards.WatchEligibility(root, "code").check(license_file)[0] == "path_rule"


def test_watch_eligibility_fails_closed_on_mount_or_inaccessible_ancestor(tmp_path, monkeypatch):
    root = tmp_path / "root"
    mount = root / "volume"
    mount.mkdir(parents=True)
    on_mount = mount / "doc.md"
    on_mount.touch()
    inaccessible = root / "private"
    inaccessible.mkdir()
    real_lstat = Path.lstat
    device = root.lstat().st_dev + 1

    def lstat(path, *args, **kwargs):
        if path == inaccessible:
            raise PermissionError(path)
        info = real_lstat(path, *args, **kwargs)
        if path == mount or path == on_mount:
            return SimpleNamespace(st_mode=info.st_mode, st_dev=device)
        return info

    monkeypatch.setattr(Path, "lstat", lstat)
    policy = guards.WatchEligibility(root)
    _, parent = policy.check(root)
    assert policy.check(mount, parent_stat=parent)[0] == "mount"
    assert policy.check(on_mount) == ("mount", None)
    assert policy.check(inaccessible / "doc.md") == ("unreadable", None)
    assert guards.WatchEligibility(mount).check(on_mount)[0] is None


def test_watch_eligibility_uses_supplied_lstat_and_rechecks_markers_for_arbitrary_paths(tmp_path):
    parent = tmp_path / "parent"
    parent.mkdir()
    path = parent / "doc.md"
    path.touch()
    policy = guards.WatchEligibility(tmp_path)
    _, parent_stat = policy.check(parent)
    info = path.lstat()
    with patch.object(guards.os, "lstat") as lstat:
        assert policy.check(path, stat_result=info, parent_stat=parent_stat) == (None, info)
        cloud = SimpleNamespace(st_mode=info.st_mode, st_dev=info.st_dev, st_flags=guards.SF_DATALESS)
        assert policy.check(path, stat_result=cloud, parent_stat=parent_stat) == ("dataless", cloud)
        lstat.assert_not_called()
    (parent / ".noindex").touch()  # A marker can appear while an item waits in the queue.
    assert policy.check(path) == ("noindex", None)
    assert policy.check(path, markers=False)[0] is None
    assert policy.check(parent / "absent", markers=False) == ("missing", None)


def test_watch_eligibility_never_opens_dataless_or_symlinked_cache_tag(tmp_path, monkeypatch):
    tag = tmp_path / "CACHEDIR.TAG"
    tag.touch()
    policy = guards.WatchEligibility(tmp_path)
    monkeypatch.setattr(guards, "is_dataless", lambda path: path == tag)
    with patch("builtins.open") as open_file:
        assert policy.check(tmp_path)[0] == "dataless"
        tag.unlink()
        tag.symlink_to(tmp_path / "unvalidated")
        assert policy.check(tmp_path)[0] is None
        open_file.assert_not_called()


def test_watch_dataset_tally_is_name_only_and_separate_from_policy(tmp_path):
    assert guards.media_dataset_signal("IMG_0002.JPG") == ("image", True)
    assert guards.media_dataset_signal("vacation.jpg") == ("image", False)
    assert guards.media_dataset_signal("00001.ts") is None
    assert guards.media_dataset_signal("00001.ts", transport_stream=True) == ("video", True)
    tally = guards.MediaDatasetTally()
    directory = tmp_path / "dataset"
    directory.mkdir()
    for name in ("IMG_0001.png", "IMG_0002.jpg", "holiday.webp", "012.wav"):
        tally.add(name)
        (directory / name).touch()
    assert tally.is_dataset(3, 2 / 3)
    assert not tally.is_dataset(4, 0.60)
    assert guards.is_machine_generated_media_dataset(directory, 3, 2 / 3)
    assert guards.WatchEligibility(tmp_path).check(directory)[0] is None
    assert guards.WatchEligibility(directory).check(directory)[0] is None


def test_journal_completion_persists_and_is_session_scoped(tmp_path):
    path = tmp_path / "document.pdf"
    path.write_bytes(b"pdf")
    state = tmp_path / "state"
    first = guards.ExtractionQuarantine(state, "first")
    second = guards.ExtractionQuarantine(state, "second")
    first.mark_started(path)
    second.mark_started(path)
    second.mark_finished(path)
    records = json.loads((state / "extracting.json").read_text())
    assert records == [{"path": str(path.resolve()), "mtime": path.stat().st_mtime_ns, "size": 3,
                        "session_id": "first"}]
    first.mark_finished(path)
    assert json.loads((state / "extracting.json").read_text()) == []
    assert not second.is_quarantined(path)


@pytest.mark.parametrize("payload", [
    b'[{"path":', b'null', b'{}', b'[null]', b'[{"path":"/tmp/a"}]', b'\xff',
    b'[{"path":"/tmp/a","mtime":1,"size":true,"session_id":"x"}]',
    b'[{"path":"/tmp/a","mtime":{},"size":1,"session_id":"x"}]',
    b'[{"path":"relative","mtime":1,"size":1,"session_id":"x"}]',
])
@pytest.mark.parametrize("name", ["extracting.json", "quarantine.json"])
def test_corrupt_journals_are_backed_up_and_recover(tmp_path, payload, name):
    state = tmp_path / "state"
    journal = guards.ExtractionQuarantine(state)
    path = tmp_path / "doc"
    path.touch()
    damaged = state / name
    damaged.write_bytes(payload)
    if name == "extracting.json":
        assert journal.recover_stale_sessions() == 0
    else:
        assert not journal.is_quarantined(path)
    assert not damaged.exists()
    assert (state / f"{name}.corrupt").read_bytes() == payload
    journal.mark_started(path)
    journal.quarantine_file(path)
    assert journal.is_quarantined(path)


def test_corrupt_backup_does_not_overwrite_existing_copy(tmp_path):
    journal = guards.ExtractionQuarantine(tmp_path)
    damaged = tmp_path / "extracting.json"
    for payload in (b'[', b'{'):
        damaged.write_bytes(payload)
        assert journal.recover_stale_sessions() == 0
    assert (tmp_path / "extracting.json.corrupt").read_bytes() == b'['
    assert [p.read_bytes() for p in tmp_path.glob("extracting.json.corrupt.*")] == [b'{']


def test_journal_normalizes_parent_aliases_but_not_leaf_symlinks(tmp_path):
    parent = tmp_path / "real"
    parent.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(parent, target_is_directory=True)
    target = parent / "target"
    target.touch()
    leaf = parent / "leaf"
    leaf.symlink_to(target)
    state = tmp_path / "state"
    journal = guards.ExtractionQuarantine(state, "test")
    journal.mark_started(alias / "leaf")
    [record] = json.loads((state / "extracting.json").read_text())
    assert record["path"] == str(parent.resolve() / "leaf")
    assert record["size"] == leaf.lstat().st_size
    journal.mark_finished(leaf)
    assert json.loads((state / "extracting.json").read_text()) == []
    journal.mark_started(leaf)
    journal.quarantine_file(alias / "leaf")
    assert journal.is_quarantined(leaf)
    assert journal.is_quarantined(alias / "leaf")
    assert not journal.is_quarantined(target)
    target.unlink()
    assert journal.is_quarantined(leaf)  # Leaf lstat still works for a dangling link.


def test_journal_reads_legacy_parent_alias_key(tmp_path):
    path = tmp_path / "file"
    path.touch()
    alias = tmp_path / "alias"
    alias.symlink_to(tmp_path, target_is_directory=True)
    state = tmp_path / "state"
    journal = guards.ExtractionQuarantine(state, "new")
    (state / "extracting.json").write_text(json.dumps([{
        "path": str(alias / "file"), "mtime": path.lstat().st_mtime_ns,
        "size": path.lstat().st_size, "session_id": "old",
    }]))
    assert journal.recover_stale_sessions() == 1
    assert journal.is_quarantined(path)


def test_journal_recovers_only_stale_sessions(tmp_path):
    state = tmp_path / "state"
    stale, active, current = [tmp_path / name for name in ("stale", "active", "current")]
    for path in (stale, active, current):
        path.touch()
    guards.ExtractionQuarantine(state, "crashed").mark_started(stale)
    guards.ExtractionQuarantine(state, "live").mark_started(active)
    journal = guards.ExtractionQuarantine(state, "new")
    journal.mark_started(current)
    assert journal.recover_stale_sessions({"live"}) == 1
    assert journal.recover_stale_sessions({"live"}) == 0
    assert journal.is_quarantined(stale)
    assert not journal.is_quarantined(active)
    assert not journal.is_quarantined(current)
    assert json.loads((state / "quarantine.json").read_text())[0]["session_id"] == "crashed"


@pytest.mark.parametrize("changed", ["mtime", "size"])
def test_timeout_quarantine_persists_and_clears_on_version_change(tmp_path, changed):
    state = tmp_path / "state"
    path = tmp_path / "document.pdf"
    path.write_bytes(b"pdf")
    journal = guards.ExtractionQuarantine(state, "timed-out")
    journal.mark_started(path)
    journal.quarantine_file(path)
    assert json.loads((state / "extracting.json").read_text()) == []
    journal = guards.ExtractionQuarantine(state)
    assert journal.is_quarantined(path)
    before = path.stat()
    if changed == "size":
        path.write_bytes(b"larger")
    mtime = before.st_mtime_ns + (2_000_000_000 if changed == "mtime" else 0)
    os.utime(path, ns=(before.st_atime_ns, mtime))
    assert not journal.is_quarantined(path)
    assert json.loads((state / "quarantine.json").read_text()) == []


def test_recovery_is_idempotent_if_second_journal_write_fails(tmp_path):
    path = tmp_path / "document.pdf"
    path.touch()
    state = tmp_path / "state"
    guards.ExtractionQuarantine(state, "stale").mark_started(path)
    journal = guards.ExtractionQuarantine(state)
    replace = os.replace

    def interrupt_extraction_update(source: Path, dest: Path) -> None:
        if dest.name == "extracting.json":
            raise OSError("interrupted")
        replace(source, dest)

    with patch.object(guards.os, "replace", side_effect=interrupt_extraction_update):
        with pytest.raises(OSError, match="interrupted"):
            journal.recover_stale_sessions()
    assert journal.is_quarantined(path)
    assert journal.recover_stale_sessions() == 1
    assert journal.recover_stale_sessions() == 0
    assert len(json.loads((state / "quarantine.json").read_text())) == 1


def test_recovery_preserves_quarantine_for_current_version(tmp_path):
    path = tmp_path / "document.pdf"
    path.touch()
    state = tmp_path / "state"
    guards.ExtractionQuarantine(state, "stale").mark_started(path)
    path.write_bytes(b"new version")
    journal = guards.ExtractionQuarantine(state, "current")
    journal.quarantine_file(path)
    assert journal.recover_stale_sessions() == 1
    assert journal.is_quarantined(path)
    [record] = json.loads((state / "quarantine.json").read_text())
    assert record["session_id"] == "current"


def test_timeout_uses_started_version_not_new_contents(tmp_path):
    path = tmp_path / "document.pdf"
    path.touch()
    journal = guards.ExtractionQuarantine(tmp_path / "state")
    journal.mark_started(path)
    path.write_bytes(b"replacement")
    journal.quarantine_file(path)
    assert not journal.is_quarantined(path)


def test_timeout_before_journaling_can_quarantine_directly(tmp_path):
    path = tmp_path / "document.pdf"
    path.touch()
    journal = guards.ExtractionQuarantine(tmp_path / "state")
    journal.quarantine_file(path)
    assert journal.is_quarantined(path)
    path.unlink()
    assert not journal.is_quarantined(path)


def test_failed_atomic_replace_keeps_existing_journal(tmp_path):
    path = tmp_path / "first"
    other = tmp_path / "second"
    path.touch()
    other.touch()
    state = tmp_path / "state"
    journal = guards.ExtractionQuarantine(state)
    journal.mark_started(path)
    before = (state / "extracting.json").read_bytes()
    with patch.object(guards.os, "replace", side_effect=OSError("replace failed")):
        with pytest.raises(OSError, match="replace failed"):
            journal.mark_started(other)
    assert (state / "extracting.json").read_bytes() == before
    assert not list(state.glob("*.tmp"))


@pytest.mark.parametrize("overrides,hold,micro_sleep", [
    ({}, False, False),
    ({"low_power": True}, True, False),
    ({"thermal_state": "fair"}, False, False),
    ({"thermal_state": guards.ThermalState.SERIOUS}, True, False),
    ({"thermal_state": "critical"}, True, False),
    ({"thermal_state": ".serious"}, True, False),
    ({"thermal_state": " .CRITICAL  "}, True, False),
    ({"thermal_state": "SERIOUS"}, True, False),
    ({"thermal_state": ".Fair"}, False, False),
    ({"on_battery": True}, True, False),
    ({"on_battery": True, "allow_on_battery": True}, False, False),
    ({"low_power": True, "on_battery": True, "allow_on_battery": True}, True, False),
    ({"non_self_cpu_load": 0.89}, False, False),
    ({"non_self_cpu_load": 0.90}, True, False),
    ({"non_self_cpu_load": 0.90, "num_cores": 16}, True, False),
    ({"non_self_cpu_load": 0.71, "num_cores": 4}, True, False),
    ({"non_self_cpu_load": 2.40}, False, False),  # Load-average units are not valid fractions.
    ({"non_self_cpu_load": float("nan")}, False, False),
    ({"hid_idle_seconds": 4.99}, False, True),
    ({"hid_idle_seconds": 5.0}, False, False),
    ({"low_power": True, "hid_idle_seconds": 0.0}, True, True),
])
def test_throttle(overrides, hold, micro_sleep):
    inputs = dict(low_power=False, thermal_state="nominal", on_battery=False) | overrides
    result = guards.evaluate_throttle(**inputs)
    assert result.hold is hold
    assert result.micro_sleep is micro_sleep


@pytest.mark.parametrize("override", [{}, {"low_power": True}, {"thermal_state": "serious"}, {"on_battery": True}])
def test_throttle_distinguishes_cpu_only_from_safety_hold(override):
    inputs = dict(low_power=False, thermal_state="nominal", on_battery=False, non_self_cpu_load=0.95)
    decision = guards.evaluate_throttle(**(inputs | override))
    assert decision.hold
    assert decision.cpu_only_hold is (not override)


def test_unknown_thermal_state_raises_even_when_already_held():
    with pytest.raises(ValueError, match="ThermalState"):
        guards.evaluate_throttle(low_power=True, thermal_state="unknown", on_battery=False)


def test_mlx_memory_caps_floor_and_large_headroom():
    mib = 1024 * 1024
    assert guards.compute_mlx_memory_caps(100, 20, 10) == (130, 256 * mib)
    assert guards.compute_mlx_memory_caps(100, 20, 800 * mib + 1) == (
        120 + 800 * mib + 1, 400 * mib,
    )
    assert guards.compute_mlx_memory_caps(100, 20, -30) == (100, 256 * mib)
    with pytest.raises(ValueError, match="resident_weights_bytes"):
        guards.compute_mlx_memory_caps(-1, 20, 100)


def test_watch_eligibility_include_system_opt_in(tmp_path):
    usr_share = Path("/usr/share")
    if not usr_share.is_dir():
        pytest.skip("needs a host /usr/share directory")
    assert guards.WatchEligibility(usr_share).check(usr_share)[0] == "system_tree"
    assert guards.WatchEligibility(usr_share, include_system=True).check(usr_share)[0] is None

    root = tmp_path / "root"
    for rel in ("Tool.app/Contents", "Kit.framework/Resources", "Report.pages", "Album.photoslibrary"):
        (root / rel).mkdir(parents=True)
    (root / "Tool.app" / "Contents" / "readme.md").write_text("Bundled help.")
    (root / ".env.local").write_text("SECRET=1")
    default = guards.WatchEligibility(root)
    # Bundles are apps: --include-system (the OS itself) leaves them out.
    assert guards.WatchEligibility(root, include_system=True).check(root / "Kit.framework")[0] == "system_package"
    opted = guards.WatchEligibility(root, include=("apps",))
    assert default.check(root / "Tool.app" / "Contents" / "readme.md")[0] == "system_package"
    assert default.check(root / "Kit.framework")[0] == "system_package"
    assert opted.check(root / "Tool.app" / "Contents" / "readme.md")[0] is None
    assert opted.check(root / "Kit.framework")[0] is None
    # Document/library packages and secrets are not system files.
    assert opted.check(root / "Report.pages")[0] == "package"
    assert opted.check(root / "Album.photoslibrary")[0] == "package"
    assert opted.check(root / ".env.local")[0] == "path_rule"
