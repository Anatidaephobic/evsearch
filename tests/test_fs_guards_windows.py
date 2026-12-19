"""Which Windows folders Watch refuses, and why.

The table-driven tests build the Windows rules from a fixed environment and run on
every platform, so a Mac or Linux run checks the Windows decisions too. The tests
at the end run only on Windows, against the real system folders and real junctions.
"""

from __future__ import annotations

import os
import stat
import sys
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

import pytest

from evsearch import _fsio
from evsearch import fs_guards as guards

ENV = {
    "SystemDrive": "C:",
    "SystemRoot": r"C:\Windows",
    "ProgramFiles": r"C:\Program Files",
    "ProgramFiles(x86)": r"C:\Program Files (x86)",
    "ProgramData": r"C:\ProgramData",
}
HOME = r"C:\Users\Ana"
def _rules(env=ENV, known=None, home=HOME, **kwargs) -> guards.PathRules:
    return guards.PathRules(guards.windows_tables(env, known_folders=known or {}), home, **kwargs)


# (path, reason by default, the --include category that lifts it, if any)
WINDOWS_CASES = [
    # Personal folders, including a OneDrive folder and the shared Public profile.
    (r"C:\Users\Ana\Documents\Taxes", None, None),
    (r"C:\Users\Ana\OneDrive\Pictures", None, None),
    (r"C:\Users\Public\Documents\Scans", None, None),
    (r"D:\Photos\2024", None, None),
    (r"\\nas\photos\2024", None, None),
    (r"\\?\UNC\nas\photos\2024", None, None),
    (r"C:\Users\ana\documents", None, None),  # Same home, other case.
    # The OS itself: --include system.
    (r"C:\Windows\System32", "system_tree", "system"),
    (r"c:\WINDOWS\Fonts", "system_tree", "system"),
    (r"C:/Windows/Web/Wallpaper", "system_tree", "system"),
    (r"C:\ProgramData\Vendor", "system_tree", "system"),
    (r"E:\Windows\System32", "system_tree", "system"),
    # Installed software: --include apps.
    (r"C:\Program Files\Vendor\App", "app_tree", "apps"),
    (r"C:\Program Files (x86)\Vendor", "app_tree", "apps"),
    (r"D:\Program Files\Vendor", "app_tree", "apps"),
    (r"D:\Program Files (x86)\Vendor", "app_tree", "apps"),
    (r"D:\WindowsApps\Package", "app_tree", "apps"),
    (r"D:\XboxGames\Game\Content", "app_tree", "apps"),
    (r"D:\SteamLibrary\steamapps\common\Game", "app_tree", "apps"),
    (r"\\nas\share\Program Files\App", "app_tree", "apps"),
    # Other spellings of the same folders.
    (r"\\?\C:\Windows\System32", "system_tree", "system"),
    (r"\\.\C:\Windows\System32", "system_tree", "system"),
    (r"C:\Windows.\System32", "system_tree", "system"),
    (r"C:\Windows \System32", "system_tree", "system"),
    (r"C:\Program Files.\Vendor", "app_tree", "apps"),
    # App data in the current home.
    (r"C:\Users\Ana\AppData\Roaming\Vendor", "home_library", None),
    (r"C:\Users\Ana\AppData\Local\Programs\Editor", "home_library", None),
    (r"C:\Users\Ana\AppData\Local\Microsoft\WindowsApps", "home_library", None),
    (r"C:\Users\Ana\AppData\LocalLow\Vendor", "home_library", None),
    (r"\\?\C:\Users\ANA\AppData\Local", "home_library", None),
    (r"C:\Users\Ana\AppData.\Local", "home_library", None),
    # Other people's homes and the template profile.
    (r"C:\Users\Bo\Documents", "other_home", None),
    (r"C:\Users\Default\Desktop", "private_system", None),
    (r"C:\Users\Public\AppData\Vendor", "private_system", None),
    # OS-private folders on any volume.
    (r"C:\Windows.old\Users\Ana\Documents", "private_system", None),
    (r"D:\Windows.old\Program Files", "private_system", None),
    (r"C:\Recovery\WindowsRE", "private_system", None),
    (r"D:\Recovery\x", "private_system", None),
    (r"C:\PerfLogs\Admin", "private_system", None),
    (r"D:\$Recycle.Bin\S-1-5-21\$R1.jpg", "private_system", None),
    (r"E:\System Volume Information\x", "private_system", None),
    (r"C:\$WINDOWS.~BT\Sources", "private_system", None),
    (r"C:\$GetCurrent\media", "private_system", None),
    (r"C:\Config.Msi\x", "private_system", None),
    (r"C:\pagefile.sys", "private_system", None),
    (r"C:\hiberfil.sys", "private_system", None),
    (r"D:\swapfile.sys", "private_system", None),
    # Second names for a volume and WSL: refused unless allowed.
    (r"\\?\Volume{3d1c9d35-0000-0000-0000-100000000000}\Users", "virtual_tree", None),
    (r"\\wsl$\Ubuntu\home\ana", "virtual_tree", None),
    (r"\\wsl.localhost\Ubuntu\home\ana", "virtual_tree", None),
    # Devices, pipes and the object namespace: the hard floor.
    (r"\\.\PhysicalDrive0", "device", None),
    (r"\\.\pipe\some-pipe", "device", None),
    (r"\\?\GLOBALROOT\Device\HarddiskVolumeShadowCopy1\Users\Ana", "device", None),
    # Names Windows can't hold as a folder, and the shared name rules.
    (r"C:\Users\Ana\Documents\notes.txt:hidden", "invalid_path", None),
    (r"C:\Windows::$INDEX_ALLOCATION", "invalid_path", None),
    (r"C:\Users\Ana\Code\.env", "path_rule", None),
    (r"C:\Users\Ana\Archive.noindex", "noindex", None),
]


@pytest.mark.parametrize(("path", "reason", "category"), WINDOWS_CASES)
def test_windows_location_rules(path, reason, category):
    assert _rules().name_reason(path) == reason
    for include in guards.INCLUDE_CATEGORIES:
        expected = None if include == category else reason
        assert _rules(include=[include]).name_reason(path) == expected, include
    # --include-system is the system category alone; apps stay out unless asked for.
    assert _rules(include_system=True).name_reason(path) == (None if category == "system" else reason)
    assert _rules(include_apps=True).name_reason(path) == (None if category == "apps" else reason)


@pytest.mark.parametrize("path", [
    "C:\\", "D:\\", r"C:\Users", r"c:\users", r"\\nas\photos", r"\\?\C:" + "\\", r"C:\Users.",
])
def test_windows_containers_are_never_roots(path):
    assert _rules().is_container(path)


@pytest.mark.parametrize("path", [r"C:\Users\Ana", r"C:\Users\Public", r"D:\Photos", r"\\nas\photos\2024"])
def test_windows_ordinary_folders_can_be_roots(path):
    assert not _rules().is_container(path)


def test_windows_rules_follow_relocated_folders():
    env = {"SystemDrive": "D:", "SystemRoot": r"D:\WINNT", "ProgramFiles": r"E:\Apps"}
    known = {"program_data": r"F:\ProgramData", "user_profiles": r"D:\Profiles", "public": r"D:\Profiles\Shared"}
    rules = _rules(env, known, home=r"D:\Profiles\ana")
    assert rules.name_reason(r"D:\WINNT\System32") == "system_tree"
    assert rules.name_reason(r"E:\Apps\Vendor") == "app_tree"
    assert rules.name_reason(r"F:\ProgramData\Vendor") == "system_tree"
    assert rules.name_reason(r"D:\Profiles\bo\Documents") == "other_home"
    assert rules.name_reason(r"D:\Profiles\Default\Desktop") == "private_system"
    assert rules.name_reason(r"D:\Profiles\Shared\Documents") is None
    assert rules.name_reason(r"D:\Profiles\ana\AppData\Roaming") == "home_library"
    assert rules.is_container(r"D:\Profiles")


def test_windows_known_folders_add_to_the_environment():
    # A process can change its own variables; the known-folder API still names the install.
    rules = _rules({"SystemDrive": "C:", "ProgramFiles": r"C:\Elsewhere"}, {"program_files": r"C:\Program Files"})
    assert rules.name_reason(r"C:\Program Files\Vendor") == "app_tree"
    assert rules.name_reason(r"C:\Elsewhere\Vendor") == "app_tree"


def test_windows_exclusions_win_over_everything_else():
    tables = guards.windows_tables(ENV, known_folders={})
    rules = guards.PathRules(
        tables, HOME, include_system=True,
        excluded_paths={tables.fold(r"C:\Users\Ana\Documents\index.db")},
        excluded_trees=(tables.fold(r"C:\Users\Ana\Documents\Scratch"), tables.fold(r"C:\Windows\Media")),
    )
    assert rules.name_reason(r"c:\users\ana\documents\INDEX.DB") == "excluded"
    assert rules.name_reason(r"C:\Users\Ana\Documents\Scratch\a.txt") == "excluded"
    assert rules.name_reason(r"C:\Windows\Media\chimes.wav") == "excluded"
    assert rules.name_reason(r"C:\Windows\Fonts") is None


# The POSIX tables must keep the macOS and Linux decisions as they were.
POSIX_CASES = [
    ("/Users/me/Documents", None),
    ("/System/Library/Fonts", "system_tree"),
    ("/usr/share/man", "system_tree"),
    ("/Users/me/Library/Mail", "home_library"),
    ("/Users/other/Documents", "other_home"),
    ("/Users/ME/Documents", "other_home"),  # Case-sensitive here, unlike Windows.
    ("/Users/Shared/Documents", "other_home"),
    ("/Applications/Photos.app", "app_tree"),
    ("/System/Volumes/Data/Users/me", "virtual_tree"),
    ("/dev/disk0", "device"),
    ("/.vol/16777220/2", "device"),
    ("/private/var/db/dslocal", "private_system"),
    ("/Volumes/USB/System Volume Information/x", "private_system"),
    ("/Volumes/USB/$RECYCLE.BIN/x", "private_system"),
    ("/Volumes/USB/Program Files/x", None),  # Windows volume names don't apply on POSIX.
    ("/Volumes/Backup/Backups.backupdb/Mac", "backup"),
]


@pytest.mark.parametrize(("path", "reason"), POSIX_CASES)
def test_posix_location_rules(path, reason):
    rules = guards.PathRules(guards.posix_tables(), PurePosixPath("/Users/me"))
    assert rules.name_reason(path) == reason


def test_posix_containers():
    rules = guards.PathRules(guards.posix_tables(), PurePosixPath("/Users/me"))
    assert all(rules.is_container(p) for p in ("/", "/Users", "/home", "/Volumes", "/private/var"))
    assert not rules.is_container("/Volumes/USB")


# Reparse points: links and junctions are refused; cloud placeholders follow the
# dataless rules instead, so a OneDrive folder that is on this PC can be indexed.
_DIR = stat.S_IFDIR | 0o755


@pytest.mark.parametrize(("tag", "link"), [
    (0xA000000C, True),  # IO_REPARSE_TAG_SYMLINK
    (0xA0000003, True),  # IO_REPARSE_TAG_MOUNT_POINT (junction)
    (0xA000001D, True),  # IO_REPARSE_TAG_LX_SYMLINK (WSL)
    (0x9000001A, False),  # IO_REPARSE_TAG_CLOUD (OneDrive and other sync clients)
    (0x9000601A, False),  # IO_REPARSE_TAG_CLOUD_6
    (0, True),  # Reparse point with no tag: treat as a link.
])
def test_reparse_points_that_name_another_path_are_links(tag, link):
    info = SimpleNamespace(st_mode=_DIR, st_file_attributes=0x400, st_reparse_tag=tag)
    assert _fsio._is_link_like(info) is link
    assert not _fsio._is_link_like(SimpleNamespace(st_mode=_DIR, st_file_attributes=0x10, st_reparse_tag=0))


def test_junction_entry_is_refused_as_a_symlink(tmp_path):
    parent = os.lstat(tmp_path)
    junction = SimpleNamespace(
        st_mode=_DIR, st_dev=parent.st_dev, st_ino=1, st_flags=0,
        st_file_attributes=0x10 | 0x400, st_reparse_tag=0xA0000003,
    )
    policy = guards.WatchEligibility(tmp_path, home=tmp_path)
    assert policy.check(tmp_path / "My Music", stat_result=junction, parent_stat=parent)[0] == "symlink"


# --- Windows only: the real system folders, junctions and spellings ---------------

windows_only = pytest.mark.skipif(sys.platform != "win32", reason="needs Windows")


def _check(path, **kwargs):
    return guards.WatchEligibility(path, **kwargs).check(path)[0]


@windows_only
def test_real_system_and_app_folders_follow_their_category():
    for name, reason, category in (
        ("SystemRoot", "system_tree", "system"),
        ("ProgramData", "system_tree", "system"),
        ("ProgramFiles", "app_tree", "apps"),
    ):
        path = os.environ[name]
        assert _check(path) == reason, path
        assert _check(path, include=(category,)) is None, path
        # --include-system / --include-apps each lift only their own category.
        assert _check(path, include_system=True) == (None if category == "system" else reason), path
        other = "apps" if category == "system" else "system"
        assert _check(path, include=(other,)) == reason, path
        assert _check(path, allow=(path,)) is None, path


@windows_only
def test_real_allow_and_deny_beat_the_built_in_rules():
    roaming = Path.home() / "AppData" / "Roaming"
    assert _check(roaming) == "home_library"
    assert _check(roaming, allow=(roaming,)) is None
    assert _check(roaming, allow=(roaming.parent,), deny=(roaming,)) == "denied"
    documents = Path.home() / "Documents"
    if documents.is_dir():
        assert _check(documents, deny=(documents,)) == "denied"


@windows_only
def test_real_system_folder_spellings_are_system_trees():
    import ctypes

    windows = os.environ["SystemRoot"]
    for path in ("\\\\?\\" + windows, windows + ".", windows + " ", windows.upper(), windows.replace("\\", "/")):
        assert _check(path) == "system_tree", path
    get_short = ctypes.WinDLL("kernel32").GetShortPathNameW
    get_short.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint32]
    buf = ctypes.create_unicode_buffer(260)
    program_files = os.environ["ProgramFiles"]
    if not get_short(program_files, buf, 260) or buf.value.lower() == program_files.lower():
        pytest.skip("8.3 short names are off on this volume")
    assert _check(buf.value) == "app_tree", buf.value  # C:\PROGRA~1


@windows_only
def test_real_app_data_and_containers_are_never_roots():
    home = Path.home()
    for path in (home / "AppData" / "Roaming", home / "AppData" / "Local" / "Programs"):
        assert _check(path, include=("system", "apps")) == "home_library", path
    assert _check(Path(home.anchor)) == "container_root"
    assert _check(home.parent) == "container_root"
    assert _check(home.parent / "Default", include_system=True) == "private_system"
    assert _check(home.parent / "someone-else-evsearch-test") == "other_home"


@windows_only
def test_real_public_documents_are_allowed():
    public = guards.known_folder_path(guards._KNOWN_FOLDERS["public"])
    if not public or not os.path.isdir(os.path.join(public, "Documents")):
        pytest.skip("no Public Documents folder")
    assert _check(os.path.join(public, "Documents")) is None


@windows_only
def test_real_legacy_junctions_are_refused_as_links():
    candidates = [Path.home() / name for name in ("Application Data", "My Documents", "Cookies", "Local Settings")]
    candidates.append(Path(os.environ.get("SystemDrive", "C:") + "\\Documents and Settings"))
    present = [path for path in candidates if os.path.lexists(path)]
    if not present:
        pytest.skip("no legacy junctions on this profile")
    for path in present:
        assert _check(path) == "symlink", path


@windows_only
def test_real_junction_inside_a_root_is_refused(tmp_path):
    import _winapi

    target = tmp_path / "target"
    target.mkdir()
    junction = tmp_path / "root" / "link"
    junction.parent.mkdir()
    _winapi.CreateJunction(str(target), str(junction))
    policy = guards.WatchEligibility(junction.parent)
    assert policy.check(junction)[0] == "symlink"
    parent = _fsio.lstat(junction.parent)
    assert policy.check(junction, stat_result=os.lstat(junction), parent_stat=parent)[0] == "symlink"
    assert policy.check(junction.parent)[0] is None


@windows_only
def test_real_device_paths_are_refused():
    assert _check("\\\\.\\PhysicalDrive0") == "device"
    assert _check("\\\\.\\PhysicalDrive0", allow=("\\\\.\\PhysicalDrive0",)) == "device"
    assert _check("\\\\wsl$\\Ubuntu\\home") == "virtual_tree"
