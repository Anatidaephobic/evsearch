"""Allow, deny and --include precedence, on both platforms' tables and on a real folder.

The rule, in order:
1. The hard floor (Watch's own state, device paths, links, pipes, cloud
   placeholders, other mounts, invalid names) always wins.
2. The most specific --allow/--deny entry that covers the path decides; when an
   allow and a deny name the same path, deny wins. Folders on the way down to an
   allowed path are opened so it can be reached, but are not indexed themselves.
3. Built-in rules, which --include and allow entries lift.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import pytest

from evsearch import fs_guards as guards

WIN_HOME = r"C:\Users\Ana"
WIN_ENV = {
    "SystemRoot": r"C:\Windows",
    "ProgramData": r"C:\ProgramData",
    "ProgramFiles": r"C:\Program Files",
    "ProgramFiles(x86)": r"C:\Program Files (x86)",
    "PUBLIC": r"C:\Users\Public",
}
POSIX_HOME = "/Users/ana"


def _win(**kwargs) -> guards.PathRules:
    return guards.PathRules(guards.windows_tables(WIN_ENV, known_folders={}), WIN_HOME, **kwargs)


def _posix(**kwargs) -> guards.PathRules:
    return guards.PathRules(guards.posix_tables(), POSIX_HOME, **kwargs)


def _w(*parts: str) -> guards.PureWindowsPath:
    return guards.PureWindowsPath(*parts)


def _p(*parts: str) -> guards.PurePosixPath:
    return guards.PurePosixPath(*parts)


# --- Precedence on the Windows table -----------------------------------------------

def test_windows_allow_lifts_a_built_in_rule_and_its_parents():
    roaming = _w(WIN_HOME, "AppData", "Roaming")
    zotero = roaming / "Zotero"
    rules = _win(allow=[zotero])
    assert _win().name_reason(zotero / "notes.md") == "home_library"
    assert rules.name_reason(zotero / "notes.md") is None
    # AppData and Roaming are opened to reach Zotero, but nothing else in them is indexed.
    assert rules.lift(roaming).passage and not rules.lift(roaming).covered
    assert rules.name_reason(roaming) is None
    assert rules.name_reason(roaming / "Other" / "x.md") == "home_library"
    assert rules.name_reason(roaming / "stray.md") == "home_library"


def test_windows_rules_inside_an_allowed_folder_still_apply():
    appdata = _w(WIN_HOME, "AppData")
    rules = _win(allow=[appdata])
    assert rules.name_reason(appdata / "Roaming" / "notes.md") is None
    assert rules.name_reason(appdata / "Roaming" / "id_rsa") == "path_rule"
    assert rules.name_reason(appdata / "Local" / "$Recycle.Bin" / "x.md") == "private_system"
    assert rules.name_reason(appdata / "Local" / "Archive.noindex") == "noindex"


def test_windows_allow_on_a_secret_file_lifts_it():
    secret = _w(WIN_HOME, ".ssh", "config.txt")
    env_file = _w(WIN_HOME, "project", ".env")
    assert _win().name_reason(env_file) == "path_rule"
    assert _win(allow=[env_file]).name_reason(env_file) is None
    assert _win(allow=[secret]).name_reason(secret) is None


def test_windows_most_specific_entry_wins():
    data = _w(r"D:\Data")
    rules = _win(allow=[data, data / "Raw" / "Keep"], deny=[data / "Raw"])
    assert rules.name_reason(data / "report.md") is None
    assert rules.name_reason(data / "Raw" / "dump.csv") == "denied"
    assert rules.name_reason(data / "Raw" / "Keep" / "notes.md") is None
    # Raw itself is denied, but it is opened to reach Keep.
    assert rules.lift(data / "Raw").passage
    assert rules.name_reason(data / "Raw" / "Other" / "x.md") == "denied"


def test_windows_tie_goes_to_deny_and_case_or_spelling_does_not_matter():
    rules = _win(allow=[r"D:\Data\Shared"], deny=[r"d:\data\SHARED"])
    assert rules.name_reason(r"D:\Data\Shared\a.md") == "denied"
    rules = _win(deny=[r"\\?\D:\Data\Shared"])
    assert rules.name_reason(r"d:\data\shared. \a.md") == "denied"


def test_windows_deny_beats_a_folder_that_is_otherwise_fine():
    docs = _w(WIN_HOME, "Documents")
    rules = _win(deny=[docs / "Taxes"])
    assert rules.name_reason(docs / "Taxes" / "2025.pdf") == "denied"
    assert rules.name_reason(docs / "Letters" / "a.md") is None


def test_windows_include_categories_and_allow_lift_their_own_rules():
    program_files = _w(r"C:\Program Files\Vendor\docs\manual.md")
    windows = _w(r"C:\Windows\Help\readme.txt")
    assert _win().name_reason(program_files) == "app_tree"
    assert _win(include=["apps"]).name_reason(program_files) is None
    assert _win(include=["apps"]).name_reason(windows) == "system_tree"
    assert _win(include=["system"]).name_reason(windows) is None
    # System files and apps are separate switches: system never brings in Program Files.
    assert _win(include_system=True).name_reason(program_files) == "app_tree"
    assert _win(include_system=True).name_reason(windows) is None
    assert _win(allow=[r"C:\Program Files\Vendor"]).name_reason(program_files) is None
    # A deny still beats --include.
    assert _win(include=["apps"], deny=[r"C:\Program Files"]).name_reason(program_files) == "denied"


def test_windows_hard_floor_is_never_lifted():
    state = _w(WIN_HOME, ".evsearch")
    rules = _win(allow=[state, r"\\.\PhysicalDrive0", r"C:\notes.md:secret"], excluded_trees=[state.__class__(
        os.fspath(guards.windows_tables(WIN_ENV, known_folders={}).fold(state)))])
    assert rules.name_reason(state / "journal.db") == "excluded"
    assert rules.name_reason(r"\\.\PhysicalDrive0") == "device"
    assert rules.name_reason(r"\\.\pipe\some-pipe") == "device"
    assert rules.name_reason(r"C:\notes.md:secret") == "invalid_path"
    notes = dict(rules.allow_notes())
    assert set(notes.values()) == {"excluded", "device", "invalid_path"}


def test_windows_allow_above_watch_state_is_noted_but_still_skips_the_state():
    tables = guards.windows_tables(WIN_ENV, known_folders={})
    state = tables.fold(_w(WIN_HOME, ".evsearch"))
    rules = _win(allow=[WIN_HOME], excluded_trees=[state])
    assert ("c:\\users\\ana", "contains_watch_state") in rules.allow_notes()
    assert rules.name_reason(_w(WIN_HOME, ".evsearch", "x.db")) == "excluded"


def test_windows_allow_on_another_home_and_a_relocated_app_drive():
    other = _w(r"C:\Users\Bo\Documents\a.md")
    assert _win().name_reason(other) == "other_home"
    assert _win(allow=[r"C:\Users\Bo\Documents"]).name_reason(other) is None
    steam = _w(r"E:\Games\steamapps\common\Game\readme.txt")
    assert _win().name_reason(steam) == "app_tree"
    assert _win(allow=[r"E:\Games\steamapps\common\Game"]).name_reason(steam) is None


# --- Precedence on the Mac/Linux table ---------------------------------------------

def test_posix_allow_lifts_library_and_its_parents():
    library = _p(POSIX_HOME, "Library")
    obsidian = library / "Mobile Documents" / "iCloud~md~obsidian"
    rules = _posix(allow=[obsidian])
    assert _posix().name_reason(obsidian / "note.md") == "home_library"
    assert rules.name_reason(obsidian / "note.md") is None
    assert rules.lift(library).passage
    assert rules.name_reason(library / "Caches" / "x.md") == "home_library"


def test_posix_most_specific_entry_wins_and_tie_goes_to_deny():
    projects = _p(POSIX_HOME, "Projects")
    rules = _posix(allow=[projects / "Client" / "notes"], deny=[projects / "Client"])
    assert rules.name_reason(projects / "Client" / "contract.pdf") == "denied"
    assert rules.name_reason(projects / "Client" / "notes" / "a.md") is None
    rules = _posix(allow=[projects], deny=[projects])
    assert rules.name_reason(projects / "a.md") == "denied"


def test_posix_include_categories_are_separate():
    app = _p("/Applications/Photos.app/Contents/Resources/help.md")
    usr = _p("/usr/share/doc/readme.txt")
    assert _posix().name_reason(app) == "app_tree"
    assert _posix(include=["apps"]).name_reason(app) is None
    assert _posix(include=["apps"]).name_reason(usr) == "system_tree"
    assert _posix(include=["system"]).name_reason(usr) is None
    assert _posix(include=["system"]).name_reason(app) == "app_tree"


def test_posix_hard_floor_is_never_lifted():
    rules = _posix(allow=["/dev", "/proc/self"])
    assert rules.name_reason("/dev/disk0") == "device"
    assert rules.name_reason("/proc/self/status") == "device"
    assert {reason for _, reason in rules.allow_notes()} == {"device"}


def test_allow_on_gen_schemas_lifts_the_pair_it_ends_in():
    schemas = _p(POSIX_HOME, "api", "gen", "schemas")
    assert _posix().name_reason(schemas / "user.json") == "path_rule"
    assert _posix(allow=[schemas]).name_reason(schemas / "user.json") is None
    assert _posix(allow=[schemas.parent]).name_reason(schemas / "user.json") == "path_rule"


def test_unknown_include_category_is_refused():
    with pytest.raises(ValueError):
        guards.normalize_include(["everything"])
    assert guards.normalize_include([], include_system=True) == {"system"}
    assert guards.normalize_include([], include_apps=True) == {"apps"}
    assert guards.normalize_include([], include_system=True, include_apps=True) == {"system", "apps"}


# --- A real folder on this machine --------------------------------------------------

@pytest.fixture
def tree(tmp_path):
    root = tmp_path / "root"
    for folder in (".hidden", "node_modules", "drafts/keep", "Marked", "Tool.app/Contents"):
        (root / folder).mkdir(parents=True)
    (root / "Marked" / ".noindex").write_text("")
    for name in (".hidden/a.md", "node_modules/b.md", "drafts/c.md", "drafts/keep/d.md",
                 "Marked/e.md", "Tool.app/Contents/f.md", "g.md"):
        (root / name).write_text("text")
    return root


def _check(root, path, **kwargs):
    return guards.WatchEligibility(root, home=root.parent, **kwargs).check(path)[0]


def test_real_allow_lifts_hidden_ignored_and_marked_folders(tree):
    assert _check(tree, tree / ".hidden") == "ignored_dir"
    assert _check(tree, tree / ".hidden", allow=[tree / ".hidden"]) is None
    assert _check(tree, tree / ".hidden" / "a.md", allow=[tree / ".hidden"]) is None
    assert _check(tree, tree / "node_modules", allow=[tree / "node_modules"]) is None
    assert _check(tree, tree / "Marked") == "noindex"
    assert _check(tree, tree / "Marked", allow=[tree / "Marked"]) is None


def test_real_deny_with_an_allowed_folder_inside(tree):
    rules = dict(allow=[tree / "drafts" / "keep"], deny=[tree / "drafts"])
    assert _check(tree, tree / "drafts", **rules) is None  # opened to reach keep
    assert _check(tree, tree / "drafts" / "c.md", **rules) == "denied"
    assert _check(tree, tree / "drafts" / "keep" / "d.md", **rules) is None
    assert _check(tree, tree / "g.md", deny=[tree]) == "denied"


def test_real_app_bundle_needs_apps_not_system(tree):
    bundle = tree / "Tool.app"
    assert _check(tree, bundle) == "system_package"
    assert _check(tree, bundle, include=["system"]) == "system_package"
    assert _check(tree, bundle, include=["apps"]) is None
    assert _check(tree, bundle, allow=[bundle]) is None


def test_real_allowed_symlink_is_still_refused_with_a_note(tree, caplog):
    link = tree / "link"
    link.symlink_to(tree / "drafts")
    with caplog.at_level(logging.WARNING, logger="evsearch.watch"):
        policy = guards.WatchEligibility(tree, home=tree.parent, allow=[link])
    assert policy.check(link)[0] == "symlink"
    assert (os.fspath(link), "symlink") in policy.allow_notes
    assert "can't be honoured" in caplog.text or "symlink" in caplog.text


def test_real_allow_on_watch_state_still_skips_it(tree):
    state = tree / "state"
    state.mkdir()
    (state / "journal.json").write_text("{}")
    policy = guards.WatchEligibility(tree, "personal", (), (state,), home=tree.parent, allow=[state])
    assert policy.check(state / "journal.json")[0] == "excluded"
    assert [reason for _, reason in policy.allow_notes] == ["excluded"]


def test_real_allowed_container_root_can_be_watched(tmp_path):
    root = Path("/")
    assert guards.WatchEligibility(root, home=tmp_path).check(root)[0] == "container_root"
    assert guards.WatchEligibility(root, home=tmp_path, allow=[root]).check(root)[0] is None
    # Allowing something inside it is not enough to index the whole container.
    assert guards.WatchEligibility(root, home=tmp_path, allow=[tmp_path]).check(root)[0] == "container_root"


def test_real_allowed_link_does_not_allow_its_target(tree):
    link = tree / "link"
    link.symlink_to(tree / ".hidden")
    policy = guards.WatchEligibility(tree, home=tree.parent, allow=[link])
    assert policy.check(tree / ".hidden")[0] == "ignored_dir"
    denied = guards.WatchEligibility(tree, home=tree.parent, deny=[link])
    assert denied.check(tree / ".hidden" / "a.md")[0] == "denied"  # a deny follows the link


def test_real_hard_floor_comes_before_the_container_check(tmp_path):
    # On Windows \\.\PhysicalDrive0 parses as a bare drive root; the floor must answer first.
    root = Path("/")
    policy = guards.WatchEligibility(root, "personal", (), (root,), home=tmp_path)
    assert policy.check(root)[0] == "excluded"
    rules = guards.PathRules(guards.windows_tables({}, known_folders={}), r"C:\Users\Ana")
    assert rules.is_container(r"\\.\PhysicalDrive0")
    assert rules.floor_reason(r"\\.\PhysicalDrive0") == "device"
    assert rules.floor_reason(r"\\wsl$\Ubuntu\home") is None
    assert rules.name_reason(r"\\wsl$\Ubuntu\home") == "virtual_tree"
    assert not rules.is_container(r"\\wsl$\Ubuntu\home")


def test_categories_reached_by_a_chosen_folder():
    mac, linux, win = guards.posix_tables(), guards.linux_tables(), guards.windows_tables(
        {"SystemRoot": r"C:\Windows", "ProgramData": r"C:\ProgramData", "ProgramFiles": r"C:\Program Files",
         "ProgramFiles(x86)": r"C:\Program Files (x86)"}, known_folders={})
    assert guards.categories_reached("/", mac) == {"system", "apps"}
    assert guards.categories_reached("/Applications", mac) == {"apps"}
    assert guards.categories_reached("/Applications/Xcode.app/Contents", mac) == {"apps"}
    assert guards.categories_reached("/System/Library", mac) == {"system"}
    assert guards.categories_reached("/Users/me/Documents", mac) == set()
    assert guards.categories_reached("/", linux) == {"system", "apps"}
    assert guards.categories_reached("/opt", linux) == {"apps"}
    assert guards.categories_reached("/home/me/Pictures", linux) == set()
    assert guards.categories_reached("C:\\", win) == {"system", "apps"}
    assert guards.categories_reached("D:\\", win) == {"system", "apps"}
    assert guards.categories_reached(r"C:\Program Files\Vendor", win) == {"apps"}
    assert guards.categories_reached(r"C:\Users\Ana\Documents", win) == set()


def test_left_out_counts_group_skips_by_switch():
    skips = {"system_tree": 4, "app_tree": 2, "system_package": 3, "hidden": 9}
    assert guards.left_out_counts(skips) == {"system": 4, "apps": 5}
    assert guards.left_out_counts(None) == {"system": 0, "apps": 0}
