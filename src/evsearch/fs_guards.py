"""Filesystem safety checks and resource policy for the background indexer."""

from __future__ import annotations

import json
import logging
import ntpath
import os
import re
import stat
import sys
import tempfile
from collections.abc import Collection, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path, PurePath, PurePosixPath, PureWindowsPath
from unicodedata import normalize
from uuid import uuid4

from . import _fsio, _iwork
from .chunking_v2 import should_skip_path

PathLike = str | os.PathLike[str]
SF_DATALESS = 0x40000000
# Windows cloud-file placeholders (OneDrive, iCloud for Windows, Dropbox Smart Sync).
# Opening or reading one downloads it, so treat them like macOS dataless files.
_WIN_PLACEHOLDER_ATTRIBUTES = (
    0x00001000  # FILE_ATTRIBUTE_OFFLINE
    | 0x00040000  # FILE_ATTRIBUTE_RECALL_ON_OPEN
    | 0x00400000  # FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS
)
_CACHE_HEADER = b"Signature: 8a477f597d28d172789f06886806bc55"
_TS_OFFSETS = ((0, 188, 376), (4, 196, 388))
_TS_EXTENSIONS = frozenset({".ts", ".mts", ".m2ts"})
_MEDIA_EXTENSIONS = {
    "image": frozenset({".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".gif", ".heic", ".heif", ".avif"}),
    "audio": frozenset({".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus", ".aiff"}),
    "video": frozenset({".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}) | _TS_EXTENSIONS,
}
_MEDIA_MODALITY = {
    ext: modality for modality, extensions in _MEDIA_EXTENSIONS.items() for ext in extensions
}
_MACHINE_STEM = re.compile(
    r"(?:[0-9]+|[0-9a-f]{8,}|[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}"
    r"|(?:img|dsc|dscn|dji|pxl|vid|mvimg|mvi|gopr|gh|gpx)[_-]?[0-9]+(?:[_-][0-9]+)*)",
    re.IGNORECASE | re.ASCII,
)


def _stat_is_dataless(info: os.stat_result) -> bool:
    return bool(
        getattr(info, "st_flags", 0) & SF_DATALESS
        or getattr(info, "st_file_attributes", 0) & _WIN_PLACEHOLDER_ATTRIBUTES
    )


def is_dataless(path: PathLike) -> bool:
    """Check the entry itself for SF_DATALESS; propagate failed metadata lookups."""
    return _stat_is_dataless(os.lstat(path))


_default_is_dataless = is_dataless


def _entry_is_dataless(path: Path, info: os.stat_result) -> bool:
    # Reuse lstat in the ordinary case, while keeping the path-based policy hook
    # usable by injected probes (including synthetic placeholders in watch tests).
    return _stat_is_dataless(info) or (
        is_dataless is not _default_is_dataless and is_dataless(path)
    )


def _is_local_dir(path: PathLike) -> bool:
    info = os.lstat(path)
    return not _stat_is_dataless(info) and stat.S_ISDIR(info.st_mode)


def _read_local_prefix(path: PathLike, count: int) -> bytes:
    """Read a bounded prefix only from a regular, non-placeholder entry."""
    try:
        info = os.lstat(path)
        if _stat_is_dataless(info) or not stat.S_ISREG(info.st_mode):
            return b""
        with open(path, "rb", buffering=0) as file:
            return file.read(count)
    except OSError:
        return b""


def is_mpeg_ts(path: PathLike) -> bool:
    """Recognize three consecutive TS sync bytes in either supported layout."""
    return _is_ts_prefix(_read_local_prefix(path, _TS_OFFSETS[-1][-1] + 1))


def is_mpeg_ts_at(dir_fd: _fsio.DirRef, name: str, expected: os.stat_result) -> bool:
    """Sniff only the already-approved local file, relative to a verified directory."""
    fd = _fsio.open_at(dir_fd, name, os.O_RDONLY)
    try:
        actual = os.fstat(fd)
        if not stat.S_ISREG(actual.st_mode) or _stat_is_dataless(actual) or _identity(actual) != _identity(expected):
            raise OSError("File changed before transport-stream classification")
        return _is_ts_prefix(os.read(fd, _TS_OFFSETS[-1][-1] + 1))
    finally:
        os.close(fd)


def _identity(info: os.stat_result) -> tuple[int, ...]:
    """The fields that show a file is still the one that was approved.

    On Windows ``st_ctime`` is left out. A by-name stat there can read it from
    the parent directory's index, which NTFS updates lazily, while ``fstat``
    reads the file's own record, so the two can differ by a tick for a file
    nobody touched. It is not a sign of new content either: depending on the
    Python version it is the creation time or a change time that the
    modification time and size already cover.
    """
    if _fsio.IS_WINDOWS:
        return (info.st_dev, info.st_ino, info.st_mtime_ns, info.st_size)
    return (info.st_dev, info.st_ino, info.st_mtime_ns, info.st_ctime_ns, info.st_size)


def _is_ts_prefix(prefix: bytes) -> bool:
    return any(
        len(prefix) > offsets[-1] and all(prefix[offset] == 0x47 for offset in offsets)
        for offsets in _TS_OFFSETS
    )


def has_cachedir_tag(dir_path: PathLike) -> bool:
    """Return whether a local CACHEDIR.TAG starts with the exact spec signature."""
    directory = Path(dir_path)
    try:
        if not _is_local_dir(directory):
            return False
    except OSError:
        return False
    return _read_local_prefix(directory / "CACHEDIR.TAG", len(_CACHE_HEADER)) == _CACHE_HEADER


def is_noindex_dir(dir_path: PathLike) -> bool:
    """Recognize a local directory's .noindex suffix or marker without reading it."""
    directory = Path(dir_path)
    try:
        if not _is_local_dir(directory):
            return False
        return directory.name.endswith(".noindex") or stat.S_ISREG(
            os.lstat(directory / ".noindex").st_mode
        )
    except OSError:
        return False


_IGNORED_DIRS = frozenset({
    "venv", "node_modules", "__pycache__", "dist", "build", "target",
})  # Hidden directories are handled separately.
_PACKAGE_SUFFIXES = frozenset({
    ".app", ".bundle", ".framework", ".kext", ".pkg", ".xcodeproj", ".xcworkspace",
    ".photoslibrary", ".musiclibrary", ".tvlibrary", ".imovielibrary", ".fcpbundle",
    ".rtfd", ".pages", ".numbers", ".key", ".sparsebundle",
})
_BACKUP_NAMES = frozenset({
    "backups.backupdb", ".mobilebackups", ".timemachine", "com.apple.timemachine.localsnapshots",
})
# The OS itself (`system`) and installed software (`apps`, with app/framework
# bundles). Skipped by default; `--include system` / `--include apps` lift them.
_SYSTEM_TREES = tuple(PurePosixPath(path) for path in (
    "/system", "/library", "/bin", "/sbin", "/usr", "/etc", "/private/etc",
))
_APP_TREES = (PurePosixPath("/applications"),)
_SYSTEM_PACKAGE_SUFFIXES = frozenset({".app", ".bundle", ".framework", ".kext", ".pkg"})
# Network and firmlinked duplicate views, plus root-only system databases, swap
# and root's home. Only an --allow entry lifts these.
_VIRTUAL_TREES = tuple(PurePosixPath(path) for path in ("/network", "/net", "/system/volumes"))
_PRIVATE_SYSTEM_TREES = tuple(PurePosixPath(path) for path in (
    "/private/var/db", "/private/var/vm", "/private/var/root", "/var/db", "/var/root",
))
# Device and kernel trees: reads can block forever, and /.vol names every file
# again by id. Part of the hard floor that nothing lifts.
_DEVICE_TREES = tuple(PurePosixPath(path) for path in ("/dev", "/proc", "/sys", "/.vol"))
# Linux additions to the POSIX rules. The OS: boot files, libraries and the Nix
# store. Installed software: /opt and snaps. Root-only state, databases, caches,
# logs and runtime sockets, plus root's home: only an --allow entry lifts these.
# /run/media is where udisks mounts removable drives on many distributions, so a
# Watch root may sit there although the rest of /run is private.
_LINUX_SYSTEM_TREES = tuple(PurePosixPath(path) for path in (
    "/boot", "/lib", "/lib32", "/lib64", "/libx32", "/nix", "/gnu",
))
_LINUX_APP_TREES = tuple(PurePosixPath(path) for path in ("/opt", "/snap"))
_LINUX_PRIVATE_TREES = tuple(PurePosixPath(path) for path in (
    "/run", "/var/lib", "/var/cache", "/var/log", "/var/spool", "/var/snap", "/root",
))
_LINUX_OPEN_TREES = (PurePosixPath("/run/media"),)
_LINUX_VIRTUAL_TREES = (PurePosixPath("/afs"),)
_LINUX_CONTAINER_ROOTS = frozenset(map(PurePosixPath, ("/run", "/run/media", "/srv")))
# fsck's recovered fragments, at the root of every ext2/3/4 volume.
_LINUX_PRIVATE_NAMES = frozenset({"lost+found"})
INCLUDE_CATEGORIES = ("system", "apps")
# Reason codes each --include category lifts.
INCLUDE_REASONS = {"system": frozenset({"system_tree"}), "apps": frozenset({"app_tree", "system_package"})}
SYSTEM_SKIP_REASONS = frozenset({"system_tree", "app_tree", "system_package"})
# Never lifted, not even by --allow: Watch's own index and state (it would index its
# own writes), invalid names, device trees, links and junctions (loops), pipes and
# other special files (reads block), placeholders (reads download and can stall),
# and other volumes mounted inside a root (they can loop back to a parent).
HARD_FLOOR_REASONS = frozenset({
    "excluded", "invalid_path", "device", "symlink", "special", "dataless", "mount", "outside_root",
})
# Reasons that come from a rule about the location itself, so they hold for as long as the
# path and the settings do. Watch removes an already indexed file once one of these applies.
EXCLUSION_REASONS = frozenset({
    "excluded", "invalid_path", "device", "container_root", "denied", "symlink", "special",
    "backup", "virtual_tree", "private_system", "system_tree", "app_tree", "system_package",
    "home_library", "other_home", "package", "ignored_dir", "path_rule", "noindex", "marker", "cachedir",
})
# Reasons that only say the path can't be reached or checked right now: an error, a volume
# that isn't there, a cloud placeholder. They are never evidence that a file is excluded.
UNAVAILABLE_REASONS = frozenset({
    "unreadable", "missing", "mount", "dataless", "unverified_iwork", "not_directory", "outside_root",
})
_CONTAINER_ROOTS = frozenset(map(PurePosixPath, (
    "/", "/users", "/home", "/volumes", "/mnt", "/media", "/private", "/private/var", "/var",
)))
# Names that Windows puts on every NTFS volume, at any depth, and that never hold
# personal files: recycle bins, restore points, setup and upgrade staging, Office
# install caches, and the paging, hibernation and crash-dump files. Applied on every
# platform, so a Windows disk mounted on a Mac is treated the same way.
_WINDOWS_PRIVATE_NAMES = frozenset({
    "$recycle.bin", "system volume information", "$winreagent", "config.msi", "$sysreset",
    "$windows.~bt", "$windows.~ws", "$getcurrent", "msocache",
    "pagefile.sys", "hiberfil.sys", "swapfile.sys", "dumpstack.log", "dumpstack.log.tmp",
})
# Folders directly under any Windows volume root. The OS keeps old installs, the
# recovery image and performance logs there: never personal.
_WINDOWS_VOLUME_PRIVATE_NAMES = frozenset({"windows.old", "recovery", "perflogs"})
# A Windows install under any volume root (a second or older system).
_WINDOWS_VOLUME_SYSTEM_NAMES = frozenset({"windows"})
# Installed software under any volume root, so D:\Program Files counts like
# C:\Program Files. WindowsApps, WpSystem and XboxGames are where the Store and Xbox
# app install to when a second drive is chosen.
_WINDOWS_VOLUME_APP_NAMES = frozenset({
    "program files", "program files (x86)", "windowsapps", "wpsystem", "xboxgames",
})
# Installed software at any depth: every Steam library keeps its games in steamapps.
_WINDOWS_INSTALL_NAMES = frozenset({"steamapps"})
# Second names for a volume (\\?\Volume{...}) and WSL's Linux file systems, which
# hold a Linux system our Windows rules don't describe, behind a slow network file
# system. Only an --allow entry lifts these.
_WINDOWS_VIRTUAL_PREFIXES = ("\\\\?\\volume{", "\\\\wsl$\\", "\\\\wsl.localhost\\")
# Devices, pipes and the NT object namespace (\\.\PhysicalDrive0, \\.\pipe\x,
# \\?\GLOBALROOT\...): part of the hard floor. Prefixes are folded and checked after
# \\?\C:\ and \\?\UNC\ have been rewritten to their ordinary forms.
_WINDOWS_DEVICE_PREFIXES = ("\\\\.\\", "\\\\?\\")
# Known folders that system_tree and the user folders follow on Windows, read with
# SHGetKnownFolderPath so a relocated install is found even when the environment
# variables were changed for this process.
_KNOWN_FOLDERS = {
    "windows": "F38BF404-1D43-42F2-9305-67DE0B28FC23",
    "program_files": "905E63B6-C1BF-494E-B29C-65B732D3D21A",
    "program_files_x86": "7C5A40EF-A0FB-4BFC-874A-C0F2E0B9FA8E",
    "program_data": "62AB5D82-FDC1-4DC3-A9DD-070D1D495D97",
    "user_profiles": "0762D272-C50A-4BB0-A382-697DCD729B80",
    "public": "DFDF76A2-C82A-4D63-906A-5644AC457385",
}


def known_folder_path(guid: str) -> str | None:
    """Return a Windows known folder's path, or None off Windows or on failure."""
    if sys.platform != "win32":
        return None
    import ctypes
    from uuid import UUID

    try:
        shell32 = ctypes.WinDLL("shell32")
        ole32 = ctypes.WinDLL("ole32")
        shell32.SHGetKnownFolderPath.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.POINTER(ctypes.c_wchar_p),
        ]
        shell32.SHGetKnownFolderPath.restype = ctypes.c_long
        ole32.CoTaskMemFree.argtypes = [ctypes.c_void_p]
        guid_buf = (ctypes.c_ubyte * 16).from_buffer_copy(UUID(guid).bytes_le)
        out = ctypes.c_wchar_p()
        if shell32.SHGetKnownFolderPath(ctypes.byref(guid_buf), 0, None, ctypes.byref(out)) != 0:
            return None
        try:
            return out.value or None
        finally:
            ole32.CoTaskMemFree(ctypes.cast(out, ctypes.c_void_p))
    except (AttributeError, OSError, ValueError):
        return None


def _windows_known_folders() -> dict[str, str]:
    found = {key: known_folder_path(guid) for key, guid in _KNOWN_FOLDERS.items()}
    return {key: path for key, path in found.items() if path}


def windows_system_trees(
    env: dict[str, str] | None = None, known_folders: dict[str, str] | None = None,
) -> dict[str, tuple[str, ...]]:
    """Folded Windows paths for the OS install, private system data, containers and homes.

    Pure string work over ``ntpath`` so it can be tested on any platform. Paths come
    from both the environment and, on Windows, the known-folder API; either one is
    enough to mark a folder. Pass ``known_folders={}`` to use the environment alone.
    """
    env = dict(os.environ if env is None else env)
    known = dict(_windows_known_folders() if known_folders is None else known_folders)
    drive = (env.get("SystemDrive") or "C:").rstrip("\\/")

    def fold(*paths: str | None) -> tuple[str, ...]:
        out = []
        for path in paths:
            if path:
                out.append(_windows_fold(normalize("NFC", ntpath.normpath(path).casefold())))
        return tuple(dict.fromkeys(out))

    user_parents = fold(known.get("user_profiles"), drive + "\\Users")
    return {
        "system": fold(
            env.get("SystemRoot") or env.get("windir") or drive + "\\Windows", known.get("windows"),
            env.get("ProgramData") or drive + "\\ProgramData", known.get("program_data"),
        ),
        "apps": fold(
            env.get("ProgramFiles") or drive + "\\Program Files", known.get("program_files"),
            env.get("ProgramFiles(x86)") or drive + "\\Program Files (x86)", known.get("program_files_x86"),
            env.get("ProgramW6432"),
        ),
        "private": fold(
            drive + "\\Recovery", drive + "\\Windows.old", drive + "\\PerfLogs",
            *(ntpath.join(parent, "Default") for parent in user_parents),
            *(ntpath.join(parent, "Public", "AppData") for parent in user_parents),
        ),
        "containers": fold(drive + "\\", *user_parents),
        "user_parents": user_parents,
        "shared": fold(known.get("public"), *(ntpath.join(parent, "Public") for parent in user_parents)),
    }


def _windows_fold(text: str) -> str:
    """Rewrite a folded Windows path the way Win32 would read it.

    ``\\\\?\\C:\\x`` is ``C:\\x`` and ``\\\\?\\UNC\\host\\share`` is ``\\\\host\\share``.
    Win32 drops trailing dots and spaces from every name, so ``C:\\Windows.`` and
    ``C:\\Windows `` both open ``C:\\Windows``. Other device paths stay as they are.
    """
    text = text.replace("/", "\\")
    if text.startswith("\\\\?\\unc\\"):
        text = "\\\\" + text[len("\\\\?\\unc\\"):]
    elif text.startswith(("\\\\?\\", "\\\\.\\")) and text[5:6] == ":" and text[4:5].isalpha():
        text = text[4:]
    drive, rest = ntpath.splitdrive(text)
    if drive.startswith(("\\\\?\\", "\\\\.\\")):
        return text
    names = rest.split("\\")
    return drive + "\\".join(name if name in {".", ".."} else name.rstrip(" .") for name in names)


@dataclass(frozen=True)
class GuardTables:
    """Which folders Watch refuses on one platform: folded paths and names, no I/O.

    One table set is built per platform (``posix_tables()`` for macOS,
    ``linux_tables()``, ``windows_tables()``) and can be passed to ``WatchEligibility``
    or ``PathRules`` on any machine, so each platform's decisions are testable on
    the others.
    """

    flavour: type[PurePath]
    system_trees: tuple[PurePath, ...]  # system_tree, lifted by --include system
    app_trees: tuple[PurePath, ...]  # app_tree, lifted by --include apps
    virtual_trees: tuple[PurePath, ...]  # virtual_tree
    private_trees: tuple[PurePath, ...]  # private_system
    container_roots: frozenset[PurePath]  # container_root, never a Watch root
    user_parents: frozenset[PurePath]  # folders that hold user homes
    device_trees: tuple[PurePath, ...] = ()  # device: hard floor
    home_private: tuple[str, ...] = ("library",)  # home_library, under the current home
    shared_trees: tuple[PurePath, ...] = ()  # homes shared by every user (Windows Public)
    open_trees: tuple[PurePath, ...] = ()  # inside a private or system tree, but open (Linux /run/media)
    private_names: frozenset[str] = _WINDOWS_PRIVATE_NAMES  # private_system, any depth
    install_names: frozenset[str] = frozenset()  # app_tree, any depth
    volume_system_names: frozenset[str] = frozenset()  # system_tree, under a volume root
    volume_app_names: frozenset[str] = frozenset()  # app_tree, under a volume root
    volume_private_names: frozenset[str] = frozenset()  # private_system, under a volume root
    virtual_prefixes: tuple[str, ...] = ()  # virtual_tree, by folded prefix
    device_prefixes: tuple[str, ...] = ()  # device, by folded prefix (after virtual_prefixes)

    @property
    def windows(self) -> bool:
        return self.flavour is PureWindowsPath

    def fold(self, path: PathLike) -> PurePath:
        # Denials should not depend on a volume's case or Unicode normalization behavior.
        text = normalize("NFC", os.fspath(path).casefold())
        return self.flavour(_windows_fold(text) if self.windows else text)


def posix_tables() -> GuardTables:
    return GuardTables(
        flavour=PurePosixPath,
        system_trees=_SYSTEM_TREES,
        app_trees=_APP_TREES,
        virtual_trees=_VIRTUAL_TREES,
        private_trees=_PRIVATE_SYSTEM_TREES,
        container_roots=_CONTAINER_ROOTS,
        user_parents=frozenset(map(PurePosixPath, ("/users", "/home"))),
        device_trees=_DEVICE_TREES,
    )


def linux_tables() -> GuardTables:
    """The POSIX rules plus Linux's own system, app and runtime folders."""
    posix = posix_tables()
    return GuardTables(
        flavour=PurePosixPath,
        system_trees=posix.system_trees + _LINUX_SYSTEM_TREES,
        app_trees=posix.app_trees + _LINUX_APP_TREES,
        virtual_trees=posix.virtual_trees + _LINUX_VIRTUAL_TREES,
        private_trees=posix.private_trees + _LINUX_PRIVATE_TREES,
        container_roots=posix.container_roots | _LINUX_CONTAINER_ROOTS,
        user_parents=posix.user_parents,
        device_trees=posix.device_trees,
        # ~/snap holds each snap app's own data and settings, like ~/Library on macOS.
        home_private=posix.home_private + ("snap",),
        open_trees=_LINUX_OPEN_TREES,
        private_names=posix.private_names | _LINUX_PRIVATE_NAMES,
    )


def windows_tables(
    env: dict[str, str] | None = None, known_folders: dict[str, str] | None = None,
) -> GuardTables:
    trees = windows_system_trees(env, known_folders)
    flavour = PureWindowsPath
    return GuardTables(
        flavour=flavour,
        system_trees=tuple(map(flavour, trees["system"])),
        app_trees=tuple(map(flavour, trees["apps"])),
        virtual_trees=(),
        private_trees=tuple(map(flavour, trees["private"])),
        container_roots=frozenset(map(flavour, trees["containers"])),
        user_parents=frozenset(map(flavour, trees["user_parents"])),
        home_private=("appdata",),
        shared_trees=tuple(map(flavour, trees["shared"])),
        install_names=_WINDOWS_INSTALL_NAMES,
        volume_system_names=_WINDOWS_VOLUME_SYSTEM_NAMES,
        volume_app_names=_WINDOWS_VOLUME_APP_NAMES,
        volume_private_names=_WINDOWS_VOLUME_PRIVATE_NAMES,
        virtual_prefixes=_WINDOWS_VIRTUAL_PREFIXES,
        device_prefixes=_WINDOWS_DEVICE_PREFIXES,
    )


_platform_tables: GuardTables | None = None


def platform_tables() -> GuardTables:
    """The tables for this machine, built once."""
    global _platform_tables
    if _platform_tables is None:
        _platform_tables = (windows_tables() if sys.platform == "win32"
                            else linux_tables() if sys.platform.startswith("linux") else posix_tables())
    return _platform_tables


def categories_reached(folder: PathLike, tables: GuardTables | None = None) -> frozenset[str]:
    """The --include categories a chosen folder would run into: it is, holds or sits in
    a system tree or an app tree, or it is a whole drive. Path arithmetic only, no I/O.
    App bundles that turn up inside ordinary folders are not counted here; the run's
    ``discovery_skips`` report those (see ``left_out_counts``)."""
    tables = platform_tables() if tables is None else tables
    folded = tables.fold(folder)

    def touches(tree: PurePath) -> bool:
        return folded == tree or tree in folded.parents or folded in tree.parents

    reached = set()
    if any(touches(tree) for tree in tables.system_trees):
        reached.add("system")
    if any(touches(tree) for tree in tables.app_trees):
        reached.add("apps")
    if folded == tables.flavour(folded.anchor):
        if tables.volume_system_names:
            reached.add("system")
        if tables.volume_app_names or tables.install_names:
            reached.add("apps")
    return frozenset(reached)


def left_out_counts(skips: dict[str, int] | None) -> dict[str, int]:
    """How many entries a run skipped per --include category, from its ``discovery_skips``."""
    skips = skips or {}
    return {category: sum(int(skips.get(reason, 0)) for reason in reasons)
            for category, reasons in INCLUDE_REASONS.items()}


def normalize_include(
    include: Iterable[str] = (), *, include_system: bool = False, include_apps: bool = False,
) -> frozenset[str]:
    """Validate --include categories. ``include_system`` adds only ``system`` and
    ``include_apps`` only ``apps``: each switch means just its own category."""
    chosen = (frozenset(include) | (frozenset({"system"}) if include_system else frozenset())
              | (frozenset({"apps"}) if include_apps else frozenset()))
    unknown = chosen - frozenset(INCLUDE_CATEGORIES)
    if unknown:
        raise ValueError(f"unknown --include category: {', '.join(sorted(unknown))} "
                         f"(choose from {', '.join(INCLUDE_CATEGORIES)})")
    return chosen


@dataclass(frozen=True)
class Lift:
    """How much of the built-in rules an allow or deny entry lifts for one path.

    ``depth`` counts path parts: a built-in rule that matched at a folder this deep
    or shallower is lifted; one that matched deeper still applies.
    """

    depth: int = 0
    denied: bool = False
    passage: bool = False  # A folder on the way to an allowed path, opened for that path only.
    covered: bool = False  # The path is an allowed path or inside one.


class PathRules:
    """The I/O-free half of WatchEligibility: which locations are refused, and why.

    ``path`` and ``home`` are absolute paths in the tables' flavour (a real ``Path``
    on this machine, or a ``PureWindowsPath`` in a test on another one).

    Precedence, from strongest:

    1. The hard floor (``HARD_FLOOR_REASONS``) refuses whatever the lists say.
    2. ``allow`` and ``deny``: the entry that names the path or its closest folder
       wins; when an allow and a deny name the same path, deny wins. A folder on
       the way to an allowed path is opened just enough to reach it (a passage),
       even inside a denied folder; its other contents follow the usual rules.
    3. Built-in rules. An allow entry lifts every rule that matched the allowed
       path or a folder above it; rules that match something inside it (a hidden
       folder, a secret, a recycle bin, another home) still apply. ``include``
       lifts the system_tree and app_tree categories everywhere.
    """

    def __init__(
        self, tables: GuardTables, home: PathLike, *, include: Iterable[str] = (),
        include_system: bool = False, include_apps: bool = False,
        excluded_paths: Collection[PurePath] = frozenset(),
        excluded_trees: Collection[PurePath] = (), allow: Iterable[PurePath] = (),
        deny: Iterable[PurePath] = (),
    ) -> None:
        self.tables = tables
        self.include = normalize_include(include, include_system=include_system, include_apps=include_apps)
        self.home = tables.flavour(home)
        self._folded_home = tables.fold(home)
        self._home_private = tuple(self._folded_home / name for name in tables.home_private)
        anchor = tables.flavour(self._folded_home.anchor)
        self._user_parents = (tables.user_parents | {self._folded_home.parent}) - {anchor}
        self._excluded_paths = frozenset(excluded_paths)
        self._excluded_trees = tuple(excluded_trees)
        self._allow = tuple(dict.fromkeys(tables.fold(p) for p in allow))
        self._deny = tuple(dict.fromkeys(tables.fold(p) for p in deny))

    def is_excluded(self, folded: PurePath) -> bool:
        return folded in self._excluded_paths or any(folded.is_relative_to(p) for p in self._excluded_trees)

    def is_container(self, root: PathLike) -> bool:
        folded = self.tables.fold(root)
        return folded in self.tables.container_roots or (
            # Any bare drive or share root, such as D:\ or \\nas\share, is a container on Windows.
            bool(folded.drive) and folded == self.tables.flavour(folded.anchor)
        )

    def lift(self, path: PathLike) -> Lift:
        """Apply the allow and deny lists to one path (see the class docstring)."""
        folded = self.tables.fold(path)
        size = len(folded.parts)
        if any(entry != folded and entry.is_relative_to(folded) for entry in self._allow):
            return Lift(depth=size, passage=True)
        best: tuple[int, bool] | None = None  # (depth, is_deny); deny sorts after allow on a tie.
        for entries, is_deny in ((self._allow, False), (self._deny, True)):
            for entry in entries:
                if folded.is_relative_to(entry):
                    candidate = (len(entry.parts), is_deny)
                    best = candidate if best is None else max(best, candidate)
        if best is None:
            return Lift()
        depth, is_deny = best
        return Lift(denied=True) if is_deny else Lift(depth=depth, covered=True)

    def floor_reason(self, path: PathLike) -> str | None:
        """Hard-floor reasons that need no I/O."""
        tables = self.tables
        folded = tables.fold(path)
        text = os.fspath(folded)
        if tables.windows and ":" in text[len(folded.drive):]:
            return "invalid_path"  # A named stream (name:stream) is not a folder or file name.
        if self.is_excluded(folded):
            return "excluded"
        prefixed = text + ("\\" if tables.windows else "/")
        if any(folded.is_relative_to(p) for p in tables.device_trees) or (
            tables.device_prefixes and prefixed.startswith(tables.device_prefixes)
            and not prefixed.startswith(tables.virtual_prefixes or ("\0",))
        ):
            return "device"
        return None

    def _matches(self, path: PathLike, folded: PurePath) -> Iterator[tuple[str, int]]:
        """Every built-in location rule that refuses ``folded``, with the depth it matched at."""
        tables = self.tables
        parts = folded.parts
        size = len(parts)

        def deepest(test) -> int:
            return max((i + 1 for i, part in enumerate(parts) if test(part)), default=0)

        def trees(prefixes) -> int:
            return max((len(p.parts) for p in prefixes if folded.is_relative_to(p)), default=0)

        if depth := deepest(lambda part: part in _BACKUP_NAMES or part.startswith("com.apple.timemachine.")):
            yield "backup", depth
        text = os.fspath(folded) + "\\"
        if depth := trees(tables.virtual_trees) or (
            1 if tables.virtual_prefixes and text.startswith(tables.virtual_prefixes) else 0
        ):
            yield "virtual_tree", depth
        top = parts[1] if size > 1 and folded.drive else None
        opened = trees(tables.open_trees)

        def closed(prefixes) -> int:
            # A private or system tree at or above an open tree doesn't reach into it.
            depth = trees(prefixes)
            return depth if depth > opened else 0

        if depth := max(closed(tables.private_trees), deepest(lambda part: part in tables.private_names),
                        2 if top in tables.volume_private_names else 0):
            yield "private_system", depth
        if depth := max(closed(tables.system_trees), 2 if top in tables.volume_system_names else 0):
            yield "system_tree", depth
        if depth := max(trees(tables.app_trees), 2 if top in tables.volume_app_names else 0,
                        deepest(lambda part: part in tables.install_names)):
            yield "app_tree", depth
        if depth := trees(self._home_private):
            yield "home_library", depth
        if not self._inside_home(path, folded):
            parents = [p for p in self._user_parents if p in folded.parents]
            if parents and not any(folded.is_relative_to(p) for p in tables.shared_trees):
                yield "other_home", max(len(p.parts) for p in parents) + 1
        name = folded.name
        if name.endswith(".noindex"):
            yield "noindex", size
        if name == "cachedir.tag":
            yield "marker", size

    def _inside_home(self, path: PathLike, folded: PurePath) -> bool:
        # Windows names are case-insensitive and may be spelled \\?\C:\...; compare
        # folded forms there. Elsewhere a case variant of the home is another folder.
        if self.tables.windows:
            return folded.is_relative_to(self._folded_home)
        return self.tables.flavour(path).is_relative_to(self.home)

    def name_reason(
        self, path: PathLike, *, scope: str = "personal", allow_keynote_suffix: bool = False,
        lift: Lift | None = None,
    ) -> str | None:
        if reason := self.floor_reason(path):
            return reason
        lift = self.lift(path) if lift is None else lift
        if lift.denied:
            return "denied"
        folded = self.tables.fold(path)
        for reason, depth in self._matches(path, folded):
            if depth > lift.depth and not self.included(reason):
                return reason
        # Filename rules see only what lies below an allowed folder, so a pair such as
        # gen/schemas that the allow entry itself ends in is lifted with it.
        tail = folded.parts[max(lift.depth - 1, 0):] if lift.depth else folded.parts
        if len(folded.parts) > lift.depth and should_skip_path(
            PurePosixPath(*tail).as_posix() if lift.depth else folded.as_posix(),
            scope=scope, allow_keynote_suffix=allow_keynote_suffix,
        ):
            return "path_rule"
        return None

    def included(self, reason: str) -> bool:
        """Whether an --include category lifts this reason everywhere."""
        return any(reason in INCLUDE_REASONS[category] for category in self.include)

    def allow_notes(self) -> list[tuple[str, str]]:
        """Allow entries that the hard floor overrides, by name alone: (entry, reason)."""
        notes = []
        for entry in self._allow:
            if reason := self.floor_reason(entry):
                notes.append((os.fspath(entry), reason))
            elif any(p.is_relative_to(entry) for p in (*self._excluded_paths, *self._excluded_trees)):
                notes.append((os.fspath(entry), "contains_watch_state"))
        return notes


_log = logging.getLogger("evsearch.watch")
# Plain-language reasons for an --allow entry that the hard floor overrides.
ALLOW_NOTE_TEXT = {
    "excluded": "it is Watch's own index or state, and indexing it would index Watch's own writes",
    "contains_watch_state": "it holds Watch's own index or state, which stays skipped inside it",
    "invalid_path": "it is not a valid file or folder name",
    "device": "it is a device or kernel path, where reads can block forever",
    "symlink": "it is a link or junction, which Watch never follows (allow its target instead)",
    "special": "it is a pipe, socket or device file, where reads can block",
    "dataless": "it is a cloud placeholder; reading it would download it (keep it on this device first)",
    "mount": "it is on another volume mounted inside the root (add it as its own root instead)",
}


def _long_path_name(path: str) -> str:
    """Expand 8.3 short names (C:\\PROGRA~1) on Windows; the longest existing prefix only."""
    if sys.platform != "win32":  # pragma: no cover - Windows only
        return path
    import ctypes

    get_long = ctypes.WinDLL("kernel32").GetLongPathNameW
    get_long.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint32]
    get_long.restype = ctypes.c_uint32
    head, tail = path, ""
    while True:
        size = get_long(head, None, 0)
        if size:
            buf = ctypes.create_unicode_buffer(size)
            if get_long(head, buf, size):
                return ntpath.join(buf.value, tail) if tail else buf.value
        parent, name = ntpath.split(head)
        if not name or parent == head:
            return path
        head, tail = parent, ntpath.join(name, tail) if tail else name


def _watch_path(path: PathLike) -> Path:
    path = Path(path).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    if path.anchor == "//":
        path = Path("/", *path.parts[1:])
    # Built-in macOS aliases, not arbitrary symlinks. /var is also where macOS
    # gives us temporary directories. For other paths keep entry identity intact.
    if sys.platform == "darwin" and path.parts[:2] in {("/", "var"), ("/", "tmp"), ("/", "etc")}:
        path = Path("/private", *path.parts[1:])
    if sys.platform == "win32" and "~" in os.fspath(path):
        path = Path(_long_path_name(os.fspath(path)))
    return path


def _configured_exclusions(tables: GuardTables, paths: Iterable[PathLike]) -> frozenset[PurePath]:
    excluded: set[PurePath] = set()
    for name in paths:
        path = _watch_path(name)
        excluded.add(tables.fold(path))
        # A configured DB/state path may use an alias; deny the actual location as well.
        try:
            excluded.add(tables.fold(path.resolve()))
        except (OSError, RuntimeError):
            pass
    return frozenset(excluded)


class WatchEligibility:
    """Return a stable skip reason (or None) and available lstat metadata.

    Explicit roots are directories. They may select an ordinary mounted volume
    but do not override name rules, privacy markers, symlinks, system trees or
    other users' homes. Descendants must stay on the selected root's device.
    The bulk generated-media exception for explicit roots belongs to the walker,
    not this decision. Use ``root`` as the normalized path when walking.

    ``include`` lifts categories of built-in rules everywhere: ``system`` the OS
    itself (``system_tree``), ``apps`` installed software (``app_tree`` and the
    ``system_package`` bundles). ``include_system`` means ``system`` alone. ``allow`` and
    ``deny`` are the user's own path lists and beat every built-in rule; only the
    hard floor (``HARD_FLOOR_REASONS``) beats them. See ``PathRules`` for the
    precedence. ``excluded_paths``/``excluded_trees`` are Watch's own index and
    state, which are on the floor. The location rules come from ``tables`` (this
    platform's by default).
    """

    def __init__(
        self, root: PathLike, scope: str = "personal", excluded_paths: Iterable[PathLike] = (),
        excluded_trees: Iterable[PathLike] = (), *, home: PathLike | None = None,
        include_system: bool = False, include: Iterable[str] = (), allow: Iterable[PathLike] = (),
        deny: Iterable[PathLike] = (), tables: GuardTables | None = None,
    ) -> None:
        self.tables = platform_tables() if tables is None else tables
        self.root = _watch_path(root)
        self.scope = scope
        self.include = normalize_include(include, include_system=include_system)
        self.include_system = "system" in self.include
        self._home = _watch_path(Path.home() if home is None else home)
        self._excluded_paths = _configured_exclusions(self.tables, excluded_paths)
        self._excluded_trees = _configured_exclusions(self.tables, excluded_trees)
        self.rules = PathRules(
            self.tables, self._home, include=self.include,
            excluded_paths=self._excluded_paths, excluded_trees=self._excluded_trees,
            # Allow entries are taken literally: allowing a link must not allow where it points.
            # Deny entries also cover the resolved location, which only ever skips more.
            allow=[self.tables.fold(_watch_path(entry)) for entry in allow],
            deny=_configured_exclusions(self.tables, deny),
        )
        self._root_is_container = self.rules.is_container(self.root)
        self.allow_notes = self._allow_notes(allow)
        for entry, reason in self.allow_notes:
            _log.warning("--allow %s can't be honoured: %s", entry, ALLOW_NOTE_TEXT.get(reason, reason))

    def _allow_notes(self, allow: Iterable[PathLike]) -> list[tuple[str, str]]:
        """Allow entries for this root that the hard floor still refuses, as (entry, reason)."""
        allow = tuple(allow)
        if not allow:
            return []
        # Report each entry in the user's own spelling, not the folded form the rules compare.
        spelled = {os.fspath(self.tables.fold(_watch_path(entry))): os.fspath(_watch_path(entry)) for entry in allow}
        notes = [(spelled.get(entry, entry), reason) for entry, reason in self.rules.allow_notes()]
        named = {entry for entry, _ in notes}
        try:
            root_dev = os.lstat(self.root).st_dev
        except OSError:
            root_dev = None
        for entry in allow:
            path = _watch_path(entry)
            if os.fspath(path) in named or not path.is_relative_to(self.root):
                continue
            try:
                info = os.lstat(path)
            except OSError:
                continue
            reason = (
                "symlink" if _fsio._is_link_like(info) else "dataless" if _stat_is_dataless(info)
                else "special" if not (stat.S_ISDIR(info.st_mode) or stat.S_ISREG(info.st_mode))
                else "mount" if root_dev is not None and info.st_dev != root_dev else None
            )
            if reason:
                notes.append((os.fspath(path), reason))
        return notes

    def _is_excluded(self, folded: PurePath) -> bool:
        return self.rules.is_excluded(folded)

    def _name_reason(self, path: Path, *, allow_keynote_suffix: bool = False, lift: Lift | None = None) -> str | None:
        return self.rules.name_reason(
            path, scope=self.scope, allow_keynote_suffix=allow_keynote_suffix, lift=lift,
        )

    def _lifts_self(self, path: Path, lift: Lift) -> bool:
        # An allowed path, or a folder on the way to one, skips its own name rules and markers.
        return lift.depth >= len(self.tables.fold(path).parts)

    def _directory_reason(self, path: Path) -> str | None:
        suffix = path.suffix.lower()
        if suffix in _SYSTEM_PACKAGE_SUFFIXES:
            if not self.rules.included("system_package"):
                return "system_package"
        elif suffix in _PACKAGE_SUFFIXES:
            return "package"
        if path.name.startswith(".") or path.name.lower() in _IGNORED_DIRS:
            return "ignored_dir"
        if should_skip_path(path / "_", scope=self.scope):
            return "path_rule"
        return None

    def _marker_reason(self, directory: Path, info: os.stat_result) -> str | None:
        # Markers are checked only after the directory itself passes metadata rules.
        # Refuse to inspect a cache signature if it would cross a mount or cloud boundary.
        for name in (".noindex", "CACHEDIR.TAG"):
            marker = directory / name
            try:
                marker_info = marker.lstat()
            except FileNotFoundError:
                continue
            if not stat.S_ISREG(marker_info.st_mode):
                continue
            if name == ".noindex":
                return "noindex"
            if self._is_excluded(self.tables.fold(marker)):
                return "excluded"
            if marker_info.st_dev != info.st_dev:
                return "mount"
            if _entry_is_dataless(marker, marker_info):
                return "dataless"
            fd = _fsio.open_dir(directory)
            try:
                opened_dir = _fsio.fstat_dir(fd)
                if (opened_dir.st_dev, opened_dir.st_ino) != (info.st_dev, info.st_ino):
                    return "unreadable"
                if _stat_is_dataless(opened_dir):
                    return "dataless"
                with open(marker, "rb", buffering=0,
                          opener=lambda _, flags: _fsio.open_at(fd, name, flags)) as file:
                    opened_info = os.fstat(file.fileno())
                    if (not stat.S_ISREG(opened_info.st_mode) or (opened_info.st_dev, opened_info.st_ino)
                            != (marker_info.st_dev, marker_info.st_ino)):
                        return "unreadable"
                    if _stat_is_dataless(opened_info):
                        return "dataless"
                    if file.read(len(_CACHE_HEADER)) == _CACHE_HEADER:
                        return "cachedir"
            finally:
                _fsio.close_dir(fd)
        return None

    def check(
        self, path: PathLike, *, stat_result: os.stat_result | None = None,
        markers: bool = True, parent_stat: os.stat_result | None = None,
        probe_iwork: bool = False,
    ) -> tuple[str | None, os.stat_result | None]:
        """Check paths before sniffing, extracting or constructing derived index work.

        Without ``parent_stat``, check ancestors first; use this form for linked
        assets and other arbitrary paths. A walker may pass an immediate parent's
        approved metadata to avoid rechecking it and its ancestors. ``stat_result``
        must be entry metadata from lstat (or DirEntry.stat without following links).
        The returned stat is for the requested entry, not a blocked ancestor.
        Set ``markers=False`` only for entries of an already approved directory or
        for metadata-only probes. ``probe_iwork`` allows a bounded format check on
        a local regular iWork candidate after the filesystem and privacy guards.
        Never pass paths with unresolved ``..`` segments.
        """
        path = _watch_path(path)
        if ".." in path.parts or not path.is_relative_to(self.root):
            return "outside_root", None
        if "\0" in os.fspath(path):
            return "invalid_path", None
        # The hard floor comes first, so a device such as \\.\PhysicalDrive0 (which Windows
        # also parses as a bare drive root) is reported as a device, not a container.
        if reason := self.rules.floor_reason(path):
            return reason, None
        if self._root_is_container and not self.rules.lift(self.root).covered:
            return "container_root", None
        probe_iwork = probe_iwork and path != self.root and path.suffix.lower() in _iwork.EXTENSIONS
        if parent_stat is not None and path != self.root:
            return self._check_entry(
                path, stat_result, markers=markers, parent_stat=parent_stat, probe_iwork=probe_iwork,
            )
        if reason := self._name_reason(path, allow_keynote_suffix=probe_iwork):
            return reason, stat_result

        # Never resolve untrusted ancestors or stat a leaf through a denied directory.
        previous = None
        for current in (*reversed(path.parents), path):
            if current == Path(current.anchor):
                continue
            reason, info = self._check_entry(
                current, stat_result if current == path else None, markers=markers,
                parent_stat=previous if self.root in current.parents else None,
                require_directory=current != path or current == self.root,
                probe_iwork=probe_iwork and current == path,
            )
            if reason is not None:
                return reason, info if current == path else None
            previous = info
        return None, previous

    def _check_entry(
        self, path: Path, info: os.stat_result | None, *, markers: bool,
        parent_stat: os.stat_result | None, require_directory: bool = False, probe_iwork: bool = False,
    ) -> tuple[str | None, os.stat_result | None]:
        lift = self.rules.lift(path)
        if reason := self._name_reason(path, allow_keynote_suffix=probe_iwork, lift=lift):
            return reason, info
        try:
            if info is None:
                info = _fsio.lstat(path)
            mode = info.st_mode
            if _fsio._is_link_like(info):  # symlinks and Windows junctions
                return "symlink", info
            if _entry_is_dataless(path, info):
                return "dataless", info
            if parent_stat is not None and parent_stat.st_dev != info.st_dev:
                return "mount", info
            directory = stat.S_ISDIR(mode)
            if not directory:
                if require_directory:
                    return "not_directory", info
                if not stat.S_ISREG(mode):
                    return "special", info
                if probe_iwork and not (
                    sys.platform == "darwin" and _iwork.is_iwork_archive(path, info=info, parent_info=parent_stat)
                ):
                    return ("path_rule" if path.suffix.lower() == ".key" else "unverified_iwork"), info
                return None, info
            if self._lifts_self(path, lift):
                return None, info
            if reason := self._directory_reason(path):
                return reason, info
            return (self._marker_reason(path, info) if markers else None), info
        except FileNotFoundError:
            return "missing", info
        except OSError:
            return "unreadable", info


def media_dataset_signal(name: str, *, transport_stream: bool = False) -> tuple[str, bool] | None:
    """Return (modality, machine-named) without filesystem access.

    Ambiguous .ts/.mts/.m2ts names only count if the caller has already recognized
    a transport stream, *after* checking eligibility. Count only eligible files.
    """
    stem, extension = os.path.splitext(name)
    extension = extension.lower()
    modality = _MEDIA_MODALITY.get(extension)
    if modality is None or (extension in _TS_EXTENSIONS and not transport_stream):
        return None
    return modality, _MACHINE_STEM.fullmatch(stem) is not None


class MediaDatasetTally:
    """Bounded counts for direct files of one directory, filled by the main walker."""

    def __init__(self) -> None:
        self._totals = dict.fromkeys(_MEDIA_EXTENSIONS, 0)
        self._generated = self._totals.copy()

    def add(self, name: str, *, transport_stream: bool = False) -> None:
        if signal := media_dataset_signal(name, transport_stream=transport_stream):
            modality, generated = signal
            self._totals[modality] += 1
            self._generated[modality] += generated

    def is_dataset(self, min_files: int = 300, min_ratio: float = 0.70) -> bool:
        return any(total and total >= min_files and self._generated[key] / total >= min_ratio
                   for key, total in self._totals.items())


def is_machine_generated_media_dataset(
    dir_path: PathLike, min_files: int = 300, min_ratio: float = 0.70,
) -> bool:
    """Check direct regular files for a large same-modality machine-named group.

    Numeric IDs, hex IDs, UUIDs and common camera filename patterns count as
    machine-generated. Callers should not apply this opt-out to explicit scan roots.
    """
    directory = Path(os.path.abspath(dir_path))
    if directory.parent == directory:
        return False
    tally = MediaDatasetTally()
    try:
        if not _is_local_dir(directory):
            return False
        with os.scandir(directory) as entries:
            for entry in entries:
                extension = os.path.splitext(entry.name)[1].lower()
                if extension not in _MEDIA_MODALITY:
                    continue
                transport_stream = extension in _TS_EXTENSIONS
                if transport_stream:
                    if not is_mpeg_ts(entry.path):
                        continue
                elif not entry.is_file(follow_symlinks=False):
                    continue
                tally.add(entry.name, transport_stream=transport_stream)
    except OSError:
        return False
    return tally.is_dataset(min_files, min_ratio)


def _canonical_entry_path(path: PathLike) -> str:
    """Resolve parent aliases (e.g. /tmp) but retain leaf symlink identity."""
    parent, leaf = os.path.split(os.path.abspath(path))
    return os.path.join(os.path.realpath(parent), leaf)


@dataclass(frozen=True)
class _Extraction:
    """Snapshot of a file version (mtime in nanoseconds) and the owning session."""

    path: str
    mtime: int
    size: int
    session_id: str

    @classmethod
    def from_record(cls, record: object) -> _Extraction:
        if not isinstance(record, dict) or record.keys() != {"path", "mtime", "size", "session_id"}:
            raise ValueError("invalid extraction record fields")
        path, mtime, size, session_id = (record[k] for k in ("path", "mtime", "size", "session_id"))
        if (not isinstance(path, str) or not os.path.isabs(path) or "\0" in path
                or type(mtime) is not int or type(size) is not int or size < 0
                or not isinstance(session_id, str)):
            raise ValueError("invalid extraction record values")
        # Normalize legacy entries written before parent aliases were canonicalized.
        return cls(_canonical_entry_path(path), mtime, size, session_id)

    @classmethod
    def snapshot(cls, path: str, session_id: str) -> _Extraction:
        info = os.lstat(path)
        return cls(path, info.st_mtime_ns, info.st_size, session_id)


class ExtractionQuarantine:
    """Persist slow extractions and quarantined versions under a local state directory.

    The caller marks extractions after 10 seconds, finishes successful work, and
    quarantines timed-out work after 45 seconds. Use a fresh session ID on restart
    and supply any other live IDs to recovery. State updates use a POSIX lock and
    per-journal atomic replacement; no input file is opened to obtain its version.
    """

    def __init__(self, state_dir: PathLike, session_id: str | None = None) -> None:
        """Use a stable journal directory and a caller-supplied or fresh session ID."""
        self.session_id = uuid4().hex if session_id is None else session_id
        self._state_dir = Path(os.path.abspath(state_dir))
        self._state_dir.mkdir(parents=True, exist_ok=True)
        self._extracting = self._state_dir / "extracting.json"
        self._quarantine = self._state_dir / "quarantine.json"

    @contextmanager
    def _locked(self) -> Iterator[None]:
        # flock on macOS/Linux, LockFileEx on Windows; the other helpers are portable.
        with (self._state_dir / ".extraction.lock").open("a+b") as lock:
            _fsio.lock_exclusive(lock, blocking=True)
            yield  # Closing the descriptor releases the lock, including on error.

    @staticmethod
    def _read(journal: Path) -> list[_Extraction]:
        try:
            with journal.open(encoding="utf-8") as file:
                records = json.load(file)
            if not isinstance(records, list):
                raise ValueError("expected a list of extraction records")
            return [_Extraction.from_record(record) for record in records]
        except FileNotFoundError:
            return []
        except (TypeError, ValueError, RecursionError):
            # ValueError includes JSONDecodeError and invalid UTF-8. We hold the
            # journal lock; link/unlink also protects existing backups from clobbering.
            base = journal.with_name(f"{journal.name}.corrupt")
            backup = base
            while True:
                try:
                    os.link(journal, backup, follow_symlinks=False)
                    break
                except FileExistsError:
                    backup = base.with_name(f"{base.name}.{uuid4().hex}")
            journal.unlink()
            return []

    @staticmethod
    def _write(journal: Path, records: list[_Extraction]) -> None:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=journal.parent, suffix=".tmp", delete=False,
        ) as file:
            temp_path = Path(file.name)
            try:
                json.dump([asdict(record) for record in records], file)
                file.flush()
                os.fsync(file.fileno())
                file.close()
                os.replace(temp_path, journal)
            finally:
                temp_path.unlink(missing_ok=True)

    def _journal_quarantine(self, records: list[_Extraction]) -> None:
        existing = self._read(self._quarantine)
        merged = list(dict.fromkeys([*existing, *records]))
        if merged != existing:
            self._write(self._quarantine, merged)

    def mark_started(self, path: PathLike) -> None:
        """Record the file's current version as in flight for this session."""
        key = _canonical_entry_path(path)
        with self._locked():
            records = self._read(self._extracting)
            retained = [r for r in records if (r.path, r.session_id) != (key, self.session_id)]
            retained.append(_Extraction.snapshot(key, self.session_id))
            if retained != records:
                self._write(self._extracting, retained)

    def mark_finished(self, path: PathLike) -> None:
        """Remove the in-flight entry for this path and session, if present."""
        key = _canonical_entry_path(path)
        with self._locked():
            records = self._read(self._extracting)
            retained = [r for r in records if (r.path, r.session_id) != (key, self.session_id)]
            if retained != records:
                self._write(self._extracting, retained)

    def recover_stale_sessions(self, active_session_ids: Collection[str] = ()) -> int:
        """Quarantine in-flight entries outside this session or the supplied live set."""
        live = {self.session_id, *active_session_ids}
        with self._locked():
            records = self._read(self._extracting)
            stale = [r for r in records if r.session_id not in live]
            if stale:
                # Write quarantine first: an interruption can leave duplicate state,
                # but must not lose a poison-file record. Recovery is idempotent.
                self._journal_quarantine(stale)
                self._write(self._extracting, [r for r in records if r.session_id in live])
            return len(stale)

    def quarantine_file(self, path: PathLike) -> None:
        """Quarantine the started version or, if unjournaled, the current version."""
        key = _canonical_entry_path(path)
        with self._locked():
            records = self._read(self._extracting)
            started = [r for r in records if (r.path, r.session_id) == (key, self.session_id)]
            self._journal_quarantine(started or [_Extraction.snapshot(key, self.session_id)])
            if started:
                self._write(self._extracting, [r for r in records if r not in started])

    def is_quarantined(self, path: PathLike, *, case_alias: os.stat_result | None = None) -> bool:
        """Check this version, optionally recognizing a synthesized case-insensitive name."""
        key = _canonical_entry_path(path)
        with self._locked():
            records = self._read(self._quarantine)
            if case_alias is not None:
                for record in records:
                    if record.path == key or record.path.casefold() != key.casefold():
                        continue
                    if (record.mtime, record.size) != (case_alias.st_mtime_ns, case_alias.st_size):
                        continue
                    try:
                        alias = Path(record.path).lstat()
                    except FileNotFoundError:
                        continue  # Distinct spelling on a case-sensitive filesystem.
                    except OSError:
                        return True  # An unverified alias of a quarantined version is unsafe.
                    if (alias.st_dev, alias.st_ino) == (case_alias.st_dev, case_alias.st_ino):
                        return True
            if not any(r.path == key for r in records):
                return False
            try:
                current = _Extraction.snapshot(key, self.session_id)
            except (FileNotFoundError, NotADirectoryError):
                current = None
            matches = [r for r in records if r.path == key and current is not None
                       and (r.mtime, r.size) == (current.mtime, current.size)]
            retained = [r for r in records if r.path != key] + matches
            if len(retained) != len(records):
                self._write(self._quarantine, retained)
            return bool(matches)


class ThermalState(StrEnum):
    """Thermal states emitted by the macOS helper (Windows always reports nominal)."""

    NOMINAL = "nominal"
    FAIR = "fair"
    SERIOUS = "serious"
    CRITICAL = "critical"


@dataclass(frozen=True)
class ThrottleDecision:
    """Hold heavy work; a CPU-only hold can be retried without bypassing safety."""

    hold: bool
    micro_sleep: bool
    cpu_only_hold: bool = False


def evaluate_throttle(
    low_power: bool,
    thermal_state: ThermalState | str,
    on_battery: bool,
    allow_on_battery: bool = False,
    non_self_cpu_load: float | None = None,
    num_cores: int = 8,
    hid_idle_seconds: float | None = None,
) -> ThrottleDecision:
    """Evaluate safety, recent non-self CPU usage (a fraction in [0, 1]), and HID idle."""
    thermal_state = ThermalState(str(thermal_state).strip().lstrip(".").lower())
    safety_hold = (
        low_power
        or thermal_state in (ThermalState.SERIOUS, ThermalState.CRITICAL)
        or (on_battery and not allow_on_battery)
    )
    cpu_limit = min(0.9, 0.5 + 0.05 * max(1, num_cores))
    cpu_only_hold = (
        not safety_hold and non_self_cpu_load is not None and cpu_limit <= non_self_cpu_load <= 1.0
    )
    return ThrottleDecision(
        hold=safety_hold or cpu_only_hold,
        micro_sleep=hid_idle_seconds is not None and hid_idle_seconds < 5.0,
        cpu_only_hold=cpu_only_hold,
    )


def compute_mlx_memory_caps(
    resident_weights_bytes: int, working_floor_bytes: int, headroom_bytes: int,
) -> tuple[int, int]:
    """Return (memory limit, cache limit) in bytes without touching MLX."""
    if resident_weights_bytes < 0:
        raise ValueError("resident_weights_bytes must be non-negative")
    memory_limit = max(resident_weights_bytes, resident_weights_bytes + working_floor_bytes + headroom_bytes)
    cache_limit = max(headroom_bytes // 2, 256 * 1024 * 1024)
    return memory_limit, cache_limit
