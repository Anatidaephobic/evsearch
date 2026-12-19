"""Small portability layer for the few POSIX-only file APIs Watch relies on.

macOS and Linux keep the original behaviour: directory descriptors opened with
``O_DIRECTORY | O_NOFOLLOW``, ``openat``-style child opens, and ``flock``.
Windows has none of these in Python's ``os`` module, so a directory reference
there is the absolute path string. Every caller already re-checks identity
(``st_dev``/``st_ino`` and stamps) after opening, which is what makes the
path-based fallback acceptable; reparse points (symlinks and junctions) are
refused before any open.
"""

from __future__ import annotations

import errno
import os
import stat
import time
import sys
from contextlib import contextmanager
from pathlib import Path
from collections.abc import Iterator
from typing import BinaryIO, Union

IS_WINDOWS = sys.platform == "win32"
DirRef = Union[int, str]

_FILE_ATTRIBUTE_REPARSE_POINT = 0x400
# Reparse tags with this bit are "name surrogates": they point at another name,
# like symlinks, junctions (mount points) and WSL symlinks. Cloud-file placeholders
# (OneDrive, Dropbox, iCloud) are reparse points too, but they are the file itself.
_REPARSE_TAG_NAME_SURROGATE = 0x20000000
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_O_NONBLOCK = getattr(os, "O_NONBLOCK", 0)
_O_DIRECTORY = getattr(os, "O_DIRECTORY", 0)
_O_BINARY = getattr(os, "O_BINARY", 0)
_O_NOINHERIT = getattr(os, "O_NOINHERIT", 0)


def _is_link_like(info: os.stat_result) -> bool:
    """Symlinks, junctions and other name-surrogate reparse points.

    Cloud placeholders are not links; the dataless rules decide those. A reparse
    point whose tag is unknown is treated as a link.
    """
    if stat.S_ISLNK(info.st_mode):
        return True
    if not getattr(info, "st_file_attributes", 0) & _FILE_ATTRIBUTE_REPARSE_POINT:
        return False
    tag = getattr(info, "st_reparse_tag", 0)
    return not tag or bool(tag & _REPARSE_TAG_NAME_SURROGATE)


_STAT_EXTRA_FIELDS = (
    "st_atime", "st_mtime", "st_ctime", "st_atime_ns", "st_mtime_ns", "st_ctime_ns",
    "st_blksize", "st_blocks", "st_rdev", "st_flags", "st_gen", "st_birthtime", "st_birthtime_ns",
    "st_file_attributes", "st_reparse_tag", "st_fstype", "st_rsize", "st_creator", "st_type",
)


def _with_times(info: os.stat_result, mtime_ns: int, ctime_ns: int) -> os.stat_result:
    """Copy a stat result with its modification and change times replaced."""
    fields = list(info[:10])
    fields[8], fields[9] = mtime_ns // 1_000_000_000, ctime_ns // 1_000_000_000
    extra = {name: getattr(info, name) for name in _STAT_EXTRA_FIELDS if hasattr(info, name)}
    extra.update(st_mtime=mtime_ns / 1e9, st_mtime_ns=mtime_ns, st_ctime=ctime_ns / 1e9, st_ctime_ns=ctime_ns)
    return os.stat_result(fields, extra)


def lstat(path: os.PathLike[str] | str) -> os.stat_result:
    """``os.lstat``, but with live directory times on Windows.

    A by-name stat of a directory on Windows can return the copy of its
    timestamps kept in the parent's index, which NTFS updates lazily, so a new
    entry may not change ``st_mtime``. Directory checkpoints depend on that, so
    read LastWriteTime and ChangeTime from an open handle instead; ``st_ctime``
    is then the real change time, not the creation time.
    """
    info = path.lstat() if isinstance(path, Path) else os.lstat(path)
    if not isinstance(info, os.stat_result):
        return info  # A stand-in from a caller (tests); leave it as given.
    if IS_WINDOWS and stat.S_ISDIR(info.st_mode) and not _is_link_like(info):
        try:
            mtime_ns, ctime_ns = _settled_times_ns(os.fspath(path))
        except OSError:
            return info
        return _with_times(info, mtime_ns, ctime_ns)
    return info


# NTFS stamps times from the system tick (about 15.6 ms), so a second change
# inside the tick of the first leaves LastWriteTime and ChangeTime as they were.
# A checkpoint taken just after a change could then miss the next one. Like
# git's "racily clean" rule, only hand out times that are older than a couple of
# ticks: wait out the rest, then read them again.
_RACY_WINDOW_NS = 50_000_000
_RACY_TRIES = 5


def _settled_times_ns(path: str) -> tuple[int, int]:
    times = _handle_times_ns(path)
    for _ in range(_RACY_TRIES):
        age = time.time_ns() - max(times)
        if age >= _RACY_WINDOW_NS or age < -1_000_000_000:
            break  # Settled, or set into the future by hand: not a fresh change.
        time.sleep((_RACY_WINDOW_NS - max(age, 0)) / 1e9)
        times = _handle_times_ns(path)
    return times


def _checked_dir(path: str) -> os.stat_result:
    info = lstat(path)
    if _is_link_like(info):
        raise OSError(errno.ELOOP, "Refusing to follow a link or junction", path)
    if not stat.S_ISDIR(info.st_mode):
        raise NotADirectoryError(errno.ENOTDIR, "Not a directory", path)
    return info


def open_dir(path: os.PathLike[str] | str) -> DirRef:
    """Open a directory without following a final link."""
    if IS_WINDOWS:
        absolute = os.path.abspath(os.fspath(path))
        _checked_dir(absolute)
        return absolute
    return os.open(path, os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW)


def close_dir(ref: DirRef) -> None:
    if isinstance(ref, int):
        os.close(ref)


def fstat_dir(ref: DirRef) -> os.stat_result:
    if isinstance(ref, int):
        return os.fstat(ref)
    return _checked_dir(ref)


@contextmanager
def opened_dir(path: os.PathLike[str] | str) -> Iterator[DirRef]:
    ref = open_dir(path)
    try:
        yield ref
    finally:
        close_dir(ref)


def open_at(ref: DirRef, name: str, flags: int = os.O_RDONLY) -> int:
    """Open ``name`` inside an opened directory without following a final link."""
    if isinstance(ref, int):
        return os.open(name, flags | _O_NOFOLLOW | _O_NONBLOCK, dir_fd=ref)
    full = os.path.join(ref, name)
    if _is_link_like(os.lstat(full)):
        raise OSError(errno.ELOOP, "Refusing to follow a link or junction", full)
    return os.open(full, flags | _O_BINARY | _O_NOINHERIT)


def stat_at(ref: DirRef, name: str) -> os.stat_result:
    if isinstance(ref, int):
        return os.stat(name, dir_fd=ref, follow_symlinks=False)
    return os.lstat(os.path.join(ref, name))


def open_lock_file(path: os.PathLike[str] | str, *, create: bool) -> int:
    """Open a lock rendezvous file without following links."""
    flags = os.O_RDWR | _O_NONBLOCK | _O_NOFOLLOW | _O_BINARY | _O_NOINHERIT | (os.O_CREAT if create else 0)
    if IS_WINDOWS:
        try:
            if _is_link_like(os.lstat(path)):
                raise OSError(errno.ELOOP, "Refusing to follow a link or junction", os.fspath(path))
        except FileNotFoundError:
            if not create:
                raise
    return os.open(path, flags, 0o600)


def owned_by_current_user(info: os.stat_result) -> bool:
    """POSIX ownership check; Windows temp dirs are already per-user."""
    getuid = getattr(os, "getuid", None)
    return True if getuid is None else info.st_uid == getuid()


def user_tag() -> str:
    """A stable per-user suffix for files in a shared temporary directory."""
    getuid = getattr(os, "getuid", None)
    if getuid is not None:
        return str(getuid())
    name = os.environ.get("USERNAME") or os.environ.get("USER") or "user"
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name)


# --- advisory locks -------------------------------------------------------

if IS_WINDOWS:
    import ctypes
    import msvcrt
    from ctypes import wintypes

    _LOCKFILE_FAIL_IMMEDIATELY = 0x1
    _LOCKFILE_EXCLUSIVE_LOCK = 0x2
    _ERROR_LOCK_VIOLATION = 33
    _ERROR_IO_PENDING = 997

    class _OVERLAPPED(ctypes.Structure):
        _fields_ = [("Internal", ctypes.c_void_p), ("InternalHigh", ctypes.c_void_p),
                    ("Offset", wintypes.DWORD), ("OffsetHigh", wintypes.DWORD), ("hEvent", wintypes.HANDLE)]

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _LockFileEx = _kernel32.LockFileEx
    _LockFileEx.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD,
                            wintypes.DWORD, ctypes.POINTER(_OVERLAPPED)]
    _LockFileEx.restype = wintypes.BOOL
    _UnlockFileEx = _kernel32.UnlockFileEx
    _UnlockFileEx.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD,
                              ctypes.POINTER(_OVERLAPPED)]
    _UnlockFileEx.restype = wintypes.BOOL

    _FILE_READ_ATTRIBUTES = 0x80
    _FILE_SHARE_ALL = 0x7
    _OPEN_EXISTING = 3
    _FILE_FLAG_BACKUP_SEMANTICS = 0x02000000
    _FILE_FLAG_OPEN_REPARSE_POINT = 0x00200000
    _FILE_BASIC_INFO_CLASS = 0
    _INVALID_HANDLE = ctypes.c_void_p(-1).value
    _FILETIME_UNIX_EPOCH = 116444736000000000

    class _FILE_BASIC_INFO(ctypes.Structure):
        _fields_ = [("CreationTime", ctypes.c_int64), ("LastAccessTime", ctypes.c_int64),
                    ("LastWriteTime", ctypes.c_int64), ("ChangeTime", ctypes.c_int64),
                    ("FileAttributes", wintypes.DWORD)]

    _CreateFileW = _kernel32.CreateFileW
    _CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                             wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    _CreateFileW.restype = ctypes.c_void_p
    _GetFileInformationByHandleEx = _kernel32.GetFileInformationByHandleEx
    _GetFileInformationByHandleEx.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    _GetFileInformationByHandleEx.restype = wintypes.BOOL
    _CloseHandle = _kernel32.CloseHandle
    _CloseHandle.argtypes = [ctypes.c_void_p]
    _CloseHandle.restype = wintypes.BOOL

    def _handle_times_ns(path: str) -> tuple[int, int]:
        handle = _CreateFileW(
            path, _FILE_READ_ATTRIBUTES, _FILE_SHARE_ALL, None, _OPEN_EXISTING,
            _FILE_FLAG_BACKUP_SEMANTICS | _FILE_FLAG_OPEN_REPARSE_POINT, None,
        )
        if handle is None or handle == _INVALID_HANDLE:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            info = _FILE_BASIC_INFO()
            if not _GetFileInformationByHandleEx(handle, _FILE_BASIC_INFO_CLASS, ctypes.byref(info),
                                                 ctypes.sizeof(info)):
                raise ctypes.WinError(ctypes.get_last_error())
            return ((info.LastWriteTime - _FILETIME_UNIX_EPOCH) * 100,
                    (info.ChangeTime - _FILETIME_UNIX_EPOCH) * 100)
        finally:
            _CloseHandle(handle)

    def _handle(fd: int) -> int:
        return msvcrt.get_osfhandle(fd)

    def _lock(fd: int, *, exclusive: bool, blocking: bool) -> None:
        flags = (_LOCKFILE_EXCLUSIVE_LOCK if exclusive else 0) | (0 if blocking else _LOCKFILE_FAIL_IMMEDIATELY)
        overlapped = _OVERLAPPED()
        # Lock one byte far beyond any data, so readers of the file are unaffected.
        if not _LockFileEx(_handle(fd), flags, 0, 1, 0, ctypes.byref(overlapped)):
            code = ctypes.get_last_error()
            if code in (_ERROR_LOCK_VIOLATION, _ERROR_IO_PENDING):
                raise BlockingIOError(errno.EAGAIN, "Lock is held by another process")
            raise ctypes.WinError(code)

    def _unlock(fd: int) -> None:
        overlapped = _OVERLAPPED()
        if not _UnlockFileEx(_handle(fd), 0, 1, 0, ctypes.byref(overlapped)):
            raise ctypes.WinError(ctypes.get_last_error())
else:
    import fcntl

    def _handle_times_ns(path: str) -> tuple[int, int]:
        raise OSError(errno.ENOTSUP, "Handle times are only read on Windows", path)

    def _lock(fd: int, *, exclusive: bool, blocking: bool) -> None:
        fcntl.flock(fd, (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | (0 if blocking else fcntl.LOCK_NB))

    def _unlock(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_UN)


def _fileno(target: int | BinaryIO) -> int:
    return target if isinstance(target, int) else target.fileno()


def lock_shared(target: int | BinaryIO, *, blocking: bool = False) -> None:
    """Take a shared lock; raise ``BlockingIOError`` if non-blocking and held."""
    _lock(_fileno(target), exclusive=False, blocking=blocking)


def lock_exclusive(target: int | BinaryIO, *, blocking: bool = False) -> None:
    """Take an exclusive lock; raise ``BlockingIOError`` if non-blocking and held."""
    _lock(_fileno(target), exclusive=True, blocking=blocking)


def unlock(target: int | BinaryIO) -> None:
    _unlock(_fileno(target))
