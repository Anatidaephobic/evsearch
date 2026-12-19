"""Fixed-size, reopenable directory pages for local Watch roots.

Directory offsets are opaque filesystem cookies, not byte offsets. Never use a
cookie to infer deletion. Replay and validate a page before trusting a saved
position, and recheck the directory version around every batch.
"""

from __future__ import annotations

import ctypes as ct
import errno
import hashlib
import os
import struct
import sys
from dataclasses import dataclass
from functools import lru_cache
from itertools import islice
from pathlib import Path

from . import _fsio
from ._watch_reconcile import directory_stamp
from .fs_guards import _stat_is_dataless

_PAGE_BYTES = 4096
_DARWIN = struct.Struct("=QQHHB")
_LINUX = struct.Struct("=QqHB")
# Windows has no seekable directory cookie in Python. NTFS and ReFS list a
# directory in a stable B-tree order, so a page is an ordinal range of names
# plus a digest that a replay must reproduce. Re-listing the prefix costs
# O(start) per page; the larger page keeps that cheap for ordinary folders.
_ORDINAL_PAGE_NAMES = 256
_WINDOWS_LOCAL_FILESYSTEMS = frozenset({"NTFS", "REFS"})


class ChangedDirectory(Exception):
    """A saved position no longer describes the directory."""


@dataclass(frozen=True)
class DirPage:
    names: list[str]
    start: int
    next: int
    eof: bool
    digest: str

    @property
    def proof(self) -> list:
        return [self.start, self.next, self.eof, self.digest]


class _DarwinStatFS(ct.Structure):
    # Darwin 64-bit sys/mount.h, only the fields needed for local APFS gating.
    _fields_ = [("_before_flags", ct.c_ubyte * 64), ("flags", ct.c_uint32),
                ("subtype", ct.c_uint32), ("type_name", ct.c_char * 16),
                ("_remaining", ct.c_ubyte * 2080)]


@lru_cache(maxsize=1)
def _api():
    libc = ct.CDLL(None, use_errno=True)
    if sys.platform == "darwin" and ct.sizeof(ct.c_long) == 8:
        read = getattr(libc, "__getdirentries64", None)
        if read is not None:
            read.argtypes = [ct.c_int, ct.c_void_p, ct.c_size_t, ct.POINTER(ct.c_int64)]
            read.restype = ct.c_ssize_t
            statfs = libc.fstatfs
            statfs.argtypes = [ct.c_int, ct.POINTER(_DarwinStatFS)]
            statfs.restype = ct.c_int
            return read, statfs, _DARWIN
    if sys.platform.startswith("linux"):
        read = getattr(libc, "getdents64", None)
        if read is not None:
            read.argtypes = [ct.c_int, ct.c_void_p, ct.c_size_t]
            read.restype = ct.c_ssize_t
            return read, None, _LINUX
    raise OSError(errno.ENOTSUP, "No resumable directory backend")


def _linux_at_end(fd: int, read, end: int) -> bool:
    """Whether a getdents64 position is the end of the listing, without consuming entries.

    Darwin reports end-of-directory with the page, but getdents64 only says so
    with an empty read. A one-byte buffer fits no record, so the kernel returns 0
    at the end and EINVAL ("buffer too small") otherwise, and every filesystem
    leaves the position where it was. Seek back to ``end`` all the same.
    """
    probe = ct.create_string_buffer(1)
    length = read(fd, probe, 1)
    code = ct.get_errno() if length < 0 else 0
    if os.lseek(fd, end, os.SEEK_SET) != end:
        raise ChangedDirectory
    if length == 0:
        return True
    if length < 0 and code != errno.EINVAL:
        raise OSError(code, os.strerror(code))
    return False


# Remote and userspace filesystems (statfs f_type): their listings and reads can
# stall on the network, and FUSE mounts (sshfs, rclone, gvfs, cloud drives) may
# download a file on read, like a dataless file on macOS. Resumable Watch is for
# local disks, as on macOS (local APFS) and Windows (fixed NTFS/ReFS).
LINUX_REMOTE_FILESYSTEMS = {
    0x6969: "nfs",
    0x517B: "smb",
    0xFF534D42: "cifs",
    0xFE534D42: "smb2",
    0x65735546: "fuse",
    0x01021997: "9p",
    0x00C36400: "ceph",
    0x73757245: "coda",
    0x5346414F: "afs",
    0x6B414653: "kafs",
    0x0BD00BD0: "lustre",
    0x20030528: "orangefs",
    0x47504653: "gpfs",
    0x0187: "autofs",
}


def _linux_statfs_type(fd: int) -> int:
    libc = ct.CDLL(None, use_errno=True)
    buf = ct.create_string_buffer(256)  # struct statfs is 120 bytes on 64-bit Linux.
    if libc.fstatfs(fd, buf) < 0:
        code = ct.get_errno()
        raise OSError(code, os.strerror(code))
    # f_type is the first field, a signed long (__fsword_t); magic numbers are unsigned.
    return ct.c_long.from_buffer(buf).value & (1 << (8 * ct.sizeof(ct.c_long))) - 1


def linux_require_local_filesystem(fd: int, fs_type=None) -> None:
    """Refuse network and FUSE filesystems with ENOTSUP, like the macOS and Windows gates."""
    kind = LINUX_REMOTE_FILESYSTEMS.get(_linux_statfs_type(fd) if fs_type is None else fs_type)
    if kind is not None:
        raise OSError(errno.ENOTSUP, f"Resumable Watch requires a local filesystem on Linux, not {kind}")


def _page(fd: int, start: int) -> DirPage:
    read, statfs, header = _api()
    buf = ct.create_string_buffer(_PAGE_BYTES)
    if os.lseek(fd, start, os.SEEK_SET) != start:
        raise ChangedDirectory
    if statfs is not None:
        base = ct.c_int64()
        length = read(fd, buf, len(buf), ct.byref(base))
        eof_bit = bool(struct.unpack_from("=I", buf, len(buf) - 4)[0] & 1)
        if length >= 0 and base.value != start:
            raise ChangedDirectory
    else:
        length = read(fd, buf, len(buf))
        eof_bit = False
    if length < 0:
        code = ct.get_errno()
        raise OSError(code, os.strerror(code))
    end = os.lseek(fd, 0, os.SEEK_CUR)
    if statfs is None and length > 0:
        eof_bit = _linux_at_end(fd, read, end)
    eof = length == 0 or eof_bit
    if length > len(buf) - (4 if statfs is not None else 0) or (not eof and end == start):
        raise ChangedDirectory
    names = []
    digest = hashlib.blake2b(digest_size=16)
    pos = 0
    while pos < length:
        if length - pos < header.size + 1:
            raise ChangedDirectory
        ino, _, reclen, *_ = header.unpack_from(buf, pos)
        if reclen < header.size + 1 or pos + reclen > length:
            raise ChangedDirectory
        record = buf[pos + header.size:pos + reclen]
        name, sep, _ = record.partition(b"\0")
        if not name or not sep or b"/" in name:
            raise ChangedDirectory
        digest.update(struct.pack("=Q", ino))
        digest.update(name + b"\0")
        if ino and name not in (b".", b".."):
            names.append(os.fsdecode(name))
        pos += reclen
    return DirPage(names, start, end, eof, digest.hexdigest())


def _windows_require_local_volume(path: Path) -> None:
    """Refuse network, removable and FAT volumes, matching the macOS local-APFS gate."""
    from ctypes import wintypes

    kernel32 = ct.WinDLL("kernel32", use_last_error=True)
    root = ct.create_unicode_buffer(1024)
    if not kernel32.GetVolumePathNameW(wintypes.LPCWSTR(os.fspath(path)), root, len(root)):
        raise ct.WinError(ct.get_last_error())
    if kernel32.GetDriveTypeW(root) != 3:  # DRIVE_FIXED
        raise OSError(errno.ENOTSUP, "Resumable Watch requires a local fixed disk on Windows")
    fs_name = ct.create_unicode_buffer(64)
    if not kernel32.GetVolumeInformationW(root, None, 0, None, None, None, fs_name, len(fs_name)):
        raise ct.WinError(ct.get_last_error())
    if fs_name.value.upper() not in _WINDOWS_LOCAL_FILESYSTEMS:
        raise OSError(errno.ENOTSUP, "Resumable Watch requires NTFS or ReFS on Windows")


def _ordinal_page(path: Path, start: int, max_names: int = _ORDINAL_PAGE_NAMES) -> DirPage:
    with os.scandir(path) as entries:
        names = [entry.name for entry in islice(entries, start, start + max_names + 1)]
    eof = len(names) <= max_names
    names = names[:max_names]
    digest = hashlib.blake2b(digest_size=16)
    for name in names:
        digest.update(name.encode("utf-8", "surrogatepass") + b"\0")
    return DirPage(names, start, start + len(names), eof, digest.hexdigest())


def read_ordinal_page(
    path: Path, stamp: list[int], start: int, proof: list | None, *,
    check_volume=_windows_require_local_volume, max_names: int = _ORDINAL_PAGE_NAMES,
) -> DirPage:
    """Resumable paging by ordinal, for filesystems with a stable listing order."""
    st = _fsio.fstat_dir(_fsio.open_dir(path)) if _fsio.IS_WINDOWS else path.lstat()
    if directory_stamp(st) != stamp or _stat_is_dataless(st):
        raise ChangedDirectory
    check_volume(path)
    if proof is not None:
        prior = _ordinal_page(path, proof[0], max_names)
        if prior.proof[2:] != proof[2:]:
            raise ChangedDirectory
        if start == proof[0]:
            page = prior
        elif start == proof[1] and not prior.eof:
            page = _ordinal_page(path, prior.next, max_names)
        else:
            raise ChangedDirectory
    else:
        page = _ordinal_page(path, start, max_names)
    if directory_stamp(_fsio.lstat(path)) != stamp:
        raise ChangedDirectory
    return page


def read_page(path: Path, stamp: list[int], start: int, proof: list | None) -> DirPage:
    """Read one page, plus at most one replay to verify the saved anchor."""
    if sys.platform == "win32":
        return read_ordinal_page(path, stamp, start, proof)
    _, statfs, _ = _api()
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        st = os.fstat(fd)
        if directory_stamp(st) != stamp or _stat_is_dataless(st):
            raise ChangedDirectory
        if statfs is not None:
            info = _DarwinStatFS()
            if statfs(fd, ct.byref(info)) < 0:
                code = ct.get_errno()
                raise OSError(code, os.strerror(code))
            if info.type_name != b"apfs" or not info.flags & 0x1000:  # MNT_LOCAL
                raise OSError(errno.ENOTSUP, "Resumable Watch requires local APFS on macOS")
        elif sys.platform.startswith("linux"):
            linux_require_local_filesystem(fd)
        if proof is not None:
            prior = _page(fd, proof[0])
            if prior.proof[2:] != proof[2:]:
                raise ChangedDirectory
            # APFS can issue a different opaque next cookie for identical records.
            if start == proof[0]:
                page = prior
            elif start == proof[1] and not prior.eof:
                page = _page(fd, prior.next)
            else:
                raise ChangedDirectory
        else:
            page = _page(fd, start)
        if directory_stamp(os.fstat(fd)) != stamp or directory_stamp(_fsio.lstat(path)) != stamp:
            raise ChangedDirectory
        return page
    finally:
        os.close(fd)


def read_uncapped_page(path: Path, stamp: list[int], start: int) -> DirPage:
    """Compatibility for explicitly uncapped scans on another filesystem.

    Skip an ordinal in a streaming listing rather than trusting a native cookie
    there. Replaying the prefix isn't deadline-bounded; never use it in Watch's
    scheduled slices. Memory remains bounded even if the directory is wide.
    """
    fd = _fsio.open_dir(path)
    try:
        st = _fsio.fstat_dir(fd)
        if directory_stamp(st) != stamp or _stat_is_dataless(st):
            raise ChangedDirectory
        max_names = 128
        with os.scandir(fd) as entries:
            names = [entry.name for entry in islice(entries, start, start + max_names + 1)]
        if directory_stamp(_fsio.fstat_dir(fd)) != stamp or directory_stamp(_fsio.lstat(path)) != stamp:
            raise ChangedDirectory
        eof = len(names) <= max_names
        names = names[:max_names]
        return DirPage(names, start, start + len(names), eof, "")
    finally:
        _fsio.close_dir(fd)
