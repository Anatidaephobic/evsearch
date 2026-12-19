"""Verify single-file iWork archives before giving a private copy to Spotlight."""

from __future__ import annotations

import ctypes
import io
import math
import os
import plistlib
import re
import stat
import struct
import subprocess
import sys
import tempfile
import unicodedata
import zipfile
import zlib
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO
from xml.parsers import expat

EXTENSIONS = frozenset({".key", ".pages", ".numbers"})
_FILE_UTI = {
    ".key": "com.apple.iwork.keynote.sffkey",
    ".pages": "com.apple.iwork.pages.sffpages",
    ".numbers": "com.apple.iwork.numbers.sffnumbers",
}
# Darwin's SF_DATALESS; do not import the watch policy (which calls this module).
_SF_DATALESS = 0x40000000
_MAX_ARCHIVE = 128 * 1024**2
_MAX_CENTRAL = 8 * 1024**2
_MAX_MEMBERS = 10_000
_MAX_PROPERTIES = 64 * 1024
_MAX_IMPORT_PLIST = 16 * 1024**2
_BLOCK = 64 * 1024
_EOCD = struct.Struct("<4s4H2IH")
_CENTRAL = struct.Struct("<4s6H3I5H2I")
_LOCAL = struct.Struct("<4s5H3I2H")
_LOCAL_MAGIC = b"PK\x03\x04"
_SLIDE = re.compile(r"Index/(?:MasterSlide|Slide)(?:-?[0-9]+)?\.iwa")
_UUID = re.compile(r"[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")
_VERSION = re.compile(r"[0-9]{1,4}(?:\.[0-9]{1,4}){1,3}")


class _InvalidArchive(ValueError):
    pass


def _flags(info: os.stat_result) -> int:
    return getattr(info, "st_flags", 0)


def _directory_stamp(info: os.stat_result) -> tuple[int, ...]:
    if not stat.S_ISDIR(info.st_mode) or _flags(info) & _SF_DATALESS:
        raise _InvalidArchive("Not a local directory")
    return (info.st_dev, info.st_ino, info.st_mode, _flags(info), info.st_size,
            info.st_mtime_ns, info.st_ctime_ns)


def _file_stamp(info: os.stat_result) -> tuple[int, ...]:
    if (not stat.S_ISREG(info.st_mode) or _flags(info) & _SF_DATALESS
            or not 4 <= info.st_size <= _MAX_ARCHIVE):
        raise _InvalidArchive("Not a bounded local regular file")
    return (info.st_dev, info.st_ino, info.st_mode, _flags(info), info.st_size,
            info.st_mtime_ns, info.st_ctime_ns)


@contextmanager
def _open_source(
    path: Path, info: os.stat_result | None, parent_info: os.stat_result | None = None,
) -> Iterator[tuple[BinaryIO, int, Callable[[], None]]]:
    if ".." in path.parts:
        raise _InvalidArchive("Unresolved parent component in iWork path")
    expected = _file_stamp(info) if info is not None else None
    parent = path.parent
    parent_stamp = _directory_stamp(parent_info if parent_info is not None else parent.lstat())
    if parent_info is not None and _directory_stamp(parent.lstat()) != parent_stamp:
        raise _InvalidArchive("iWork parent changed")
    dir_fd = os.open(parent, os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY)
    try:
        if _directory_stamp(os.fstat(dir_fd)) != parent_stamp:
            raise _InvalidArchive("iWork parent changed")

        def named_stamp() -> tuple[int, ...]:
            return _file_stamp(os.stat(path.name, dir_fd=dir_fd, follow_symlinks=False))

        before = named_stamp()
        if before[0] != parent_stamp[0] or (expected is not None and before != expected):
            raise _InvalidArchive("iWork file changed or crossed a mount")

        def open_at(name: str, flags: int) -> int:
            return os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dir_fd)

        with open(path.name, "rb", buffering=0, opener=open_at) as file:
            def check_unchanged() -> None:
                if (_directory_stamp(os.fstat(dir_fd)) != parent_stamp or _directory_stamp(parent.lstat()) != parent_stamp
                        or _file_stamp(os.fstat(file.fileno())) != before or named_stamp() != before):
                    raise _InvalidArchive("iWork source changed while open")

            check_unchanged()  # No content read before this descriptor and metadata check.
            yield file, before[4], check_unchanged
            check_unchanged()
    finally:
        os.close(dir_fd)


def _read_at(file: BinaryIO, offset: int, size: int) -> bytes:
    file.seek(offset)
    data = file.read(size)
    if len(data) != size:
        raise _InvalidArchive("Truncated iWork ZIP")
    return data


def _central_snapshot(file: BinaryIO, size: int) -> tuple[bytes, int, int]:
    # Find the EOCD in the only span where it can occur, and reject ZIP64 and
    # split archives. ZipFile does not enforce the EOCD's stated member count.
    tail_at = max(0, size - (65535 + _EOCD.size))
    tail = _read_at(file, tail_at, size - tail_at)
    pos = tail.rfind(b"PK\x05\x06")
    if pos < 0 or pos + _EOCD.size > len(tail):
        raise _InvalidArchive("Missing ZIP end record")
    _, disk, central_disk, disk_count, count, length, offset, comment = _EOCD.unpack_from(tail, pos)
    if (disk or central_disk or disk_count != count or not 0 < count <= _MAX_MEMBERS
            or not count * _CENTRAL.size <= length <= _MAX_CENTRAL
            or offset < _LOCAL.size or offset + length != tail_at + pos
            or pos + _EOCD.size + comment != len(tail)):
        raise _InvalidArchive("Unbounded or unsupported ZIP directory")
    central = _read_at(file, offset, length)
    if central[-20:-16] == b"PK\x06\x07":
        raise _InvalidArchive("ZIP64 end locator is not supported")
    end = 0
    for _ in range(count):
        fields = _CENTRAL.unpack_from(central, end)
        magic, compressed, plain = fields[0], fields[8], fields[9]
        name, extra, entry_comment, volume = fields[10:14]
        if (magic != b"PK\x01\x02" or volume or fields[-1] >= offset
                or compressed > _MAX_ARCHIVE or plain > _MAX_ARCHIVE or not 0 < name <= 4096):
            raise _InvalidArchive("Invalid ZIP directory entry")
        end += _CENTRAL.size + name + extra + entry_comment
    if end != length:
        raise _InvalidArchive("ZIP member count or central-directory length mismatch")
    # ZipFile only reads this preflighted metadata snapshot, never a mutable
    # EOCD. Rebase the directory to byte 0 (member offsets are still absolute
    # in the original file); all member access goes through the checked FD.
    footer = _EOCD.pack(b"PK\x05\x06", 0, 0, count, count, length, 0, comment)
    return central + footer + tail[pos + _EOCD.size:], count, offset


def _check_extra(extra: bytes, compressed: int, plain: int) -> None:
    pos = 0
    while pos < len(extra):
        kind, size = struct.unpack_from("<HH", extra, pos)
        pos += 4
        # Reject alternate Unicode paths and AES headers. Real iWork can
        # include redundant ZIP64 sizes in regular 32-bit ZIP headers.
        if (pos + size > len(extra) or kind in {0x7075, 0x9901}
                or (kind == 1 and (size != 16 or struct.unpack_from("<QQ", extra, pos) != (plain, compressed)))):
            raise _InvalidArchive("Unsupported ZIP extra field")
        pos += size


def _validate_members(archive: zipfile.ZipFile, file: BinaryIO, count: int, central_at: int) -> dict[str, int]:
    members = archive.infolist()
    if len(members) != count or sum(i.file_size for i in members) > _MAX_ARCHIVE:
        raise _InvalidArchive("ZIP exceeds member or expanded size limit")
    if sum(i.compress_size for i in members) > _MAX_ARCHIVE:
        raise _InvalidArchive("ZIP exceeds compressed size limit")
    paths: dict[str, bool] = {}
    for member in members:
        name = member.orig_filename
        directory = name.endswith("/")
        clean = name.removesuffix("/")
        mode = stat.S_IFMT(member.external_attr >> 16)
        if (name != member.filename or any(x in name for x in ("\\", ":")) or clean.count("/") > 32
                or any(ord(c) < 32 or ord(c) == 127 for c in name)
                or any(part in {"", ".", ".."} for part in clean.split("/"))
                or mode not in (0, stat.S_IFDIR if directory else stat.S_IFREG)
                or member.external_attr & 0x08  # DOS volume label
                or (member.external_attr & 0x10 and not directory)
                or (directory and member.file_size)):
            raise _InvalidArchive("Unsafe ZIP member")
        folded = unicodedata.normalize("NFC", clean.casefold())
        if folded in paths:
            raise _InvalidArchive("Duplicate ZIP member")
        paths[folded] = directory
    for name in paths:
        if any(p in paths and not paths[p] for p in (name[:j] for j, c in enumerate(name) if c == "/")):
            raise _InvalidArchive("ZIP file used as a directory")

    # Verify every local header too. Neither embedded/local-only entries nor
    # inconsistencies between local and central names, lengths or flags may reach mdimport.
    end = central_at
    local_metadata = 0
    offsets = {}
    for member in sorted(members, key=lambda i: i.header_offset, reverse=True):
        start = member.header_offset
        if not 0 <= start <= end - _LOCAL.size:
            raise _InvalidArchive("Overlapping or invalid ZIP header")
        magic, _, flags, method, _, _, crc, compressed, plain, name_len, extra_len = _LOCAL.unpack(
            _read_at(file, start, _LOCAL.size)
        )
        data_at = start + _LOCAL.size + name_len + extra_len
        data_end = data_at + member.compress_size
        local_metadata += data_at - start
        if (local_metadata > _MAX_CENTRAL or magic != _LOCAL_MAGIC or flags != member.flag_bits or flags & ~0x080E
                or method != member.compress_type or method not in {zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED}
                or (method == zipfile.ZIP_STORED and (flags & 6 or member.compress_size != member.file_size))
                or data_end > end):
            raise _InvalidArchive("Unsupported or overlapping ZIP member")
        encoding = "utf-8" if flags & 0x0800 else "cp437"
        local_name = member.orig_filename.encode(encoding)
        if name_len != len(local_name) or _read_at(file, start + _LOCAL.size, name_len) != local_name:
            raise _InvalidArchive("Local ZIP name mismatch")
        _check_extra(member.extra, member.compress_size, member.file_size)
        _check_extra(_read_at(file, data_at - extra_len, extra_len), member.compress_size, member.file_size)
        real_values = (member.CRC, member.compress_size, member.file_size)
        if flags & 8:
            descriptor_size = end - data_end
            if (descriptor_size not in (12, 16)
                    or any(actual not in (0, expected) for actual, expected in zip((crc, compressed, plain), real_values))):
                raise _InvalidArchive("Invalid ZIP data descriptor")
            descriptor = _read_at(file, data_end, descriptor_size)
            expected_descriptor = struct.pack("<III", *real_values)
            if descriptor not in (expected_descriptor, b"PK\x07\x08" + expected_descriptor):
                raise _InvalidArchive("ZIP data descriptor mismatch")
        elif data_end != end or (crc, compressed, plain) != real_values:
            raise _InvalidArchive("ZIP local header size or CRC mismatch")
        offsets[member.filename] = data_at
        end = start
    if end:
        raise _InvalidArchive("Data precedes the first ZIP member")
    return offsets


def _check_deflate(file: BinaryIO, offset: int, member: zipfile.ZipInfo) -> None:
    # Before native extraction, enforce actual expansion, not just the declared
    # lengths (ZipExtFile alone truncates output to the declared length).
    file.seek(offset)
    decoder = zlib.decompressobj(-zlib.MAX_WBITS)
    left, plain, crc = member.compress_size, member.file_size, 0
    block = b""
    while not decoder.eof:
        if not block and left:
            block = file.read(min(left, _BLOCK))
            if not block:
                raise _InvalidArchive("Truncated deflated member")
            left -= len(block)
        out = decoder.decompress(block, min(plain + 1, _BLOCK))
        plain -= len(out)
        crc = zlib.crc32(out, crc)
        block = decoder.unconsumed_tail
        if plain < 0 or (not decoder.eof and not (block or left or out)):
            raise _InvalidArchive("Deflated member exceeds its bounds or is incomplete")
    if left or decoder.unused_data or plain or crc != member.CRC:
        raise _InvalidArchive("Deflated member does not match ZIP metadata")


def _member_prefix(file: BinaryIO, offset: int, member: zipfile.ZipInfo, limit: int) -> bytes:
    if member.compress_type == zipfile.ZIP_STORED:
        return _read_at(file, offset, min(limit, member.file_size))
    # Bound both sides of the sniff: even a request for four inflated bytes
    # could otherwise scan a long run of empty DEFLATE blocks.
    compressed = _read_at(file, offset, min(_BLOCK, member.compress_size))
    return zlib.decompressobj(-zlib.MAX_WBITS).decompress(compressed, limit)


class _RootFound(Exception):
    pass


def _legacy_keynote(file: BinaryIO, member: zipfile.ZipInfo, offset: int) -> bool:
    parser = expat.ParserCreate(namespace_separator="}")

    def root(name: str, attrs: dict[str, str]) -> None:
        if name != "http://developer.apple.com/namespaces/keynote2}presentation":
            raise _InvalidArchive("Not a Keynote presentation root")
        raise _RootFound

    def reject_doctype(*args: object) -> None:
        raise _InvalidArchive("DOCTYPE is not allowed in Keynote signature")

    parser.StartElementHandler = root
    parser.StartDoctypeDeclHandler = reject_doctype
    try:
        parser.Parse(_member_prefix(file, offset, member, 8192), False)
    except _RootFound:
        return True
    return False


def _properties(file: BinaryIO, offset: int, member: zipfile.ZipInfo) -> object:
    if not (0 < member.file_size <= _MAX_PROPERTIES and 0 < member.compress_size <= _MAX_PROPERTIES):
        raise _InvalidArchive("iWork properties exceed size limit")
    data = _read_at(file, offset, member.compress_size)
    if member.compress_type == zipfile.ZIP_DEFLATED:
        decoder = zlib.decompressobj(-zlib.MAX_WBITS)
        data = decoder.decompress(data, member.file_size + 1)
        if not decoder.eof or decoder.unused_data:
            raise _InvalidArchive("Invalid deflated iWork properties")
    if len(data) != member.file_size or zlib.crc32(data) != member.CRC:
        raise _InvalidArchive("Invalid iWork properties size or CRC")
    if data.startswith(b"bplist00"):
        # Properties is a small dictionary. Bound binary reference tables
        # separately from the input bytes before handing it to plistlib.
        offset_bytes, ref_bytes, objects, root, table = struct.unpack(">6xBBQQQ", data[-32:])
        if (offset_bytes not in (1, 2, 4, 8) or ref_bytes not in (1, 2, 4, 8) or not 0 <= root < objects <= 256
                or table < 8 or table + objects * offset_bytes != len(data) - 32):
            raise _InvalidArchive("Invalid iWork properties reference table")
    try:
        return plistlib.loads(data)
    except (AttributeError, IndexError) as exc:
        raise _InvalidArchive("Malformed iWork properties") from exc


def _modern_iwork(archive: zipfile.ZipFile, file: BinaryIO, offsets: dict[str, int], suffix: str) -> bool:
    document = archive.getinfo("Index/Document.iwa")
    props = archive.getinfo("Metadata/Properties.plist")
    frame = _member_prefix(file, offsets[document.filename], document, 4)
    # iWork Snappy framing: type 0 (compressed) and a 24-bit little-endian
    # payload length, not the standard Snappy stream identifier/checksum format.
    if len(frame) != 4 or frame[0] != 0 or not 2 <= int.from_bytes(frame[1:], "little") <= document.file_size - 4:
        return False
    metadata = _properties(file, offsets[props.filename], props)
    if not isinstance(metadata, dict):
        return False
    uuid, version = metadata.get("documentUUID"), metadata.get("fileFormatVersion")
    if (not isinstance(uuid, str) or not _UUID.fullmatch(uuid) or not isinstance(version, str)
            or not _VERSION.fullmatch(version)):
        return False
    return suffix != ".key" or any(
        member.file_size and _SLIDE.fullmatch(member.filename) for member in archive.infolist()
    )


def _validate_zip(file: BinaryIO, size: int, suffix: str, *, verify_payload: bool = False) -> None:
    if file.read(4) != _LOCAL_MAGIC:
        raise _InvalidArchive("Missing first ZIP local header")
    snapshot, count, central_at = _central_snapshot(file, size)
    with zipfile.ZipFile(io.BytesIO(snapshot)) as archive:
        offsets = _validate_members(archive, file, count, central_at)
        if suffix == ".key" and "index.apxl" in offsets:
            verified = _legacy_keynote(file, archive.getinfo("index.apxl"), offsets["index.apxl"])
        elif "Index/Document.iwa" in offsets and "Metadata/Properties.plist" in offsets:
            verified = _modern_iwork(archive, file, offsets, suffix)
        else:
            verified = False
        if not verified:
            raise _InvalidArchive("Missing iWork document signature")
        if verify_payload:
            for member in archive.infolist():
                if member.compress_type == zipfile.ZIP_DEFLATED:
                    _check_deflate(file, offsets[member.filename], member)


def is_iwork_archive(path: Path, *, info: os.stat_result, parent_info: os.stat_result | None = None) -> bool:
    """Verify an iWork signature; return false for rejection, propagate filesystem errors."""
    suffix = path.suffix.lower()
    if suffix not in EXTENSIONS:
        return False
    try:
        with _open_source(path, info, parent_info) as (file, size, _):
            _validate_zip(file, size, suffix)
    except (ValueError, zipfile.BadZipFile, NotImplementedError, plistlib.InvalidFileException,
            expat.ExpatError, struct.error, zlib.error, OverflowError, RecursionError):
        return False
    return True


def _openstep_plist(data: bytes) -> bytes:
    # mdimport on macOS can emit an OpenStep (ASCII) plist, which plistlib does
    # not read. Convert it in-process using CoreFoundation's own plist parser.
    cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
    ptr, index = ctypes.c_void_p, ctypes.c_long
    cf.CFDataCreate.argtypes = (ptr, ctypes.c_char_p, index)
    cf.CFDataCreate.restype = ptr
    cf.CFPropertyListCreateWithData.argtypes = (ptr, ptr, index, ptr, ptr)
    cf.CFPropertyListCreateWithData.restype = ptr
    cf.CFPropertyListCreateData.argtypes = (ptr, ptr, index, index, ptr)
    cf.CFPropertyListCreateData.restype = ptr
    cf.CFDataGetLength.argtypes = (ptr,)
    cf.CFDataGetLength.restype = index
    cf.CFDataGetBytePtr.argtypes = (ptr,)
    cf.CFDataGetBytePtr.restype = ptr
    cf.CFRelease.argtypes = (ptr,)
    cf.CFRelease.restype = None
    source = cf.CFDataCreate(None, data, len(data))
    if not source:
        raise plistlib.InvalidFileException()
    plist = binary = None
    try:
        plist = cf.CFPropertyListCreateWithData(None, source, 0, None, None)
        if not plist:
            raise plistlib.InvalidFileException()
        binary = cf.CFPropertyListCreateData(None, plist, 200, 0, None)  # kCFPropertyListBinaryFormat_v1_0
        if not binary or cf.CFDataGetLength(binary) > _MAX_IMPORT_PLIST:
            raise plistlib.InvalidFileException()
        return ctypes.string_at(cf.CFDataGetBytePtr(binary), cf.CFDataGetLength(binary))
    finally:
        for value in (binary, plist, source):
            if value:
                cf.CFRelease(value)


def extract_text(path: Path, *, timeout: float = 10.0) -> str:
    """Extract Spotlight text on macOS; raise on rejection or importer failure."""
    suffix = path.suffix.lower()
    if sys.platform != "darwin" or suffix not in EXTENSIONS:
        raise _InvalidArchive("Single-file iWork extraction requires macOS and a supported suffix")
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("iWork import timeout must be finite and positive")
    with tempfile.TemporaryDirectory(prefix="evsearch-iwork-") as scratch:
        private = Path(scratch) / ("document" + path.suffix)
        output = private.with_name("attributes.plist")
        with _open_source(path, None) as (file, size, check_unchanged):
            _validate_zip(file, size, suffix, verify_payload=True)
            check_unchanged()
            file.seek(0)
            with private.open("xb") as copy:
                remaining = size
                while remaining:
                    block = file.read(min(_BLOCK, remaining))
                    if not block:
                        raise _InvalidArchive("iWork source truncated while copying")
                    copy.write(block)
                    remaining -= len(block)
        argv = ["/usr/bin/mdimport", "-t", "-o", os.fspath(output), os.fspath(private)]
        result = subprocess.run(argv, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=timeout, check=False)
        if result.returncode != 0:
            raise subprocess.CalledProcessError(result.returncode, argv)
        def open_plist(name: str, flags: int) -> int:
            return os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK)

        with open(output, "rb", opener=open_plist) as plist:
            imported = os.fstat(plist.fileno())
            if not stat.S_ISREG(imported.st_mode) or imported.st_size > _MAX_IMPORT_PLIST:
                raise _InvalidArchive("Not a bounded importer plist")
            data = plist.read(_MAX_IMPORT_PLIST + 1)
            if len(data) > _MAX_IMPORT_PLIST:
                raise _InvalidArchive("iWork importer plist exceeds size limit")
        attributes = plistlib.loads(_openstep_plist(data) if data.lstrip().startswith(b"{") else data)
        if not isinstance(attributes, dict) or attributes.get("kMDItemContentType") != _FILE_UTI[suffix]:
            raise _InvalidArchive("iWork importer reported a mismatched content type")
        text = attributes.get("kMDItemTextContent", "")
        if not isinstance(text, str):
            raise _InvalidArchive("iWork importer text is not a string")
        return text
