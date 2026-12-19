"""Weight-free media extraction and routing for the v0.2 indexing passes.

File readers reject dataless inputs with OSError before decoding. Composite
builders describe model inputs; they do not load images or invoke the model.
"""

from __future__ import annotations

import json
import math
import os
import posixpath
import re
import stat
import subprocess
import sys
import zipfile
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from html import unescape
from html.parser import HTMLParser
from itertools import islice
from pathlib import Path
from typing import BinaryIO, Literal
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image

from . import chunking_v2, fs_guards

PathLike = fs_guards.PathLike
FrameImage = Image.Image | np.ndarray
_IMAGE_TOKEN = "<|image|>"
_HASH_MASK = (1 << 64) - 1


def _local_file(path: PathLike) -> Path:
    """Guard both the input entry and, if it is a symlink, the file actually read."""
    path = Path(path)
    if fs_guards.is_dataless(path):
        raise OSError(f"refusing to open dataless file: {path}")
    mode = path.lstat().st_mode
    if stat.S_ISLNK(mode):
        path = path.resolve(strict=True)
        if fs_guards.is_dataless(path):
            raise OSError(f"refusing to open dataless file: {path}")
        mode = path.lstat().st_mode
    if not stat.S_ISREG(mode):
        raise OSError(f"not a regular file: {path}")
    return path


def compute_ahash64(image: FrameImage) -> int:
    """Pack pixels strictly above the 8×8 grayscale mean, top-left bit first.

    NumPy inputs are grayscale or RGB(A), in PIL-compatible pixel format.
    """
    if not isinstance(image, Image.Image):
        image = Image.fromarray(np.asarray(image))
    pixels = np.asarray(image.convert("L").resize((8, 8), Image.Resampling.LANCZOS))
    return int.from_bytes(np.packbits(pixels > pixels.mean()).tobytes(), "big")


def hamming_distance64(a: int, b: int) -> int:
    """Count differing bits in the low 64 bits of two hashes."""
    return ((int(a) ^ int(b)) & _HASH_MASK).bit_count()


@dataclass(frozen=True, eq=False)
class VideoFrameCandidate:
    image: FrameImage
    loc_start: float
    loc_end: float


@dataclass(frozen=True, eq=False)
class VideoShotSegment:
    image: FrameImage
    loc_start: float
    loc_end: float
    ahash: int


def deduplicate_video_frames(
    frames: Iterable[VideoFrameCandidate], *, max_hamming: int = 4, _close_discarded: bool = False,
) -> list[VideoShotSegment]:
    """Deduplicate time-ordered candidates against the last *kept* keyframe."""
    if not 0 <= max_hamming <= 64:
        raise ValueError("max_hamming must be in [0, 64]")
    shots: list[VideoShotSegment] = []
    pending_close: Image.Image | None = None
    try:
        for frame in frames:
            if pending_close is not None and frame.image is not pending_close:
                pending_close.close()
                pending_close = None
            ahash = compute_ahash64(frame.image)
            if shots and hamming_distance64(shots[-1].ahash, ahash) <= max_hamming:
                shots[-1] = replace(shots[-1], loc_end=max(shots[-1].loc_end, frame.loc_end))
                if _close_discarded and isinstance(frame.image, Image.Image) and frame.image is not shots[-1].image:
                    pending_close = frame.image
            else:
                shots.append(VideoShotSegment(frame.image, frame.loc_start, frame.loc_end, ahash))
    finally:
        if pending_close is not None:
            pending_close.close()
    return shots


def video_opens(video_path: PathLike) -> bool:
    """Whether OpenCV can open the file and read a first picture (no ffmpeg programs needed)."""
    import cv2

    capture = cv2.VideoCapture(str(_local_file(video_path).absolute()))
    try:
        return bool(capture.isOpened() and capture.read()[0])
    finally:
        capture.release()


def sample_video_frames(
    video_path: PathLike, *, interval_sec: float = 1.0, max_frames: int = 32,
    max_hamming: int = 4,
) -> list[VideoShotSegment]:
    """Sample at most max_frames candidates, then return deduplicated RGB shots.

    Locations describe sampled intervals (clipped to the known duration), not
    frame-accurate cuts. Keep at most 1280 px on the long edge of retained images.
    """
    if not math.isfinite(interval_sec) or interval_sec <= 0 or max_frames < 0:
        raise ValueError("interval_sec must be positive and max_frames non-negative")
    if not max_frames:
        return []
    path = _local_file(video_path)
    import cv2

    capture = cv2.VideoCapture(str(path.absolute()))
    try:
        if not capture.isOpened():
            raise OSError(f"could not open video: {path}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        has_fps = math.isfinite(fps) and fps > 0
        duration = count / fps if has_fps and math.isfinite(count) and count > 0 else math.inf

        def candidates() -> Iterator[VideoFrameCandidate]:
            position_property = cv2.CAP_PROP_POS_FRAMES if has_fps else cv2.CAP_PROP_POS_MSEC
            last_position = None
            for i in range(max_frames):
                start = i * interval_sec
                if start >= duration:
                    break
                position = int(start * fps) if has_fps else start * 1000
                if position != last_position:
                    if not capture.set(position_property, position) and i:
                        break
                    ok, frame = capture.read()
                    if not ok:
                        break
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    del frame
                    image = Image.fromarray(rgb)
                    del rgb
                    image.thumbnail((1280, 1280))
                    last_position = position
                yield VideoFrameCandidate(image, start, min((i + 1) * interval_sec, duration))

        return deduplicate_video_frames(candidates(), max_hamming=max_hamming, _close_discarded=True)
    finally:
        capture.release()


@dataclass(frozen=True)
class SubtitleCue:
    loc_start: float
    loc_end: float
    text: str


_SRT_TIMESTAMP = r"\d{2,}:[0-5]\d:[0-5]\d,\d{3}"
_VTT_TIMESTAMP = r"(?:\d{2,}:)?[0-5]\d:[0-5]\d\.\d{3}"
_SUBTITLE_TAG = re.compile(r"</?[a-zA-Z][^>\n]*>|<" + _VTT_TIMESTAMP + r">")
_WEBVTT = re.compile(r"WEBVTT(?:[ \t].*)?$")


def _timestamp_seconds(timestamp: str) -> float:
    clock, millis = re.split(r"[,.]", timestamp)
    seconds = 0
    for component in clock.split(":"):
        seconds = 60 * seconds + int(component)
    return (1000 * seconds + int(millis)) / 1000


def parse_subtitles(text: str, *, fmt: str | None = None) -> list[SubtitleCue]:
    """Read SRT or WebVTT cue text, ignoring bad blocks, metadata, and styling."""
    text = text.lstrip("\ufeff")
    lines = text.splitlines()
    if fmt is None:
        fmt = "vtt" if lines and _WEBVTT.fullmatch(lines[0]) else "srt"
    fmt = fmt.strip().lower().lstrip(".")
    if fmt not in {"srt", "vtt", "webvtt"}:
        raise ValueError(f"unsupported subtitle format: {fmt}")
    vtt = fmt != "srt"
    timestamp = _VTT_TIMESTAMP if vtt else _SRT_TIMESTAMP
    timing = re.compile(rf"({timestamp})[ \t]+-->[ \t]+({timestamp})(?:[ \t].*)?")
    cues = []
    for block in re.split(r"\n[ \t]*\n", "\n".join(lines).strip()):
        rows = block.splitlines()
        if not rows:
            continue
        first = rows[0].strip()
        if not first:
            continue
        if vtt and (_WEBVTT.fullmatch(first) or first.split(maxsplit=1)[0] in {"NOTE", "STYLE", "REGION"}):
            continue
        index = 0 if "-->" in first else 1  # optional SRT index / WebVTT cue identifier
        match = timing.fullmatch(rows[index].strip()) if index < len(rows) else None
        if not match:
            continue
        start, end = map(_timestamp_seconds, match.groups())
        payload = unescape(_SUBTITLE_TAG.sub("", "\n".join(rows[index + 1:]))).strip()
        if start < end and payload:
            cues.append(SubtitleCue(start, end, payload))
    return sorted(cues, key=lambda cue: cue.loc_start)


def align_subtitles(cues: Iterable[SubtitleCue], loc_start: float, loc_end: float) -> list[SubtitleCue]:
    """Select overlapping cues using half-open intervals, without clipping their times."""
    if loc_start >= loc_end:
        return []
    return [cue for cue in cues if cue.loc_start < loc_end and cue.loc_end > loc_start]


@dataclass(frozen=True, eq=False)
class AudioWindow:
    waveform: np.ndarray
    loc_start: float
    loc_end: float


def slice_audio_windows(
    waveform: np.ndarray | Sequence[float], *, sr: int = 16000, window_seconds: float = 30.0,
    hop_seconds: float = 25.0, min_tail_seconds: float = 2.0, rms_threshold: float = 0.003,
) -> list[AudioWindow]:
    """Slice mono float32 views; a 2-D input is downmixed from (samples, channels).

    Drop a short trailing candidate after the first temporal window (even if
    that window was silent). Stop at the first window that reaches EOF.
    """
    if sr <= 0 or not all(math.isfinite(v) and v >= 0
                           for v in (window_seconds, hop_seconds, min_tail_seconds, rms_threshold)):
        raise ValueError("audio sample rate must be positive and durations/threshold finite and non-negative")
    window, hop = round(window_seconds * sr), round(hop_seconds * sr)
    if not 0 < hop <= window:
        raise ValueError("audio hop must be at least one sample and no larger than the window")
    min_tail = math.ceil(min_tail_seconds * sr)
    samples = np.asarray(waveform, dtype=np.float32)
    if samples.ndim == 2 and samples.shape[1]:
        samples = samples.mean(axis=1)
    if samples.ndim != 1:
        raise ValueError("audio shape must be (samples,) or (samples, channels)")
    threshold = np.float32(rms_threshold)
    windows = []
    for start in range(0, len(samples), hop):
        end = min(start + window, len(samples))
        if start and end - start < min_tail:
            break
        clip = samples[start:end]
        # Square/accumulate in float64 to avoid overflow and round only the RMS.
        rms = np.float32(np.sqrt(np.mean(np.square(clip, dtype=np.float64))))
        if rms > threshold:
            windows.append(AudioWindow(clip, start / sr, end / sr))
        if end == len(samples):
            break
    return windows


def _audio_stream_offset(source: BinaryIO) -> float:
    """Translate a selected stream's PCM origin to FFmpeg's container-relative seek time."""
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-protocol_whitelist", "fd,pipe", "-select_streams", "a:0",
             "-show_entries", "stream=start_time:format=start_time", "-of", "json", "fd:"],
            stdin=source, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True, timeout=5,
        )
        info = json.loads(result.stdout)
        offset = float(info["streams"][0]["start_time"]) - float(info["format"]["start_time"])
        return offset if math.isfinite(offset) else 0.0
    except (OSError, subprocess.SubprocessError, ValueError, TypeError, KeyError, IndexError):
        return 0.0  # ffprobe is optional for audio files; some formats lack start times.
    finally:
        source.seek(0)


def decode_audio_pcm16k(path: PathLike, *, ffmpeg_bin: str = "ffmpeg", start_sample: int = 0) -> Iterator[np.ndarray]:
    """Yield up to one second at a time of mono float32 PCM at 16 kHz.

    Seek on FFmpeg's local stdin descriptor (`fd`), with up to one second of
    preroll for resampling at a nonzero start. Close the iterator if stopping early.
    """
    path = _local_file(path)
    if start_sample < 0:
        raise ValueError("audio start_sample must be non-negative")
    seek_sample = max(0, start_sample - 16000)
    discard_bytes = (start_sample - seek_sample) * 4
    command = [ffmpeg_bin, "-nostdin", "-v", "error", "-xerror", "-protocol_whitelist", "fd,pipe"]
    with path.open("rb") as source:
        if seek_sample:
            seek_time = seek_sample / 16000 + _audio_stream_offset(source)
            command += ["-ss", f"{seek_time:.6f}"]
        command += ["-i", "fd:", "-map", "0:a:0", "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1"]
        with subprocess.Popen(command, stdin=source, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as process:
            assert process.stdout is not None
            try:
                while pcm := process.stdout.read(16000 * 4):
                    if len(pcm) % 4:
                        raise RuntimeError(f"ffmpeg emitted a partial float32 sample: {path}")
                    if discard_bytes:
                        skipped = min(discard_bytes, len(pcm))
                        pcm = pcm[skipped:]
                        discard_bytes -= skipped
                    if pcm:
                        yield np.frombuffer(pcm, dtype="<f4").astype(np.float32, copy=False)
                if code := process.wait():
                    raise RuntimeError(f"ffmpeg failed decoding audio (exit {code}): {path}")
            finally:
                if process.poll() is None:
                    process.kill()


_SCREENSHOT_XATTR = "com.apple.metadata:kMDItemIsScreenCapture"


def _has_screenshot_xattr(path: Path) -> bool:
    if getxattr := getattr(os, "getxattr", None):
        getxattr(path, _SCREENSHOT_XATTR)
        return True
    if sys.platform == "darwin":
        # CPython on macOS does not expose getxattr in os. Ask libc for the
        # attribute size only, using Darwin's XATTR_NOFOLLOW flag (0x0001).
        import ctypes

        getxattr = ctypes.CDLL(None).getxattr
        getxattr.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_void_p,
                             ctypes.c_size_t, ctypes.c_uint32, ctypes.c_int]
        getxattr.restype = ctypes.c_ssize_t
        return getxattr(os.fsencode(path), _SCREENSHOT_XATTR.encode("ascii"), None, 0, 0, 1) >= 0
    return False


def is_screenshot(path: PathLike) -> bool:
    """Check the local xattr, or fall back to case-insensitive path conventions."""
    path = Path(path)
    try:
        if _has_screenshot_xattr(_local_file(path)):
            return True
    except OSError:
        pass
    return (path.name.casefold().startswith(("screenshot", "cleanshot", "scr-"))
            or any(part.casefold() == "screenshots" for part in path.parts[:-1]))


@dataclass(frozen=True)
class PdfPageRoute:
    page_number: int
    route: Literal["text", "composite_vision", "image"]
    prompt_text: str
    needs_ocr: bool
    run_text_probe: bool
    text_continuation: tuple[str, ...] = ()


def route_pdf_page(
    page_text: str, *, page_number: int, has_visual_layout: bool = False, min_text_chars: int = 80,
) -> PdfPageRoute:
    """Route a page, keeping only the first text fragment with its rendered image."""
    text = page_text.strip()
    if len(text) < min_text_chars:
        return PdfPageRoute(page_number, "image", _IMAGE_TOKEN, needs_ocr=True, run_text_probe=False)
    tail: tuple[str, ...] = ()
    if len(text) > chunking_v2.MAX_CHARS:
        spans = chunking_v2.fastcdc_spans(text)
        _, first_end = next(spans)
        tail = tuple(text[start:end] for start, end in spans)
        text = text[:first_end]
    if has_visual_layout:
        return PdfPageRoute(page_number, "composite_vision", f"{text} {_IMAGE_TOKEN}",
                            needs_ocr=False, run_text_probe=True, text_continuation=tail)
    return PdfPageRoute(page_number, "text", text, needs_ocr=False, run_text_probe=True,
                        text_continuation=tail)


# Native archives are read in place, never expanded on disk. Cap both archive
# metadata/input size and inflated content, including cumulative extraction.
_MAX_ARCHIVE_BYTES = 128 * 1024**2
_MAX_ZIP_UNCOMPRESSED = 128 * 1024**2
_MAX_ZIP_MEMBERS = 10_000
_MAX_MEMBER_BYTES = 8 * 1024**2  # text parts; large unread media can remain in the archive
_MAX_SHEET_TEXT_CHARS = 16 * 1024**2


@contextmanager
def _open_archive(path: PathLike) -> Iterator[zipfile.ZipFile]:
    path = _local_file(path)
    if path.stat().st_size > _MAX_ARCHIVE_BYTES:
        raise ValueError("archive exceeds compressed size limit")
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        if len(members) > _MAX_ZIP_MEMBERS or sum(info.file_size for info in members) > _MAX_ZIP_UNCOMPRESSED:
            raise ValueError("archive exceeds member count or uncompressed size limit")
        yield archive


def _read_member(archive: zipfile.ZipFile, name: str) -> bytes:
    info = archive.getinfo(name)
    if info.file_size > _MAX_MEMBER_BYTES:
        raise ValueError(f"archive member exceeds uncompressed size limit: {name}")
    if info.compress_type not in {zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED}:
        raise ValueError(f"unsupported compression for archive member: {name}")
    with archive.open(info) as stream:
        content = stream.read(_MAX_MEMBER_BYTES + 1)
    if len(content) > _MAX_MEMBER_BYTES:
        raise ValueError(f"archive member exceeds uncompressed size limit: {name}")
    return content


class _NoDTD(ET.TreeBuilder):
    def doctype(self, name: str, pubid: str | None, system: str | None) -> None:
        raise ValueError("DOCTYPE is not allowed in archive XML parts")


def _xml(archive: zipfile.ZipFile, name: str) -> ET.Element:
    return ET.fromstring(_read_member(archive, name), parser=ET.XMLParser(target=_NoDTD()))


def _tag(elem: ET.Element) -> str:
    return elem.tag.rsplit("}", 1)[-1]


def _elements(root: ET.Element, name: str) -> Iterator[ET.Element]:
    return (elem for elem in root.iter() if _tag(elem) == name)


def _archive_target(base: str, target: str) -> str | None:
    """Resolve a URI against a ZIP member's directory, never outside the ZIP root."""
    try:
        uri = urlsplit(target)
    except ValueError:
        return None
    if uri.scheme or uri.netloc or target.startswith("//"):
        return None
    path = unquote(uri.path)
    if not path or "\\" in path or "\0" in path:
        return None
    name = posixpath.normpath(path.lstrip("/") if path.startswith("/") else posixpath.join(base, path))
    return name if name not in {".", ".."} and not name.startswith("../") else None


def _paragraph(elem: ET.Element) -> str:
    bits = []
    # A text box can contain its own paragraphs. They are visited separately
    # by _paragraphs; do not traverse them again for each enclosing paragraph.
    stack = [iter(elem)]
    while stack:
        node = next(stack[-1], None)
        if node is None:
            stack.pop()
            continue
        name = _tag(node)
        if name == "t":
            bits.append(node.text or "")
        elif name in {"br", "cr"}:
            bits.append("\n")
        elif name == "tab":
            bits.append("\t")
        elif name != "p" and len(node):
            stack.append(iter(node))
    return "".join(bits).strip()


def _paragraphs(root: ET.Element) -> str:
    return "\n".join(text for elem in _elements(root, "p") if (text := _paragraph(elem)))


def extract_docx_text(path: PathLike) -> str:
    """Extract body paragraphs and table text in document order from a DOCX."""
    with _open_archive(path) as archive:
        return _paragraphs(_xml(archive, "word/document.xml"))


def _relationships(archive: zipfile.ZipFile, part: str) -> dict[str, str]:
    directory, filename = posixpath.split(part)
    rels = posixpath.join(directory, "_rels", filename + ".rels")
    if rels not in archive.NameToInfo:
        return {}
    return {
        elem.get("Id", ""): name for elem in _elements(_xml(archive, rels), "Relationship")
        if elem.get("TargetMode", "").casefold() != "external"
        and (name := _archive_target(directory, elem.get("Target", ""))) in archive.NameToInfo
    }


def _related_parts(archive: zipfile.ZipFile, part: str, item: str) -> Iterator[tuple[ET.Element, str]]:
    if part not in archive.NameToInfo:
        return
    relationships = _relationships(archive, part)
    seen = set()
    for elem in _elements(_xml(archive, part), item):
        ref = next((value for key, value in elem.attrib.items() if key.endswith("}id")), None)
        name = relationships.get(ref) if ref is not None else None
        if name is not None and name not in seen:
            seen.add(name)
            yield elem, name


def _numbered_parts(archive: zipfile.ZipFile, prefix: str) -> list[str]:
    pattern = re.compile(re.escape(prefix) + r"([0-9]+)\.xml")
    indices = [(m[1], name) for name in archive.NameToInfo if (m := pattern.fullmatch(name))]
    # Sort without converting possibly very long untrusted digit strings into ints.
    return [name for _, name in sorted(indices, key=lambda row: (len(row[0]), row[0]))]


def extract_pptx_slides(path: PathLike) -> list[str]:
    """Extract one text string per slide, in presentation order when available."""
    with _open_archive(path) as archive:
        slides = [name for _, name in _related_parts(archive, "ppt/presentation.xml", "sldId")]
        if not slides:
            slides = _numbered_parts(archive, "ppt/slides/slide")
        return [_paragraphs(_xml(archive, name)) for name in slides]


def _cell_string(elem: ET.Element) -> str:
    """Read plain or rich text, but not the optional phonetic guide."""
    return "".join(node.text or "" for child in elem if _tag(child) in {"r", "t"}
                   for node in _elements(child, "t"))


def _cell_value(cell: ET.Element, strings: list[str]) -> str:
    kind = cell.get("t")
    if kind == "inlineStr":
        inline = next((elem for elem in cell if _tag(elem) == "is"), None)
        return _cell_string(inline) if inline is not None else ""
    value = next((elem.text or "" for elem in cell if _tag(elem) == "v"), "")
    if kind == "s":
        try:
            index = int(value)
            return strings[index] if 0 <= index < len(strings) else ""
        except ValueError:
            return ""
    if kind == "b":
        return {"0": "FALSE", "1": "TRUE"}.get(value, value)
    return value


def extract_xlsx_sheets(path: PathLike) -> list[tuple[str, str]]:
    """Return (sheet name, tab-delimited text) in workbook order, using cached cell values."""
    with _open_archive(path) as archive:
        shared = "xl/sharedStrings.xml"
        strings = ([_cell_string(elem) for elem in _elements(_xml(archive, shared), "si")]
                   if shared in archive.NameToInfo else [])
        sheets = [(elem.get("name", "") or Path(name).stem, name)
                  for elem, name in _related_parts(archive, "xl/workbook.xml", "sheet")]
        if not sheets:
            sheets = [(Path(name).stem, name) for name in _numbered_parts(archive, "xl/worksheets/sheet")]
        result = []
        budget = _MAX_SHEET_TEXT_CHARS
        for title, name in sheets:
            lines = []
            for row in _elements(_xml(archive, name), "row"):
                values = []
                for cell in row:
                    if _tag(cell) != "c":
                        continue
                    value = _cell_value(cell, strings)
                    budget -= len(value) + 1
                    if budget < 0:
                        raise ValueError("spreadsheet exceeds extracted text size limit")
                    values.append(value)
                if any(values):
                    lines.append("\t".join(values))
            result.append((title, "\n".join(lines)))
        return result


class _ChapterHTML(HTMLParser):
    _BLOCKS = frozenset("address article blockquote br div dl dt dd h1 h2 h3 h4 h5 h6 hr li ol p pre section table td th tr ul".split())
    _IGNORED = frozenset({"script", "style", "template"})

    def __init__(self) -> None:
        super().__init__()
        self.body: list[str] = []
        self.title: list[str] = []
        self.heading: list[str] = []
        self.in_head = False
        self.in_title = False
        self.heading_tag: str | None = None
        self.ignored: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self._IGNORED:
            self.ignored.append(tag)
        if self.ignored:
            return
        if tag == "head":
            self.in_head = True
        elif tag == "title":
            self.in_title = True
        elif tag in self._BLOCKS:
            self.body.append("\n")
            if tag in {"h1", "h2", "h3"} and not self.heading:
                self.heading_tag = tag

    def handle_endtag(self, tag: str) -> None:
        if self.ignored:
            if tag == self.ignored[-1]:
                self.ignored.pop()
            return
        if tag == "head":
            self.in_head = False
        elif tag == "title":
            self.in_title = False
        elif tag in self._BLOCKS:
            self.body.append("\n")
        if tag == self.heading_tag:
            self.heading_tag = None

    def handle_data(self, data: str) -> None:
        if not self.ignored:
            if self.in_title:
                self.title.append(data)
            elif not self.in_head:
                text = re.sub(r"\s+", " ", data)
                self.body.append(text)
                if self.heading_tag:
                    self.heading.append(text)

    def result(self, fallback_title: str) -> tuple[str, str]:
        title = "".join(self.heading).strip() or " ".join("".join(self.title).split()) or fallback_title
        return title, "\n".join(line for raw in "".join(self.body).splitlines() if (line := raw.strip()))


def extract_epub_chapters(path: PathLike) -> list[tuple[str, str]]:
    """Return (title, visible text) for XHTML/HTML chapters in EPUB reading order."""
    with _open_archive(path) as archive:
        container = _xml(archive, "META-INF/container.xml")
        rootfile = next((item.get("full-path", "") for item in _elements(container, "rootfile")), "")
        package = _archive_target("", rootfile)
        if package is None:
            raise ValueError("EPUB container has no package document")
        opf = _xml(archive, package)
        manifest = {item.get("id"): item.get("href", "") for item in _elements(opf, "item")
                    if item.get("media-type", "application/xhtml+xml") in {"application/xhtml+xml", "text/html"}}
        chapters = []
        seen = set()
        for item in _elements(opf, "itemref"):
            href = manifest.get(item.get("idref"))
            name = _archive_target(posixpath.dirname(package), href) if href else None
            if name is None or name in seen or name not in archive.NameToInfo:
                continue
            seen.add(name)
            parser = _ChapterHTML()
            data = _read_member(archive, name)
            encoding = "utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
            parser.feed(data.decode(encoding, errors="replace"))
            parser.close()
            chapters.append(parser.result(Path(name).stem))
        return chapters


@dataclass(frozen=True)
class CompositeUnit:
    centering_bucket: Literal["image", "composite_vision", "folder_gist"]
    prompt_text: str
    image_paths: tuple[Path, ...]
    loc_start: float | None = None
    loc_end: float | None = None
    max_soft_tokens: int | None = None
    title: str | None = None


def build_standalone_image_unit(image_path: PathLike) -> CompositeUnit:
    """Keep standalone images free of filename and folder prompt wraps."""
    return CompositeUnit("image", _IMAGE_TOKEN, (Path(image_path),))


def build_caption_composite(caption_text: str, image_path: PathLike) -> CompositeUnit:
    """Use a semantic caption if it is present, otherwise keep the pure image."""
    if not (caption := caption_text.strip()):
        return build_standalone_image_unit(image_path)
    return CompositeUnit("composite_vision", f"{caption} {_IMAGE_TOKEN}", (Path(image_path),))


_ATX_HEADING = re.compile(r"^ {0,3}#{1,6}[ \t]+(.*?)(?:[ \t]+#+)?[ \t]*$")
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
_MD_INLINE = re.compile(
    r"\\[^\n]|(?<!`)(?P<code>`+)(?!`).*?(?<!`)(?P=code)(?!`)"
    r"|!\[(?P<alt>(?:\\.|[^\]\\\n])*)\]\([ \t]*"
    r"(?P<dest><[^<>\n]+>|(?:[^\s()<>]|\([^()\s]*\))+)"
    r"(?:[ \t]+(?:\"[^\"\n]*\"|'[^'\n]*'|\([^()\n]*\)))?[ \t]*\)"
)


def _markdown_sections(text: str) -> Iterator[tuple[str | None, str]]:
    heading = None
    lines: list[str] = []
    fence = ""
    for line in text.splitlines():
        marker = _FENCE.match(line)
        if fence:
            if marker and marker[1].startswith(fence) and not marker[2].strip():
                fence = ""
            continue
        if marker:
            fence = marker[1]
            continue
        if match := _ATX_HEADING.match(line):
            if lines:
                yield heading, "\n".join(lines)
            heading, lines = match[1], []
        lines.append(line)
    if lines:
        yield heading, "\n".join(lines)


def _markdown_image(
    destination: str, directory: Path, root: Path, image_eligible: Callable[[Path], bool] | None,
) -> Path | None:
    if destination.startswith("<"):
        destination = destination[1:-1]
    try:
        uri = urlsplit(unescape(destination))
        if uri.scheme or uri.netloc or destination.startswith("//") or not uri.path:
            return None
        name = unquote(uri.path)
        if "\\" in name or "\0" in name:
            return None
        candidate = directory / name
        if image_eligible is not None:
            # Normalize relative links lexically, then check the path we will use;
            # resolving first would hide symlinks from Watch's eligibility check.
            candidate = Path(os.path.abspath(candidate))
            if not candidate.is_relative_to(root) or not image_eligible(candidate):
                return None
        dest = candidate.resolve(strict=True)
        resolved_root = root if image_eligible is None else root.resolve(strict=True)
        if dest.is_relative_to(resolved_root) and (
            image_eligible is None or dest == candidate or image_eligible(dest)
        ):
            return _local_file(dest)
    except (OSError, ValueError):
        pass
    return None


def extract_markdown_composites(
    md_text: str, md_path: PathLike, *, root_dir: PathLike | None = None,
    image_eligible: Callable[[Path], bool] | None = None,
) -> list[CompositeUnit]:
    """Build one section/image composite per inline local Markdown image.

    Root defaults to the Markdown file's directory. Reject non-local or missing
    assets, dataless files, and paths resolving outside that root. If supplied,
    ``image_eligible`` must approve the absolute candidate before symlink resolution
    (and any changed target afterward). Do not read the Markdown file or the
    images. Reference-style syntax is not handled.
    """
    directory = Path(md_path).parent
    root = Path(root_dir) if root_dir is not None else directory
    if image_eligible is None:
        directory, root = directory.resolve(), root.resolve()
    else:
        directory, root = Path(os.path.abspath(directory)), Path(os.path.abspath(root))
    units = []
    for title, section in _markdown_sections(md_text):
        matches = [m for m in _MD_INLINE.finditer(section) if m["dest"] is not None]
        if not matches:
            continue
        parts = []
        offset = 0
        for match in matches:
            parts.extend((section[offset:match.start()], match["alt"]))
            offset = match.end()
        parts.append(section[offset:])
        prose = "".join(parts).strip()
        prompt = " ".join(filter(None, (prose, _IMAGE_TOKEN)))
        for match in matches:
            if path := _markdown_image(match["dest"], directory, root, image_eligible):
                units.append(CompositeUnit("composite_vision", prompt, (path,), title=title))
    return units


def build_folder_gist(
    visual_paths: Iterable[PathLike], *, folder_context: str = "", readme_head: str = "",
    max_thumbnails: int = 12, min_visuals: int = 4, max_soft_tokens: int = 70,
) -> CompositeUnit | None:
    """Describe up to 12 thumbnails (up to 70 soft tokens each), in caller order."""
    if max_thumbnails < 0 or min_visuals < 1 or max_soft_tokens <= 0:
        raise ValueError("invalid folder gist limits")
    cap = min(max_thumbnails, 12)
    readme = readme_head.strip()
    # Only consume enough inputs to determine eligibility and fill the gist.
    visuals = list(islice(visual_paths, max(cap, min_visuals if not readme else 0)))
    if not readme and len(visuals) < min_visuals:
        return None
    paths = tuple(Path(p) for p in visuals[:cap])
    prompt = " ".join(filter(None, (folder_context.strip(), readme, *([_IMAGE_TOKEN] * len(paths)))))
    return CompositeUnit("folder_gist", prompt, paths, max_soft_tokens=min(max_soft_tokens, 70))
