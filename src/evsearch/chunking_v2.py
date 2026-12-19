"""Structure-first v0.2 text chunking, with no filesystem or model I/O.

Locators are inclusive, 1-based input line numbers. An indivisible JSON record
may exceed the FastCDC ceiling rather than have its syntax sliced.
"""

from __future__ import annotations

import hashlib
import json
import re
from bisect import bisect_right
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import PurePosixPath

MIN_CHARS = 900
TARGET_CHARS = 1800
MAX_CHARS = 4000
NORMALIZATION = 2
LINE_SNAP_WINDOW = 300  # Bytes, as in Omni; the size gates count Unicode scalars.
HTML_RAW_LIMIT = 100_000  # 100 KB, measured on the input, not on rendered text.
_KEY_PREFIX = f"v2|cdc{MIN_CHARS}-{TARGET_CHARS}-{MAX_CHARS}|"

_SKIP_NAMES = frozenset({
    "tokenizer.json", "tokenizer_config.json", "package-lock.json", "bun.lock", "yarn.lock",
    "pnpm-lock.yaml", "uv.lock", "cargo.lock", "id_rsa", "id_ed25519", ".npmrc", ".netrc",
})
_SKIP_SUFFIXES = (".min.js", ".min.mjs", ".min.css", ".pem", ".p12", ".pfx", ".kdbx", ".m4p")
_CODE_SUFFIXES = frozenset({
    ".py", ".pyi", ".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx", ".mts", ".cts", ".rs", ".swift",
    ".c", ".cc", ".cpp", ".h", ".hpp", ".java", ".go", ".php", ".rb", ".cs", ".kt",
})
_SAVED_HTML = re.compile(
    r"<!--\s*(?:saved from url\b|singlefile\b|page saved with singlefile\b)|"
    r"<meta\b[^>]*\bname\s*=\s*['\"]?(?:savepage-url|scrapbook-source)\b",
    re.IGNORECASE,
)


def should_skip_path(
    rel_path: str | PurePosixPath, *, scope: str = "personal", allow_keynote_suffix: bool = False,
) -> bool:
    """Check filename rules; deferring `.key` alone does not authorize reading its text."""
    path = PurePosixPath(rel_path)
    name = path.name.lower()
    parents = tuple(part.lower() for part in path.parts[:-1])
    return (
        name in _SKIP_NAMES or name.startswith(".env") or name.endswith(_SKIP_SUFFIXES)
        or (name.endswith(".key") and not allow_keynote_suffix)
        or any(pair == ("gen", "schemas") for pair in zip(parents, parents[1:]))
        or (scope == "code" and name.partition(".")[0] in {"license", "notice"})
    )


@dataclass(frozen=True, slots=True)
class TextChunk:
    """Pure-text chunk with fields for StoreV2.ChunkInput and its embedding prompt."""

    chunk_index: int
    chunk_key: str
    rel_path: str
    breadcrumb: str
    body: str
    formatted_text: str
    loc_start: int
    loc_end: int


# Gear table and normalized UTF-8 scan adapted from Apache-2.0 Omni ContentChunker:
# https://github.com/hanxiao/omni-macos/blob/a754f12ca1a1ec70ea06464a17bf88f040ba8dd3/Sources/OmniKit/ContentChunker.swift
_U64_MASK = (1 << 64) - 1
_HASH_BITS = TARGET_CHARS.bit_length() - 1
_STRICT_MASK = (1 << (_HASH_BITS + NORMALIZATION)) - 1
_LAX_MASK = (1 << (_HASH_BITS - NORMALIZATION)) - 1


def _splitmix64_gear() -> tuple[int, ...]:
    table = []
    state = 0
    for _ in range(256):
        state = (state + 0x9E3779B97F4A7C15) & _U64_MASK
        z = ((state ^ (state >> 30)) * 0xBF58476D1CE4E5B9) & _U64_MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _U64_MASK
        table.append(z ^ (z >> 31))
    return tuple(table)


_GEAR = _splitmix64_gear()


def fastcdc_spans(text: str) -> Iterator[tuple[int, int]]:
    """Yield zero-overlap Python string offsets; hash bytes, count scalars.

    As in Omni, try to snap forward to a nearby LF. Unlike Omni's soft
    line-snap ceiling, keep that snap inside this indexer's hard MAX_CHARS.
    The final tail can be shorter than MIN_CHARS.
    """
    start = 0
    ascii_only = text.isascii()
    while len(text) - start > MIN_CHARS:
        floor = start + MIN_CHARS
        limit = min(start + MAX_CHARS, len(text))
        cut = limit
        gear_hash = 0
        # Omni starts the scan after the leading byte of the MIN_CHARS-th scalar.
        if not ascii_only:
            for byte in text[floor - 1].encode()[1:]:
                gear_hash = ((gear_hash << 1) + _GEAR[byte]) & _U64_MASK
        for pos in range(floor, limit):
            scalar = text[pos]
            encoded = scalar.encode() if not ascii_only else None
            first = ord(scalar) if encoded is None else encoded[0]
            gear_hash = ((gear_hash << 1) + _GEAR[first]) & _U64_MASK
            mask = _STRICT_MASK if pos - start < TARGET_CHARS else _LAX_MASK
            if gear_hash & mask == 0:
                cut = pos
                break
            if encoded is not None:
                for byte in encoded[1:]:
                    gear_hash = ((gear_hash << 1) + _GEAR[byte]) & _U64_MASK
        newline = text.find("\n", cut, min(limit, cut + LINE_SNAP_WINDOW))
        if newline != -1 and (ascii_only or len(text[cut:newline].encode()) < LINE_SNAP_WINDOW):
            cut = newline + 1
        yield start, cut
        start = cut
    if start < len(text):
        yield start, len(text)


# All structural spans refer to a view of the text. For lossy views (HTML and
# collapsed logs), each view line remembers the inclusive original line range.
_Row = tuple[str, int, int]


class _Source:
    def __init__(self, text: str, origins: list[tuple[int, int]] | None = None) -> None:
        self.text = text
        self.origins = origins
        self.starts = [0, *(m.end() for m in re.finditer("\n", text) if m.end() < len(text))]

    @classmethod
    def rendered(cls, rows: Iterable[_Row]) -> _Source:
        parts, origins = [], []
        for text, first, last in rows:
            parts.append(text + "\n")
            origins.append((first, last))
        return cls("".join(parts), origins)

    def lines(self) -> Iterator[tuple[int, int, str]]:
        for i, start in enumerate(self.starts, 1):
            end = self.starts[i] if i < len(self.starts) else len(self.text)
            yield start, end, self.text[start:end]

    def location(self, start: int, end: int) -> tuple[int, int]:
        first = bisect_right(self.starts, start)
        last = bisect_right(self.starts, end - 1)
        if self.origins is not None:
            return self.origins[first - 1][0], self.origins[last - 1][1]
        return first, last


@dataclass(frozen=True, slots=True)
class _Span:
    start: int
    end: int
    breadcrumb: str = ""
    section: int = 0


_HEADING = re.compile(r"^ {0,3}(#{1,4})(?:[ \t]+(.*)|[ \t]*)$")
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")


def _paragraphs(source: _Source, *, headings: bool) -> Iterator[_Span]:
    start = section = 0
    stack: list[tuple[int, str]] = []
    breadcrumb = ""
    fence = ""
    has_content = False
    for left, right, line in source.lines():
        line = line.rstrip("\r\n")
        marker = _FENCE.match(line) if headings else None
        if marker:
            run, rest = marker.groups()
            if not fence and (run[0] == "~" or "`" not in rest):
                fence = run
                has_content = True
                continue
            if fence and run.startswith(fence) and not rest.strip():
                fence = ""
                continue
        if fence:
            continue
        heading = _HEADING.fullmatch(line) if headings else None
        if heading:
            if source.text[start:left].strip():
                yield _Span(start, left, breadcrumb, section)
            level = len(heading[1])
            title = re.sub(r"(?:^|[ \t])#+[ \t]*$", "", heading[2] or "").strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            if title:
                stack.append((level, title))
            breadcrumb = " > ".join(name for _, name in stack)
            start = section = left
            has_content = False
        elif line.strip():
            has_content = True
        elif has_content:
            yield _Span(start, right, breadcrumb, section)
            start = right
            has_content = False
    if source.text[start:].strip():
        yield _Span(start, len(source.text), breadcrumb, section)


_DECL = re.compile(
    r"^(?:(?:export|default|async|pub(?:\([^)]*\))?|unsafe|declare|abstract)\s+)*"
    r"(?:(?:def|class|function|fn|struct)\s+|function\s*\*\s*)([^\W\d][\w$]*|\$[\w$]*)"
)
_IMPL = re.compile(r"^(?:unsafe\s+)?impl(?:<[^>]*>)?\s+([^\r\n{]+)")
_EXPORT = re.compile(r"^export\b(?:\s+(?:const|let|var|type|interface|enum|namespace))?"
                     r"(?:\s+([\w$]+))?")
_STRING_TOKENS = r'''"(?:\\[\s\S]|[^"\\\n])*"|'(?:\\[\s\S]|[^'\\\n])*' '''.strip()
_PY_LEX = re.compile(r'''"""(?:\\[\s\S]|[^\\])*?"""|''' + r"'''(?:\\[\s\S]|[^\\])*?'''|"
                     + _STRING_TOKENS + r"|#[^\n]*|[()\[\]{}]")
_CODE_LEX = re.compile(r"/\*[\s\S]*?(?:\*/|\Z)|//[^\n]*|`(?:\\[\s\S]|[^`\\])*`|"
                       + _STRING_TOKENS + r"|[()\[\]{}]")


def _code_blocks(source: _Source, suffix: str) -> Iterator[_Span]:
    # A lightweight lexical boundary detector, not a file validity check.
    python = suffix in {".py", ".pyi"}
    tokens = iter((_PY_LEX if python else _CODE_LEX).finditer(source.text))
    token = next(tokens, None)
    braces = 0
    start = 0
    name = ""
    for left, right, line in source.lines():
        in_literal = token is not None and token.start() < left < token.end()
        if not braces and not in_literal and (not python or line == line.lstrip(" \t")):
            line = line.lstrip()
            decl, impl, export = _DECL.match(line), _IMPL.match(line), _EXPORT.match(line)
            symbol = (decl[1] if decl else f"impl {impl[1].strip()}" if impl
                      else (export[1] or "export") if export else "")
            if symbol:
                if source.text[start:left].strip():
                    yield _Span(start, left, name)
                start, name = left, symbol
        while token is not None and token.end() <= right:
            value = token[0]
            if len(value) == 1:
                if value in "([{":
                    braces += 1
                elif value in ")]}":
                    braces = max(0, braces - 1)
            token = next(tokens, None)
    if source.text[start:].strip():
        yield _Span(start, len(source.text), name)


_JSON_WS = re.compile(r"[ \t\r\n]*")


def _json_records(source: _Source) -> tuple[Iterable[_Span], bool]:
    """Parse top-level array elements without reserializing their source text."""
    text = source.text
    whole = [_Span(0, len(text))]
    start = _JSON_WS.match(text).end()
    if not text.startswith("[", start):
        return whole, False  # A top-level object/scalar is one record.
    pos = _JSON_WS.match(text, start + 1).end()
    if text.startswith("]", pos):
        return whole, False
    decode = json.JSONDecoder().raw_decode
    records = []
    try:
        while True:
            _, end = decode(text, pos)
            records.append(_Span(pos, end))
            pos = _JSON_WS.match(text, end).end()
            if text.startswith("]", pos) and _JSON_WS.match(text, pos + 1).end() == len(text):
                return records, True
            if not text.startswith(",", pos):
                return whole, False
            pos = _JSON_WS.match(text, pos + 1).end()
    except (ValueError, RecursionError):
        return whole, False  # Never publish a partial parse or slice a malformed key.


_TIMESTAMP = re.compile(
    r"^[ \t]*\[?(?:\d{4}-\d{2}-\d{2}[Tt ]\d{2}:\d{2}:\d{2}|"
    r"[A-Z][a-z]{2}[ \t]+\d{1,2}[ \t]+\d{2}:\d{2}:\d{2}|\d{2}:\d{2}:\d{2})"
    r"(?:[.,]\d+)?(?:[Zz]|[+-]\d{2}:?\d{2})?(?:\]|(?=[ \t]|$))[ \t]*"
)
_TRACE_LINE = re.compile(r"^(?:Traceback\b|Caused by:|Suppressed:|at\s+|goroutine \d+ \[|"
                         r"During handling of the above exception|The above exception was the direct cause)")
_EXCEPTION = re.compile(r"^(?:\w+\.)*\w*(?:Error|Exception|ExceptionGroup|Interrupt|Exit)(?::|$)")
_LOG_LEVEL = re.compile(r"^(?:ERROR|WARN|FATAL)\b")


def _log_events(text: str) -> Iterator[list[_Row]]:
    event: list[_Row] = []
    blanks: list[_Row] = []
    for number, line in enumerate(_Source(text).lines(), 1):
        content = line[2].rstrip("\r\n")
        row = (content, number, number)
        if not content.strip():
            blanks.append(row)
            continue
        continuation = event and not _TIMESTAMP.match(content) and (
            content.startswith((" ", "\t")) or _TRACE_LINE.match(content)
            or (_EXCEPTION.match(content) and (
                len(event) > 1 or _TIMESTAMP.match(event[0][0]) or _LOG_LEVEL.match(event[0][0])
            ))
        )
        if continuation:
            event.extend(blanks)
            event.append(row)
        else:
            if event:
                yield event
            if blanks:  # Blank lines outside a trace interrupt a duplicate run.
                yield blanks
            event = [row]
        blanks = []
    if event:
        yield event


def _collapsed_logs(text: str) -> tuple[_Source, list[_Span]]:
    rows: list[_Row] = []
    spans: list[_Span] = []
    offset = 0

    def emit(event: list[_Row], count: int, last: int) -> None:
        nonlocal offset
        start = offset
        for i, (line, first, end) in enumerate(event):
            if i == 0 and count > 1:
                line += f" [×{count}]"
            rows.append((line, first, last if i == len(event) - 1 else end))
            offset += len(line) + 1
        # Group whole traces in tier 1. If tier 2 must split an oversized
        # trace, keep its header in the prompt for every fragment, not in the body.
        header = event[0][0].strip()[:200] if len(event) > 1 and offset - start > MAX_CHARS else ""
        spans.append(_Span(start, offset, header))

    previous: list[_Row] = []
    prev_key: tuple[str, ...] = ()
    count = last = 0
    for event in _log_events(text):
        if not event[0][0].strip():
            if previous:
                emit(previous, count, last)
                previous, prev_key = [], ()
            for row in event:
                rows.append(row)
                offset += len(row[0]) + 1
            continue
        key = tuple(_TIMESTAMP.sub("", line, count=1) for line, _, _ in event)
        if key == prev_key:
            count += 1
        else:
            if previous:
                emit(previous, count, last)
            previous, prev_key, count = event, key, 1
        last = event[-1][2]
    if previous:
        emit(previous, count, last)
    return _Source.rendered(rows), spans


_HTML_IGNORED = frozenset({"script", "style", "svg"})
_HTML_BLOCKS = frozenset({"p", "div", "article", "section", "main", "blockquote", "pre", "ul", "ol", "table"})
_HTML_HEADINGS = frozenset(f"h{n}" for n in range(1, 7))
_DATA_URI = re.compile(r"\bdata:[^\s<>\"']+", re.IGNORECASE)


class _HTMLText(HTMLParser):
    """Render searchable text only; no page execution, loading, or network access."""

    def __init__(self) -> None:
        super().__init__()
        self.rows: list[_Row] = []
        self.parts: list[str] = []
        self.first = self.last = 0
        self.ignored: list[str] = []
        self.links: list[str] = []

    def _emit(self, text: str, first: int, last: int | None = None) -> None:
        self.parts.append(text)
        if text.strip():
            self.first = self.first or first
            self.last = last if last is not None else first

    def _finish_line(self, *, paragraph: bool = False) -> None:
        line = " ".join("".join(self.parts).split())
        if line:
            self.rows.append((line, self.first, self.last))
        if paragraph and self.rows and self.rows[-1][0]:
            last = self.rows[-1][2]
            self.rows.append(("", last, last))
        self.parts.clear()
        self.first = self.last = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _HTML_IGNORED:
            self.ignored.append(tag)
        if self.ignored:
            return
        first, _ = self.getpos()
        last = first + (self.get_starttag_text() or "").count("\n")
        if tag in _HTML_BLOCKS or tag in _HTML_HEADINGS or tag in {"li", "tr", "br", "hr"}:
            self._finish_line(paragraph=tag in _HTML_BLOCKS or tag in _HTML_HEADINGS)
        if tag in _HTML_HEADINGS:
            self._emit("#" * int(tag[1]) + " ", first, last)
        elif tag in {"li", "tr"}:
            self._emit("- " if tag == "li" else "| ", first, last)
        elif tag == "img":
            alt = _DATA_URI.sub("", dict(attrs).get("alt") or "")
            if alt.strip():
                self._emit(f"![{alt}]", first, last)
        elif tag == "a":
            href = (dict(attrs).get("href") or "").strip()
            scheme = re.sub(r"[\s\x00-\x1f]+", "", href.partition(":")[0]).lower()
            href = "" if scheme in {"data", "javascript", "vbscript"} else href
            self.links.append(href)
            if href:
                self._emit("[", first, last)

    def handle_endtag(self, tag: str) -> None:
        if self.ignored:
            if tag == self.ignored[-1]:
                self.ignored.pop()
            return
        line, _ = self.getpos()
        if tag in _HTML_BLOCKS or tag in _HTML_HEADINGS:
            self._finish_line(paragraph=True)
        elif tag in {"li", "tr"}:
            self._finish_line()
        elif tag in {"td", "th"}:
            self._emit(" | ", line)
        elif tag == "a" and self.links:
            href = self.links.pop()
            if href:
                self._emit(f"]({href})", line)

    def handle_data(self, data: str) -> None:
        if not self.ignored:
            line, _ = self.getpos()
            self._emit(_DATA_URI.sub("", data), line, line + data.count("\n"))

    def source(self) -> _Source:
        self._finish_line()
        while self.rows and not self.rows[-1][0]:
            self.rows.pop()
        return _Source.rendered(self.rows)


def _merge_blocks(
    blocks: Iterable[_Span], *, overhead: int = 0, merge_symbols: bool = False,
) -> Iterator[_Span]:
    pending: _Span | None = None
    for block in blocks:
        if (pending is not None and pending.section == block.section
                and block.end - pending.start + overhead <= TARGET_CHARS):
            name = pending.breadcrumb
            if merge_symbols and block.breadcrumb:
                name = f"{name}, {block.breadcrumb}" if name else block.breadcrumb
            pending = _Span(pending.start, block.end, name, block.section)
        else:
            if pending is not None:
                yield pending
            pending = block
    if pending is not None:
        yield pending


def chunk_text(
    text: str, rel_path: str | PurePosixPath, *, model_id: str, dim: int,
    scope: str = "personal", saved_html: bool = False, size_bytes: int | None = None,
    verified_iwork: bool = False,
) -> list[TextChunk]:
    """Chunk decoded input by its path role and build the exact embedding prompts.

    Set ``saved_html`` for exports/reports with no recognizable save-tool marker.
    ``size_bytes`` is the original HTML size if known, otherwise use UTF-8 size.
    Call ``should_skip_path`` separately to avoid reading excluded artifacts.
    Set ``verified_iwork`` only for already-extracted text from a verified iWork document.
    """
    if should_skip_path(rel_path, scope=scope, allow_keynote_suffix=verified_iwork) or not text.strip():
        return []
    path = PurePosixPath(rel_path)
    label = path.as_posix()
    suffix = path.suffix.lower()
    array = False
    code = suffix in _CODE_SUFFIXES
    if suffix in {".htm", ".html", ".xhtml"}:
        small = (size_bytes < HTML_RAW_LIMIT if size_bytes is not None
                 else len(text) < HTML_RAW_LIMIT and len(text.encode()) < HTML_RAW_LIMIT)
        if scope == "code" and small and not saved_html and not _SAVED_HTML.search(text):
            source = _Source(text)
            blocks = [_Span(0, len(text))]  # Authored templates remain raw markup.
        else:
            parser = _HTMLText()
            parser.feed(text)
            parser.close()
            source = parser.source()
            blocks = _paragraphs(source, headings=True)
    elif suffix == ".log":
        source, blocks = _collapsed_logs(text)
    else:
        source = _Source(text)
        if suffix == ".json":
            blocks, array = _json_records(source)
        elif suffix in {".jsonl", ".ndjson"}:
            blocks = (_Span(a, b) for a, b, line in source.lines() if line.strip())
        elif code:
            blocks = _code_blocks(source, suffix)
        else:
            blocks = _paragraphs(source, headings=suffix in {".md", ".markdown", ".mdx", ".txt"})

    chunks: list[TextChunk] = []
    for block in _merge_blocks(blocks, overhead=2 if array else 0, merge_symbols=code):
        raw = source.text[block.start:block.end]
        # Keep small array records valid JSON and preserve their existing keys.
        # Oversized records are raw text fragments, not synthetic JSON arrays.
        oversized = len(raw) + (2 if array else 0) > MAX_CHARS
        splits = fastcdc_spans(raw) if oversized else ((0, len(raw)),)
        title = f"{label} > {block.breadcrumb}" if block.breadcrumb else label
        key_seed = hashlib.sha256(f"{_KEY_PREFIX}{model_id}|d{dim}|title: {title} | text: ".encode())
        for left, right in splits:
            body = raw[left:right]
            if array and not oversized:
                body = f"[{body}]"
            key = key_seed.copy()
            key.update(body.encode())
            first, last = source.location(block.start + left, block.start + right)
            chunks.append(TextChunk(
                len(chunks), key.hexdigest()[:32], label, block.breadcrumb, body,
                f"title: {title} | text: {body}", first, last,
            ))
    return chunks
