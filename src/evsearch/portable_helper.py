"""In-process stand-in for the native macOS helper, shared by Windows and Linux.

It offers the same methods as :class:`evsearch.macos_helper.HelperClient`, so
Watch can use any of them:

* PDFs: pypdfium2 (Apache-2.0/BSD, the PDFium engine in Chrome and Edge)
  for page counts, text, an artwork hint and rendering at <= 144 DPI.
* OCR: the first engine in a platform's :class:`OcrChain` that loads. With
  none, OCR returns an empty string so files are indexed without OCR text
  instead of failing.
* HTML: a headless Chromium-family browser (Edge, Chrome, Chromium) with
  scripts disabled, a fresh profile and every network request sent to a dead
  proxy and an unresolvable host, mirroring the macOS helper's WebKit rules.
* Telemetry: a function the platform client passes in.

:mod:`evsearch.windows_helper` and :mod:`evsearch.linux_helper` add only what
differs: where the browser lives, which OCR engines to try, and telemetry.
Nothing is imported or launched until a client is used.
"""

from __future__ import annotations

import html
import os
import re
import shutil
import subprocess
import tempfile
import time
import uuid
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

from . import fs_guards
from .macos_helper import (
    DEFAULT_PDF_RENDER_EDGE,
    MAX_HTML_RENDER_BYTES,
    MAX_PDF_RENDER_EDGE,
    PdfPageInfo,
    SystemTelemetry,
    _absolute,
    _local_file,
    _positive_int,
)

_MAX_PIXELS_PER_POINT = 2.0  # 144 DPI at 72 points per inch, as on macOS.
_PDF_PAINTED_PATH_THRESHOLD = 8
VIEWPORT = (1280, 900)
# A headless Chromium needs more than WebKit's 3 s to start cold.
_BROWSER_TIMEOUT_FLOOR = 15.0
_OCR_TIMEOUT = 60.0

# pypdfium2 page object types (FPDF_PAGEOBJ_*).
_OBJ_PATH, _OBJ_IMAGE, _OBJ_SHADING, _OBJ_FORM = 2, 3, 4, 5

OcrEngine = Callable[[Path, str], str]


def find_browser(candidates: Iterable[Path] = (), names: Sequence[str] = ()) -> Path | None:
    """``EVSEARCH_HTML_BROWSER`` if set, else the first existing candidate, else the first name on PATH."""
    override = os.environ.get("EVSEARCH_HTML_BROWSER")
    if override:
        return Path(override) if Path(override).is_file() else None
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    for name in names:
        if found := shutil.which(name):
            return Path(found)
    return None


def browser_command(browser: Path, html: Path, png: Path, profile: Path, *, height: int,
                    extra_args: Sequence[str] = ()) -> list[str]:
    """Headless screenshot command with no network access.

    Pass a page made by :func:`script_free_copy`, which turns scripts off.
    """
    width = VIEWPORT[0]
    return [
        str(browser),
        "--headless=new",
        "--disable-gpu",
        "--hide-scrollbars",
        "--mute-audio",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-extensions",
        "--disable-sync",
        "--disable-background-networking",
        "--disable-component-update",
        "--disable-default-apps",
        "--disable-features=Translate,MediaRouter,OptimizationHints,AutofillServerCommunication",
        # Scripts are switched off by the page copy's Content-Security-Policy, not by
        # --blink-settings=scriptEnabled=false: current headless Chrome and Edge exit
        # cleanly without writing a screenshot when that setting is on.
        # Every hostname fails to resolve; IP literals go to a dead local proxy.
        "--host-resolver-rules=MAP * ~NOTFOUND",
        "--proxy-server=http://127.0.0.1:9",
        "--proxy-bypass-list=<-loopback>",
        *extra_args,
        f"--user-data-dir={profile}",
        f"--window-size={width},{height}",
        f"--screenshot={png}",
        html.as_uri(),
    ]


_SCRIPT_POLICY = (
    "script-src 'none'; object-src 'none'; worker-src 'none'; frame-src 'none'; "
    "connect-src 'none'; form-action 'none'"
)
_LEADING_DOCTYPE = re.compile(rb"\A(\s*<!doctype[^>]*>)", re.IGNORECASE)


def script_free_copy(source: Path, destination: Path) -> Path:
    """Write ``source`` to ``destination`` with scripts blocked by a CSP meta tag.

    The tag goes first (after any doctype, so the page keeps its rendering
    mode), where the page cannot run anything before it. A ``<base>`` tag keeps
    relative images and stylesheets resolving next to the original file.
    """
    data = source.read_bytes()
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        data = data.decode("utf-16").encode("utf-8")
    bom = b""
    if data.startswith(b"\xef\xbb\xbf"):
        bom, data = data[:3], data[3:]
    base = source.parent.as_uri().rstrip("/") + "/"
    tags = (
        f'<meta http-equiv="Content-Security-Policy" content="{_SCRIPT_POLICY}">'
        f'<base href="{html.escape(base, quote=True)}">'
    ).encode("ascii", "xmlcharrefreplace")
    match = _LEADING_DOCTYPE.match(data)
    head = match.group(1) if match else b""
    destination.write_bytes(bom + head + tags + data[len(head):])
    return destination


def _has_pdf_artwork(page: Any) -> bool:
    """Best-effort hint matching the macOS helper: images, shadings, forms or >= 8 paths."""
    paths = 0
    for obj in page.get_objects(max_depth=1):
        if obj.type in (_OBJ_IMAGE, _OBJ_SHADING, _OBJ_FORM):
            return True
        if obj.type == _OBJ_PATH:
            paths += 1
            if paths >= _PDF_PAINTED_PATH_THRESHOLD:
                return True
    return False


def _pixel_size(width: float, height: float, max_edge: int) -> tuple[float, int, int]:
    limit = float(min(max_edge, MAX_PDF_RENDER_EDGE))
    scale = min(_MAX_PIXELS_PER_POINT, limit / max(width, height))
    return scale, max(1, int(min(limit, -(-width * scale // 1)))), max(1, int(min(limit, -(-height * scale // 1))))


def _blank(image: Any) -> bool:
    extrema = image.convert("L").getextrema()
    return extrema[0] == extrema[1]


# --- OCR engines -----------------------------------------------------------------

def rapidocr_engine() -> OcrEngine:
    """RapidOCR (PaddleOCR models on ONNX Runtime), from either of its PyPI packages."""
    try:
        from rapidocr_onnxruntime import RapidOCR  # type: ignore[import-not-found]

        engine = RapidOCR()

        def legacy(path: Path, level: str) -> str:
            result, _ = engine(str(path))
            return "\n".join(line[1] for line in (result or []))

        return legacy
    except ImportError:
        from rapidocr import RapidOCR  # type: ignore[import-not-found,no-redef]

        engine = RapidOCR()

        def current(path: Path, level: str) -> str:
            return "\n".join(engine(str(path)).txts or ())

        return current


def tesseract_engine(binary: str | None = None) -> OcrEngine:
    """The ``tesseract`` command (packaged by every Linux distribution), on a PNG or JPEG.

    ``TESSERACT_LANGS`` (for example ``eng+por``) picks the language packs; the
    default is Tesseract's own (``eng``).
    """
    found = binary or shutil.which("tesseract")
    if not found:
        raise FileNotFoundError("tesseract is not installed")
    langs = os.environ.get("TESSERACT_LANGS", "").strip()

    def run(path: Path, level: str) -> str:
        # --psm 3 (automatic layout) for accurate, 11 (sparse text) suits screenshots fast.
        command = [found, str(path), "stdout", "--psm", "3" if level == "accurate" else "11"]
        if langs:
            command += ["-l", langs]
        result = subprocess.run(
            command, stdin=subprocess.DEVNULL, capture_output=True, timeout=_OCR_TIMEOUT, check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if result.returncode != 0:
            message = result.stderr.decode("utf-8", "replace").strip().splitlines()
            raise RuntimeError(f"tesseract failed: {message[-1] if message else result.returncode}")
        lines = result.stdout.decode("utf-8", "replace").splitlines()
        return "\n".join(line.rstrip() for line in lines if line.strip())

    return run


class OcrChain:
    """Use the first engine whose factory loads; never raise when none is installed.

    ``factories`` are ``(name, factory)`` pairs tried in order on first use. A
    factory raises (usually ImportError or FileNotFoundError) when its engine is
    missing. ``name`` is then the chosen engine's name, or ``"none"``.
    """

    def __init__(self, factories: Sequence[tuple[str, Callable[[], OcrEngine]]]) -> None:
        self._factories = tuple(factories)
        self._engine: OcrEngine | None = None
        self.name = "none"
        self._probed = False

    def _probe(self) -> None:
        self._probed = True
        for name, factory in self._factories:
            try:
                self._engine = factory()
            except Exception:  # noqa: BLE001 - optional dependency or engine without data
                continue
            self.name = name
            return

    def __call__(self, path: Path, level: str = "fast") -> str:
        if not self._probed:
            self._probe()
        return self._engine(path, level) if self._engine is not None else ""


# --- the client --------------------------------------------------------------------

_SCREENSHOT_SETTLE = 5.0


def _complete_png(path: Path) -> bool:
    """True once the browser has finished writing the PNG (its IEND chunk is in place)."""
    try:
        with open(path, "rb") as handle:
            if handle.read(8) != b"\x89PNG\r\n\x1a\n":
                return False
            handle.seek(-12, os.SEEK_END)
            return handle.read(12)[4:8] == b"IEND"
    except OSError:
        return False


def _no_screenshot_message(browser: Path, returncode: int, stderr: bytes | None) -> str:
    """Say why the browser wrote nothing, with the last lines it printed."""
    lines = [line.strip() for line in (stderr or b"").decode("utf-8", "replace").splitlines() if line.strip()]
    message = f"{browser.name} produced no screenshot (exit code {returncode})"
    if any("sandbox" in line.casefold() for line in lines):
        message += ("; its sandbox could not start. Allow unprivileged user namespaces for it, "
                    "or set EVSEARCH_BROWSER_NO_SANDBOX=1 on a machine you trust")
    if lines:
        message += ": " + " | ".join(lines[-3:])[-600:]
    return message


class InProcessHelperClient:
    """Drop-in for ``HelperClient``; work runs in this process.

    Subclasses set ``platform_name``, ``browser_hint`` and implement
    ``_default_ocr``, ``_default_telemetry`` and ``_find_browser``.
    """

    platform_name = "in-process"
    browser_hint = "a Chromium-family browser (Edge, Chrome or Chromium)"

    def __init__(self, *, ocr: OcrEngine | None = None,
                 telemetry_fn: Callable[[], SystemTelemetry] | None = None,
                 browser: Path | None = None) -> None:
        self._ocr = ocr if ocr is not None else self._default_ocr()
        self._telemetry_fn = telemetry_fn
        self._browser = browser
        self._entered = False
        self._pdfium: Any = None

    # Platform hooks.
    def _default_ocr(self) -> OcrEngine:
        return OcrChain(())

    def _default_telemetry(self) -> SystemTelemetry:
        raise NotImplementedError

    def _find_browser(self) -> Path | None:
        return find_browser()

    def _browser_args(self) -> Sequence[str]:
        return ()

    def _popen_flags(self) -> int:
        return 0

    def __enter__(self) -> InProcessHelperClient:
        if self._entered:
            raise RuntimeError(f"{self.platform_name} helper is already running")
        try:
            import pypdfium2 as pdfium
        except ImportError as exc:  # Watch treats a missing helper as optional.
            raise FileNotFoundError("pypdfium2 is not installed; PDF and HTML pages are skipped") from exc
        self._pdfium = pdfium
        self._entered = True
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._entered = False

    def _require(self) -> None:
        if not self._entered:
            raise RuntimeError(
                f"{self.platform_name} helper is not running; use {type(self).__name__} as a context manager"
            )

    def ping(self) -> bool:
        self._require()
        return True

    def telemetry(self) -> SystemTelemetry:
        self._require()
        return self._telemetry_fn() if self._telemetry_fn is not None else self._default_telemetry()

    def preflight(self, paths: Iterable[fs_guards.PathLike]) -> dict[str, dict[str, Any]]:
        self._require()
        results: dict[str, dict[str, Any]] = {}
        for path in paths:
            key = os.fspath(path)
            try:
                with os.scandir(key) as entries:
                    next(entries, None)
                results[key] = {"readable": True, "errno": None}
            except OSError as exc:
                results[key] = {"readable": False, "errno": exc.errno}
        return results

    def ocr_image(self, path: fs_guards.PathLike, *, level: str = "fast") -> str:
        self._require()
        if not isinstance(level, str) or level not in {"fast", "accurate"}:
            raise ValueError("OCR level must be fast or accurate")
        path, _ = _local_file(path)
        return self._ocr(path, level)

    # --- PDF -----------------------------------------------------------------

    def _document(self, path: Path) -> Any:
        try:
            return self._pdfium.PdfDocument(str(path))
        except self._pdfium.PdfiumError as exc:
            raise RuntimeError(f"could not open PDF (or it is password protected): {exc}") from exc

    def _page(self, document: Any, page_number: int) -> Any:
        count = len(document)
        if not 1 <= page_number <= count:
            raise RuntimeError(f"page_number out of range (PDF has {count} pages)")
        return document[page_number - 1]

    def pdf_page_count(self, pdf_path: fs_guards.PathLike) -> int:
        self._require()
        path, _ = _local_file(pdf_path)
        document = self._document(path)
        try:
            return len(document)
        finally:
            document.close()

    def extract_pdf_page(self, pdf_path: fs_guards.PathLike, page_number: int) -> PdfPageInfo:
        self._require()
        page_number = _positive_int(page_number, "page_number")
        path, _ = _local_file(pdf_path)
        document = self._document(path)
        try:
            page = self._page(document, page_number)
            textpage = page.get_textpage()
            try:
                text = textpage.get_text_bounded()
            finally:
                textpage.close()
            artwork = _has_pdf_artwork(page)
            page.close()
            return PdfPageInfo(page_number=page_number, text=text.replace("\r\n", "\n"), has_visual_layout=artwork)
        finally:
            document.close()

    def render_pdf_page(
        self,
        pdf_path: fs_guards.PathLike,
        page_number: int,
        out_dir: fs_guards.PathLike,
        *,
        max_edge: int = DEFAULT_PDF_RENDER_EDGE,
    ) -> Path:
        """Render one 1-based page at up to 144 DPI and at most 2048 px per side."""
        self._require()
        page_number = _positive_int(page_number, "page_number")
        max_edge = _positive_int(max_edge, "max_edge")
        path, _ = _local_file(pdf_path)
        output = _absolute(out_dir)
        document = self._document(path)
        try:
            page = self._page(document, page_number)
            width, height = page.get_size()  # Points, rotation already applied.
            if not (width > 0 and height > 0):
                raise RuntimeError("invalid PDF page bounds")
            scale, pixels_wide, pixels_high = _pixel_size(width, height, max_edge)
            bitmap = page.render(scale=scale, fill_color=(255, 255, 255, 255), may_draw_forms=True)
            image = bitmap.to_pil().convert("RGB")
            if image.size[0] > pixels_wide or image.size[1] > pixels_high:
                image = image.crop((0, 0, min(image.size[0], pixels_wide), min(image.size[1], pixels_high)))
            output.mkdir(parents=True, exist_ok=True)
            destination = output / f"page-{page_number}-{uuid.uuid4()}.png"
            image.save(destination, format="PNG")
            page.close()
            return destination
        finally:
            document.close()

    # --- HTML ------------------------------------------------------------------

    def render_html(
        self,
        html_path: fs_guards.PathLike,
        out_dir: fs_guards.PathLike,
        *,
        max_viewports: int = 2,
        timeout_sec: float = 3.0,
    ) -> dict[str, Any]:
        """Snapshot up to two 1280x900 viewports of a local page with scripts and network off."""
        self._require()
        html_path, info = _local_file(html_path)
        if info.st_size > MAX_HTML_RENDER_BYTES:
            raise ValueError(f"HTML file size exceeds {MAX_HTML_RENDER_BYTES} bytes: {html_path}")
        if type(max_viewports) is not int or max_viewports < 1:
            raise ValueError("max_viewports must be a positive integer")
        if not (timeout_sec > 0 and timeout_sec < float("inf")):
            raise ValueError("timeout_sec must be positive and finite")
        browser = self._browser or self._find_browser()
        if browser is None:
            raise RuntimeError(f"{self.browser_hint} is required to render HTML")
        from PIL import Image

        count = min(max_viewports, 2)
        width, height = VIEWPORT
        output = _absolute(out_dir)
        output.mkdir(parents=True, exist_ok=True)
        images: list[str] = []
        with tempfile.TemporaryDirectory(prefix="evsearch-browser-") as scratch:
            shot = Path(scratch) / "shot.png"
            page = script_free_copy(html_path, Path(scratch) / "page.html")
            command = browser_command(browser, page, shot, Path(scratch) / "profile",
                                      height=height * count, extra_args=self._browser_args())
            started = time.monotonic()
            try:
                result = subprocess.run(
                    command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                    timeout=max(timeout_sec, _BROWSER_TIMEOUT_FLOOR), check=False, creationflags=self._popen_flags(),
                )
            except subprocess.TimeoutExpired:
                return {"images": images, "timed_out": True}
            # Edge on Windows can hand the job to a child process and exit before the file lands.
            settle = min(_SCREENSHOT_SETTLE, max(0.0, max(timeout_sec, _BROWSER_TIMEOUT_FLOOR)
                                                 - (time.monotonic() - started)))
            while not _complete_png(shot) and settle > 0:
                time.sleep(0.1)
                settle -= 0.1
            if not _complete_png(shot):
                raise RuntimeError(_no_screenshot_message(browser, result.returncode, result.stderr))
            with Image.open(shot) as full:
                full = full.convert("RGB")
                for index in range(count):
                    top = index * height
                    if top >= full.height:
                        break
                    view = full.crop((0, top, min(width, full.width), min(full.height, top + height)))
                    if index > 0 and _blank(view):
                        break  # The page ended within the first viewport.
                    destination = output / f"viewport-{uuid.uuid4()}.png"
                    view.save(destination, format="PNG")
                    images.append(str(destination))
            elapsed = time.monotonic() - started
        return {"images": images, "timed_out": False, "seconds": round(elapsed, 3)}
