"""In-process Linux stand-in for the native macOS helper (EvsearchHelper.app).

The PDF, OCR and HTML work is shared with Windows in :mod:`evsearch.portable_helper`.
Linux adds:

* OCR: RapidOCR (the ``linux-ocr`` extra) when installed, else the
  ``tesseract`` command that every distribution packages. With neither, OCR
  returns an empty string so files are indexed without OCR text.
* HTML: Chromium or Google Chrome (``EVSEARCH_HTML_BROWSER`` picks another
  Chromium-family binary). Snap and Flatpak builds work through their launchers.
* Telemetry: :mod:`evsearch.linux_platform`.

Nothing is imported or launched until the client is used.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from pathlib import Path

from . import portable_helper
from .macos_helper import SystemTelemetry
from .portable_helper import InProcessHelperClient, OcrChain, rapidocr_engine, tesseract_engine

_BROWSER_PATHS = tuple(Path(p) for p in (
    "/usr/bin/chromium",
    "/usr/bin/chromium-browser",
    "/usr/bin/google-chrome",
    "/usr/bin/google-chrome-stable",
    "/opt/google/chrome/chrome",
    "/usr/bin/microsoft-edge",
    "/usr/bin/brave-browser",
    "/snap/bin/chromium",
))
_BROWSER_NAMES = ("chromium", "chromium-browser", "google-chrome", "google-chrome-stable", "chrome",
                  "microsoft-edge", "brave-browser")


def find_browser() -> Path | None:
    """Chromium or Chrome: known install paths first, then PATH."""
    return portable_helper.find_browser(_BROWSER_PATHS, _BROWSER_NAMES)


class LinuxOcr(OcrChain):
    """RapidOCR, then tesseract."""

    def __init__(self) -> None:
        super().__init__((("rapidocr", rapidocr_engine), ("tesseract", tesseract_engine)))


class LinuxHelperClient(InProcessHelperClient):
    """Drop-in for ``HelperClient`` on Linux; work runs in this process."""

    platform_name = "Linux"
    browser_hint = "Chromium or Google Chrome"

    def _default_ocr(self) -> Callable[[Path, str], str]:
        return LinuxOcr()

    def _default_telemetry(self) -> SystemTelemetry:
        from .linux_platform import system_telemetry

        return system_telemetry()

    def _find_browser(self) -> Path | None:
        return find_browser()

    def _browser_args(self) -> Sequence[str]:
        # Chromium's sandbox needs unprivileged user namespaces, which containers and
        # some hardened kernels disable; it is never run as root with the sandbox on.
        # The page is local, scripts are off and the network is unreachable either way.
        if os.geteuid() == 0 or os.environ.get("EVSEARCH_BROWSER_NO_SANDBOX") == "1":
            return ("--no-sandbox",)
        return ()

    def __enter__(self) -> LinuxHelperClient:
        super().__enter__()
        return self
