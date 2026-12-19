"""Weight-free tests; native checks use an unsigned bundle under pytest's temp directory."""

from __future__ import annotations

import errno
import json
import platform
import plistlib
import socket
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import pytest

from evsearch import fs_guards, macos_helper
from evsearch.macos_helper import (
    DEFAULT_LAUNCHAGENT_LABEL,
    DEFAULT_SIGNER_CN,
    MAX_HTML_RENDER_BYTES,
    HelperClient,
    SystemTelemetry,
    build_setup_plan,
    compile_helper_app,
    render_info_plist,
    render_launchd_plist,
)
from evsearch.media_v2 import route_pdf_page


_macos_only = pytest.mark.skipif(
    sys.platform != "darwin" or not Path("/usr/bin/swiftc").is_file(),
    reason="builds or plans the native macOS helper",
)


def test_info_plist() -> None:
    info = plistlib.loads(render_info_plist().encode())
    assert info["LSUIElement"] is True
    assert info["CFBundleExecutable"] == "EvsearchHelper"
    assert info["CFBundlePackageType"] == "APPL"
    assert info["CFBundleIdentifier"] == "local.evsearch.helper"


def test_launchd_plist(tmp_path: Path) -> None:
    helper = tmp_path / "Helper & Co"
    watched = tmp_path / "Watch & Co"
    intervals = [{"Hour": 2, "Minute": 15}, {"Hour": 13, "Minute": 0}]
    plist = plistlib.loads(render_launchd_plist(
        helper_executable=helper,
        watch_args=["/opt/tools/evsearch", "watch", "--", str(watched)],
        calendar_intervals=intervals,
        log_dir=tmp_path,
    ).encode())
    assert plist["Label"] == DEFAULT_LAUNCHAGENT_LABEL
    assert plist["ProcessType"] == "Background"
    assert plist["LowPriorityBackgroundIO"] is True
    assert plist["Nice"] == 19
    assert plist["StartCalendarInterval"] == intervals
    assert plist["ProgramArguments"] == [
        str(helper), "exec", "--", "/opt/tools/evsearch", "watch", "--max-minutes", "10", "--", str(watched),
    ]
    assert Path(plist["StandardErrorPath"]).parent == tmp_path


@_macos_only
def test_setup_plan_is_dry_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def no_subprocess(*args, **kwargs):
        pytest.fail("setup plan launched a subprocess")

    monkeypatch.setattr(subprocess, "Popen", no_subprocess)
    app = tmp_path / "Applications" / "EvsearchHelper.app"
    plist = tmp_path / "Library" / "LaunchAgents" / "local.evsearch.watch.plist"
    paths = [tmp_path / "Documents", tmp_path / "Downloads"]
    db = tmp_path / "state" / "index.db"
    plan = build_setup_plan(app_dir=app, plist_path=plist, watch_paths=paths, db_path=db)
    assert not list(tmp_path.iterdir())
    assert json.loads(json.dumps(plan)) == plan
    assert plan["app_dir"] == str(app)
    assert plan["plist_path"] == str(plist)
    assert plan["signer_cn"] == DEFAULT_SIGNER_CN
    assert plistlib.loads(plan["info_plist"].encode())["LSUIElement"]
    launchd = plistlib.loads(plan["launchd_plist"].encode())
    argv = launchd["ProgramArguments"]
    assert argv[0] == str(app / "Contents/MacOS/EvsearchHelper")
    assert argv[argv.index("--db") + 1] == str(db)
    assert argv[-2:] == list(map(str, paths))
    instructions = " ".join(plan["instructions"])
    assert "Full Disk Access" in instructions
    catch_up = plistlib.loads(plan["catch_up_launchd_plist"].encode())
    assert catch_up["Label"] == "local.evsearch.watch-catchup"
    assert catch_up["StartCalendarInterval"] == [{"Minute": 5}]
    assert "Nice" not in catch_up and catch_up["ProcessType"] == "Standard"
    argv = catch_up["ProgramArguments"]
    assert "--catch-up" in argv and "--max-minutes" not in argv and argv[-2:] == list(map(str, paths))
    assert plan["catch_up_plist_path"] == str(plist.with_name("local.evsearch.watch-catchup.plist"))
    assert "catch-up" in instructions
    assert "Keychain" in instructions
    assert "codesign" in instructions
    assert "preflight" in instructions


_MOCK_HELPER = '''
import json, os, sys
for line in sys.stdin:
    r = json.loads(line)
    cmd = r["cmd"]
    if cmd == "ping":
        result = {"pong": True}
    elif cmd == "telemetry":
        result = {"low_power": False, "thermal_state": "fair", "on_battery": False,
                  "non_self_cpu_load": 2.4, "num_cores": 8, "hid_idle_seconds": 10.0}
    elif cmd == "preflight":
        result = {"results": {p: {"readable": True, "errno": None} for p in r["paths"]}}
    elif cmd == "ocr":
        if r["path"].endswith("bad.png"):
            assert r["level"] == "accurate"
            print(json.dumps({"id": r["id"], "ok": False, "error": "image unreadable"}), flush=True)
            continue
        assert r["level"] == "fast"
        result = {"text": "Invoice: A123", "lines": ["Invoice: A123"]}
    elif cmd == "render_html":
        assert r["path"].endswith("page.html")
        assert r["max_viewports"] == 1 and r["timeout_sec"] == 1.5
        result = {"images": [os.path.join(r["out_dir"], "viewport-1.png")], "timed_out": False}
    elif cmd == "pdf_page_count":
        assert r["path"].endswith("pages.pdf")
        result = {"page_count": 2}
    elif cmd == "extract_pdf_page":
        assert r["path"].endswith("pages.pdf") and r["page_number"] == 1
        result = {"page_number": 1, "text": "Annual report", "has_visual_layout": False}
    elif cmd == "render_pdf_page":
        assert r["path"].endswith("pages.pdf") and r["page_number"] == 2 and r["max_edge"] == 512
        result = {"image": os.path.join(r["out_dir"], "page-2-test.png")}
    else:
        raise AssertionError(cmd)
    print(json.dumps({"id": r["id"], "ok": True, "result": result}), flush=True)
'''


def test_helper_client_round_trips(tmp_path: Path) -> None:
    image = tmp_path / "image.png"
    bad_image = tmp_path / "bad.png"
    html = tmp_path / "page.html"
    for path in (image, bad_image, html):
        path.touch()
    with HelperClient(command=[sys.executable, "-u", "-c", _MOCK_HELPER]) as client:
        assert client.ping() is True
        readings = client.telemetry()
        assert readings == SystemTelemetry(False, "fair", False, 2.4, 8, 10.0)  # Raw legacy load average.
        assert client.preflight([tmp_path]) == {str(tmp_path): {"readable": True, "errno": None}}
        assert client.ocr_image(image) == "Invoice: A123"
        with pytest.raises(RuntimeError, match="image unreadable"):
            client.ocr_image(bad_image, level="accurate")
        assert client.render_html(html, tmp_path, max_viewports=1, timeout_sec=1.5) == {
            "images": [str(tmp_path / "viewport-1.png")], "timed_out": False,
        }
    with pytest.raises(RuntimeError, match="running"):
        client.ping()


def test_helper_pdf_client_round_trips(tmp_path: Path) -> None:
    pdf = tmp_path / "pages.pdf"
    pdf.touch()
    with HelperClient(command=[sys.executable, "-u", "-c", _MOCK_HELPER]) as client:
        assert client.pdf_page_count(pdf) == 2
        assert asdict(client.extract_pdf_page(pdf, 1)) == {
            "page_number": 1, "text": "Annual report", "has_visual_layout": False,
        }
        assert client.render_pdf_page(pdf, 2, tmp_path, max_edge=512) == tmp_path / "page-2-test.png"


@pytest.mark.parametrize("response", ["not-json", '{"id": 999, "ok": true, "result": {}}', ""])
def test_helper_client_rejects_broken_protocol(response: str) -> None:
    script = f"input(); print({response!r})" if response else "input()"
    with HelperClient(command=[sys.executable, "-c", script]) as client:
        with pytest.raises(RuntimeError, match="response|EOF"):
            client.ping()


def test_ocr_image_rejects_invalid_level_before_request(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected_helper_call(*args, **kwargs):
        pytest.fail("invalid OCR level reached the helper")

    monkeypatch.setattr(subprocess, "Popen", unexpected_helper_call)
    client = HelperClient()
    monkeypatch.setattr(client, "_request", unexpected_helper_call)
    image = tmp_path / "image.png"
    image.touch()
    with pytest.raises(ValueError, match="level"):
        client.ocr_image(image, level="invalid")


def test_input_guards_never_send_request(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client = HelperClient()  # Not started; any attempted RPC would fail the test.
    image, html = tmp_path / "cloud.png", tmp_path / "cloud.html"
    image.touch()
    html.touch()
    seen = []
    original = fs_guards.is_dataless

    def is_dataless(path):
        seen.append(Path(path))
        return Path(path) in {image, html} or original(path)

    monkeypatch.setattr(fs_guards, "is_dataless", is_dataless)
    with pytest.raises(ValueError, match="dataless"):
        client.ocr_image(image)
    with pytest.raises(ValueError, match="dataless"):
        client.render_html(html, tmp_path / "out")
    oversized = tmp_path / "oversized.html"
    with oversized.open("wb") as file:
        file.truncate(MAX_HTML_RENDER_BYTES + 1)
    with pytest.raises(ValueError, match="size"):
        client.render_html(oversized, tmp_path / "out")
    assert seen == [image, html, oversized]
    assert not (tmp_path / "out").exists()
    symlink = tmp_path / "alias.png"
    symlink.symlink_to(image)
    with pytest.raises(ValueError, match="regular file"):
        client.ocr_image(symlink)


def test_pdf_input_guards_never_send_request(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client = HelperClient()  # Not started; validation must precede RPC.
    pdf, out = tmp_path / "pages.pdf", tmp_path / "out"
    pdf.touch()
    for value in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="page_number"):
            client.extract_pdf_page(pdf, value)
        with pytest.raises(ValueError, match="page_number"):
            client.render_pdf_page(pdf, value, out)
        with pytest.raises(ValueError, match="max_edge"):
            client.render_pdf_page(pdf, 1, out, max_edge=value)
    alias = tmp_path / "alias.pdf"
    alias.symlink_to(pdf)
    with pytest.raises(ValueError, match="regular file"):
        client.pdf_page_count(alias)
    monkeypatch.setattr(fs_guards, "is_dataless", lambda path: True)
    with pytest.raises(ValueError, match="dataless"):
        client.pdf_page_count(pdf)
    with pytest.raises(ValueError, match="dataless"):
        client.extract_pdf_page(pdf, 1)
    with pytest.raises(ValueError, match="dataless"):
        client.render_pdf_page(pdf, 1, out)
    assert not out.exists()


@pytest.fixture(scope="module")
def native_helper(tmp_path_factory: pytest.TempPathFactory) -> Path:
    if sys.platform != "darwin" or platform.machine() != "arm64" or not Path("/usr/bin/swiftc").is_file():
        pytest.skip("requires the Apple Silicon macOS Swift toolchain")
    app_dir = tmp_path_factory.mktemp("native-helper") / "EvsearchHelper.app"
    executable = compile_helper_app(app_dir)
    assert executable == app_dir / "Contents/MacOS/EvsearchHelper"
    return executable


@pytest.fixture
def image_with_text(tmp_path: Path) -> Path:
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("RGB", (950, 200), "white")
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 72)
    ImageDraw.Draw(image).text((30, 40), "HELLO WORLD", fill="black", font=font)
    path = tmp_path / "sample.png"
    image.save(path)
    return path


def _native_json(executable: Path, *args: Path | str) -> dict:
    done = subprocess.run([executable, *args], capture_output=True, check=True, timeout=12)
    return json.loads(done.stdout)


def test_native_one_shot(native_helper: Path, tmp_path: Path, image_with_text: Path) -> None:
    readings = SystemTelemetry(**_native_json(native_helper, "telemetry"))
    assert readings.thermal_state in set(fs_guards.ThermalState)
    assert readings.num_cores >= 1
    assert readings.non_self_cpu_load is None or readings.non_self_cpu_load >= 0
    missing = tmp_path / "missing"
    results = _native_json(native_helper, "preflight", tmp_path, missing)["results"]
    assert results[str(tmp_path)] == {"readable": True, "errno": None}
    assert results[str(missing)] == {"readable": False, "errno": errno.ENOENT}
    ocr = _native_json(native_helper, "ocr", image_with_text)
    assert "HELLO WORLD" in ocr["text"].upper()
    assert "\n".join(ocr["lines"]) == ocr["text"]
    assert _native_json(native_helper, "ocr", image_with_text, "--level", "fast") == ocr
    invalid = subprocess.run(
        [native_helper, "ocr", image_with_text, "--level", "invalid"],
        capture_output=True, text=True, timeout=5,
    )
    assert invalid.returncode != 0 and "level" in invalid.stderr


def test_native_stdio_exits_on_eof(native_helper: Path, image_with_text: Path) -> None:
    requests = [
        {"id": "p", "cmd": "ping"},
        {"id": 2, "cmd": "telemetry"},
        {"id": 3, "cmd": "ocr"},  # Malformed requests must not poison the stream.
        {"id": 4, "cmd": "ocr", "path": str(image_with_text), "level": "invalid"},
        {"id": 5, "cmd": "ocr", "path": str(image_with_text), "level": None},
        {"id": 6, "cmd": "ocr", "path": str(image_with_text)},
    ]
    done = subprocess.run(
        [native_helper, "stdio"], input="\n".join(map(json.dumps, requests)) + "\n",
        capture_output=True, text=True, check=True, timeout=12,
    )
    responses = list(map(json.loads, done.stdout.splitlines()))
    assert [r["id"] for r in responses] == [r["id"] for r in requests]
    ping, telemetry, missing_path, invalid_level, null_level, ocr = responses
    assert ping == {"id": "p", "ok": True, "result": {"pong": True}}
    assert telemetry["ok"] and SystemTelemetry(**telemetry["result"]).num_cores >= 1
    assert not missing_path["ok"] and "path" in missing_path["error"]
    for error in (invalid_level, null_level):
        assert not error["ok"] and "level" in error["error"]
    assert ocr["ok"] and "HELLO WORLD" in ocr["result"]["text"].upper()


@pytest.mark.usefixtures("native_helper")
def test_native_stdio_keeps_running_after_response_encoding_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Simulate an unencodable native result without needing a particular PDF or OS bug.
    source = macos_helper.HELPER_SWIFT_PATH.read_text(encoding="utf-8")
    ping_case = 'case "ping": return ["pong": true]'
    assert source.count(ping_case) == 1
    test_source = tmp_path / "EvsearchHelper.swift"
    failure_case = 'case "test_bad_result": return ["value": Double.nan]'
    test_source.write_text(source.replace(ping_case, f"{failure_case}\n    {ping_case}"), encoding="utf-8")
    monkeypatch.setattr(macos_helper, "HELPER_SWIFT_PATH", test_source)
    executable = compile_helper_app(tmp_path / "TestHelper.app")
    requests = [{"id": 1, "cmd": "test_bad_result"}, {"id": 2, "cmd": "telemetry"}]
    done = subprocess.run(
        [executable, "stdio"], input="\n".join(map(json.dumps, requests)) + "\n",
        capture_output=True, text=True, check=True, timeout=12,
    )
    failed, telemetry = map(json.loads, done.stdout.splitlines())
    assert failed == {"id": 1, "ok": False, "error": "could not encode helper response"}
    assert telemetry["id"] == 2 and telemetry["ok"]
    assert SystemTelemetry(**telemetry["result"]).num_cores >= 1


@_macos_only
def test_native_helper_repairs_unpaired_utf16_surrogates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = macos_helper.HELPER_SWIFT_PATH.read_text(encoding="utf-8")
    ping_case = 'case "ping": return ["pong": true]'
    assert source.count(ping_case) == 1
    test_source = tmp_path / "EvsearchHelper.swift"
    repair_case = (
        'case "test_repair_utf16": '
        'let raw = NSString(characters: [0x0041, 0xD800, 0x0042], length: 3) as String; '
        'return ["text": repairUTF16(raw)]'
    )
    test_source.write_text(source.replace(ping_case, f"{repair_case}\n    {ping_case}"), encoding="utf-8")
    monkeypatch.setattr(macos_helper, "HELPER_SWIFT_PATH", test_source)
    executable = compile_helper_app(tmp_path / "RepairHelper.app")
    done = subprocess.run(
        [executable, "stdio"],
        input=json.dumps({"id": 1, "cmd": "test_repair_utf16"}) + "\n",
        capture_output=True, text=True, check=True, timeout=12,
    )
    reply = json.loads(done.stdout)
    assert reply == {"id": 1, "ok": True, "result": {"text": "A\ufffdB"}}


def test_native_exec_forwards_arguments_and_status(native_helper: Path) -> None:
    done = subprocess.run(
        [native_helper, "exec", "--", "/bin/sh", "-c", 'printf "%s\\n" "$1"; exit 7', "sh", "with spaces"],
        capture_output=True, text=True, timeout=5,
    )
    assert done.returncode == 7
    assert done.stdout == "with spaces\n"
    assert not done.stderr


def test_native_render_html(native_helper: Path, tmp_path: Path) -> None:
    from PIL import Image

    html = tmp_path / "page.html"
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        remote = f"http://127.0.0.1:{listener.getsockname()[1]}/must-not-load"
        html.write_text(f"""<!doctype html><meta charset=utf-8>
            <style>body {{margin: 0}} section {{height: 900px}} img {{display:none}}</style>
            <section style="background:#ee0000">First viewport</section>
            <section style="background:#0000ee">Second viewport</section>
            <img src="{remote}">
        """, encoding="utf-8")
        with HelperClient(native_helper) as client:
            # The helper caps a render at 3 seconds. The first WebKit render in a fresh
            # process also starts WebKit's own processes, which on a cold CI runner can
            # take longer than that (4 of 7 macOS CI runs timed out here). Render once to
            # warm WebKit up, then check the render that a running helper would do.
            client.render_html(html, tmp_path / "warm-up", max_viewports=1)
            result = client.render_html(html, tmp_path / "out", max_viewports=99, timeout_sec=10)
            assert client.ping()  # WebKit must not take over the stdio loop.
        listener.setblocking(False)
        with pytest.raises(BlockingIOError):
            listener.accept()
    assert result["timed_out"] is False
    assert len(result["images"]) == 2
    for path, channel in zip(result["images"], (0, 2), strict=True):
        with Image.open(path) as image:
            assert image.format == "PNG"
            assert image.size in {(1280, 900), (2560, 1800)}  # Retina backs the same viewport at 2×.
            pixel = image.convert("RGB").getpixel((image.width // 2, image.height // 2))
            assert pixel[channel] > 180 and pixel[2 - channel] < 30
    result = _native_json(native_helper, "render-html", html, tmp_path / "timeout", "--timeout", "0.000001")
    assert result == {"images": [], "timed_out": True}


@pytest.fixture
def mixed_pdf(tmp_path: Path) -> Path:
    def stream(data: bytes, attrs: bytes = b"") -> bytes:
        return b"<< %s /Length %d >>\nstream\n%s\nendstream" % (attrs, len(data), data)

    text = (b"BT /F 12 Tf 30 250 Td (This annual report has enough searchable text for indexing.) Tj "
            b"0 -20 Td (This second line brings it above the text routing threshold.) Tj ET\n")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R 4 0 R 5 0 R] /Count 3 /MediaBox [0 0 600 300] "
        b"/Resources << /Font << /F 6 0 R >> >> >>",
        b"<< /Type /Page /Parent 2 0 R /Contents 7 0 R >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 6400 3600] /CropBox [100 200 6100 3200] "
        b"/Rotate 90 /Resources << /XObject << /Scan 10 0 R >> >> /Contents 8 0 R >>",
        b"<< /Type /Page /Parent 2 0 R /Contents 9 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        stream(text),
        # Two side-by-side raster colors in the offset crop area. Rotation puts red above blue.
        stream(b"q 6000 0 0 1500 100 200 cm /Scan Do Q"),
        stream(text + b"0 0.5 0 rg\n" + b"".join(b"%d 30 20 %d re f\n" % (x, x // 2)
                                                 for x in range(20, 180, 20))),
        stream(b"\xff\x00\x00\x00\x00\xff", b"/Type /XObject /Subtype /Image /Width 2 /Height 1 "
               b"/ColorSpace /DeviceRGB /BitsPerComponent 8"),
    ]
    # Put byte offsets in the xref table so neither test nor runtime needs a PDF package.
    data = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for index, obj in enumerate(objects, 1):
        offsets.append(len(data))
        data.extend(b"%d 0 obj\n%s\nendobj\n" % (index, obj))
    xref = len(data)
    count = len(objects) + 1
    data.extend(b"xref\n0 %d\n0000000000 65535 f \n" % count)
    for offset in offsets:
        data.extend(b"%010d 00000 n \n" % offset)
    data.extend(b"trailer\n<< /Root 1 0 R /Size %d >>\nstartxref\n%d\n%%%%EOF\n" % (count, xref))
    pdf = tmp_path / "Mixed pages.pdf"
    pdf.write_bytes(data)
    return pdf


def test_native_pdf_page_routing_and_render(native_helper: Path, mixed_pdf: Path, tmp_path: Path) -> None:
    from PIL import Image

    out = tmp_path / "rendered"
    with HelperClient(native_helper) as client:
        assert client.pdf_page_count(mixed_pdf) == 3
        pages = [client.extract_pdf_page(mixed_pdf, number) for number in range(1, 4)]
        assert [page.page_number for page in pages] == [1, 2, 3]
        assert "This annual report" in pages[0].text
        assert pages[1].text == ""
        assert pages[1].has_visual_layout is True
        routes = [route_pdf_page(page.text, page_number=page.page_number,
                                 has_visual_layout=page.has_visual_layout).route for page in pages]
        assert routes == ["text", "image", "composite_vision"]
        assert not out.exists()  # Text extraction does not rasterize any page.

        path = client.render_pdf_page(mixed_pdf, 2, out, max_edge=320)
        assert path.parent == out
        assert list(out.iterdir()) == [path]
        with Image.open(path) as image:
            assert image.format == "PNG"
            assert image.size == (160, 320)  # 2:1 crop, rotated 90 degrees.
            rgb = image.convert("RGB")
            assert rgb.getpixel((40, 80)) == (255, 0, 0)
            assert rgb.getpixel((40, 240)) == (0, 0, 255)
            assert rgb.getpixel((120, 160)) == (255, 255, 255)
        path.unlink()
        chart = client.render_pdf_page(mixed_pdf, 3, out)
        with Image.open(chart) as image:
            assert image.size == (1200, 600)  # Never exceed 144 DPI even with room under max_edge.
            assert image.convert("RGB").getpixel((50, 530))[1] in range(120, 136)
        assert client.ping()


def test_native_pdf_invalid_requests_and_hard_cap(native_helper: Path, mixed_pdf: Path, tmp_path: Path) -> None:
    from PIL import Image

    out = tmp_path / "out"
    bad = tmp_path / "invalid.pdf"
    bad.write_text("Not a PDF", encoding="utf-8")
    # Exercise the native guards directly, bypassing the Python client's validation and clamp.
    pdf = {"path": str(mixed_pdf)}
    render = {"cmd": "render_pdf_page", "out_dir": str(out), **pdf}
    requests = [
        {"cmd": "pdf_page_count", "path": str(bad)},
        {"cmd": "extract_pdf_page", "page_number": 4, **pdf},
        {"cmd": "extract_pdf_page", "page_number": True, **pdf},
        {**render, "page_number": 0},
        {**render, "page_number": 2, "max_edge": 0},
        {**render, "page_number": 2, "max_edge": 100_000},
        {"cmd": "ping"},
    ]
    done = subprocess.run(
        [native_helper, "stdio"],
        input="".join(json.dumps({"id": i, **request}) + "\n" for i, request in enumerate(requests)),
        capture_output=True, text=True, check=True, timeout=12,
    )
    responses = list(map(json.loads, done.stdout.splitlines()))
    assert [response["id"] for response in responses] == list(range(len(requests)))
    errors = ("PDF", "page_number", "page_number", "page_number", "max_edge")
    for response, message in zip(responses[:len(errors)], errors, strict=True):
        assert response["ok"] is False and message in response["error"]
    bounded, ping = responses[5:]
    assert bounded["ok"] is True
    path = Path(bounded["result"]["image"])
    assert list(out.iterdir()) == [path]
    with Image.open(path) as image:
        assert image.size == (1024, 2048)
    assert ping == {"id": 6, "ok": True, "result": {"pong": True}}
