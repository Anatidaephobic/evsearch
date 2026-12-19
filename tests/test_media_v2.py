"""Weight-free tests for v0.2 media inputs and routing."""

import os
import shutil
import subprocess
import sys
import wave
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pytest
from PIL import Image

from evsearch import media_v2 as media


def test_ahash_has_64_row_major_bits_and_handles_pil_and_numpy():
    pixels = np.zeros((8, 8), dtype=np.uint8)
    pixels[0, 0] = pixels[-1, -1] = 255
    expected = (1 << 63) | 1
    assert media.compute_ahash64(pixels) == expected
    assert media.compute_ahash64(Image.fromarray(pixels).convert("RGB")) == expected
    assert media.compute_ahash64(Image.new("RGB", (48, 24), "white")) == 0
    assert media.hamming_distance64(expected, 0) == 2
    assert media.hamming_distance64(0, (1 << 64) - 1) == 64


def test_dedup_compares_with_last_kept_and_extends_its_end():
    base = Image.new("L", (8, 8))
    near = base.copy()
    near.paste(255, (0, 0, 4, 1))  # exactly four bits from base
    change = near.copy()
    change.putpixel((4, 0), 255)  # close to the previous candidate but not to base
    frames = [media.VideoFrameCandidate(img, i, i + 1)
              for i, img in enumerate([base, near, change, change])]
    shots = media.deduplicate_video_frames(iter(frames))
    assert [(s.loc_start, s.loc_end) for s in shots] == [(0, 2), (2, 4)]
    assert shots[0].image is base and shots[1].image is change
    assert shots[1].ahash == media.compute_ahash64(change)
    assert media.deduplicate_video_frames([]) == []


def test_video_samples_candidate_cap_and_clips_to_duration(monkeypatch, tmp_path):
    import cv2

    path = tmp_path / "clip.mp4"
    path.touch()
    events = []
    monkeypatch.setattr(media.fs_guards, "is_dataless", lambda p: events.append(("guard", p)) or False)

    class Capture:
        def __init__(self, filename):
            events.append(("open", Path(filename)))

        def isOpened(self):
            return True

        def get(self, prop):
            return {cv2.CAP_PROP_FPS: 10, cv2.CAP_PROP_FRAME_COUNT: 23}[prop]

        def set(self, prop, index):
            assert prop == cv2.CAP_PROP_POS_FRAMES
            self.index = index
            events.append(("seek", index))
            return True

        def read(self):
            arr = np.zeros((8, 8, 3), dtype=np.uint8)
            if self.index >= 20:
                arr[0, :5] = (0, 0, 255)  # OpenCV BGR red
            return True, arr

        def release(self):
            events.append(("release",))

    monkeypatch.setattr(cv2, "VideoCapture", Capture)
    shots = media.sample_video_frames(path, max_frames=2)
    assert [(s.loc_start, s.loc_end) for s in shots] == [(0.0, 2.0)]
    assert events == [("guard", path), ("open", path), ("seek", 0), ("seek", 10), ("release",)]
    shots = media.sample_video_frames(path)
    assert [(s.loc_start, s.loc_end) for s in shots] == [(0.0, 2.0), (2.0, 2.3)]
    assert shots[-1].image.getpixel((0, 0)) == (255, 0, 0)


def test_video_releases_failed_capture(monkeypatch, tmp_path):
    import cv2

    path = tmp_path / "bad.mp4"
    path.touch()
    events = []

    class Capture:
        def __init__(self, _):
            pass

        def isOpened(self):
            return False

        def release(self):
            events.append("released")

    monkeypatch.setattr(cv2, "VideoCapture", Capture)
    with pytest.raises(OSError, match="video"):
        media.sample_video_frames(path)
    assert events == ["released"]


def test_subrip_multiline_bom_crlf_and_overlap():
    cues = media.parse_subtitles(
        "\ufeff1\r\n00:00:00,125 --> 00:00:02,000\r\n<i>Bonjour</i>\r\nHello &amp; hi\r\n\r\n"
        "2\r\n00:00:02,000 --> 00:00:03,500\r\nNext\r\n\r\n"
        "3\r\n00:00:06,000 --> 00:00:05,000\r\nInvalid\r\n", fmt=".srt",
    )
    assert cues == [media.SubtitleCue(0.125, 2, "Bonjour\nHello & hi"), media.SubtitleCue(2, 3.5, "Next")]
    assert media.align_subtitles(cues, 2, 3) == cues[1:]
    assert media.align_subtitles(cues, 1.5, 2.5) == cues
    assert media.align_subtitles(cues, 2, 2) == []


def test_webvtt_detects_header_and_ignores_notes_styles_and_settings():
    cues = media.parse_subtitles(
        "WEBVTT - Test\nKind: captions\n\nNOTE ignore this\n00:00.000 --> 00:01.000\nNot a cue\n\n"
        "STYLE\n::cue { color: lime }\n\nlabel\n00:01.200 --> 00:04.005 align:start\n"
        "<v Speaker><c.green>Go</c> <00:03.000>now\n\n"
        "01:02:03.456 --> 01:02:04.000\nLong clip\n"
    )
    assert cues == [media.SubtitleCue(1.2, 4.005, "Go now"),
                    media.SubtitleCue(3723.456, 3724, "Long clip")]
    with pytest.raises(ValueError, match="format"):
        media.parse_subtitles("", fmt="ass")


def test_audio_default_window_overlaps_and_exact_tail_timestamps():
    waveform = np.full(56 * 16000 + 7, 0.25, dtype=np.float32)
    windows = media.slice_audio_windows(waveform)
    assert [(w.loc_start, w.loc_end) for w in windows] == [(0, 30), (25, 55), (50, len(waveform) / 16000)]
    assert all(w.waveform.ndim == 1 and w.waveform.dtype == np.float32 for w in windows)
    assert np.shares_memory(windows[0].waveform, waveform)
    assert windows[-1].waveform.size == len(waveform) - 50 * 16000
    assert media.slice_audio_windows(waveform[:30 * 16000])[-1].loc_start == 0


def test_audio_silence_gate_and_trailing_tail_are_independent():
    sr = 10
    quiet = np.full(40, 0.003, dtype=np.float32)
    assert media.slice_audio_windows(quiet, sr=sr) == []
    quiet[:] = np.nextafter(np.float32(0.003), np.float32(1))
    assert len(media.slice_audio_windows(quiet, sr=sr)) == 1
    arr = np.r_[np.zeros(40), np.ones(59)]
    options = dict(sr=sr, window_seconds=4, hop_seconds=4)
    assert [(w.loc_start, w.loc_end) for w in media.slice_audio_windows(arr, **options)] == [(4, 8)]
    assert media.slice_audio_windows(np.r_[arr, 1], **options)[-1].loc_end == 10
    assert media.slice_audio_windows(np.ones(10), **options)[0].loc_end == 1
    assert media.slice_audio_windows(np.r_[np.zeros(80), np.ones(10)], **options) == []
    assert media.slice_audio_windows(np.tile([0.25, -0.25], (30, 1)), sr=sr) == []
    assert media.slice_audio_windows([], sr=sr) == []


@pytest.mark.parametrize("options", [{"sr": 0}, {"hop_seconds": 0}, {"window_seconds": float("nan")}])
def test_audio_invalid_window_parameters(options):
    with pytest.raises(ValueError):
        media.slice_audio_windows(np.ones(5), **options)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg CLI not installed")
def test_stream_decode_resamples_and_downmixes(tmp_path):
    path = tmp_path / "stereo.wav"
    with wave.open(str(path), "wb") as out:
        out.setparams((2, 2, 8000, 0, "NONE", "not compressed"))
        out.writeframes(np.tile(np.array([4096, 4096], dtype="<i2"), 10000).tobytes())
    chunks = media.decode_audio_pcm16k(path)
    first = next(chunks)
    assert 0 < len(first) < 20000
    decoded = np.concatenate([first, *chunks])
    assert decoded.shape == (20000,) and decoded.dtype == np.float32
    assert decoded[1000] == pytest.approx(0.125 * np.sqrt(2), abs=0.001)
    path.write_text("not audio", encoding="utf-8")
    with pytest.raises(RuntimeError, match="ffmpeg"):
        list(media.decode_audio_pcm16k(path))


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg CLI not installed")
@pytest.mark.parametrize("rate", [16000, 44100])
def test_stream_decode_seek_matches_uninterrupted_pcm(tmp_path, rate):
    path = tmp_path / "seek.wav"
    samples = (np.arange(5 * rate) % 1021).astype("<i2")
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        out.writeframes(samples.tobytes())
    start = 3 * 16000
    full = np.concatenate(list(media.decode_audio_pcm16k(path)))
    resumed = np.concatenate(list(media.decode_audio_pcm16k(path, start_sample=start)))
    np.testing.assert_array_equal(resumed, full[start:])


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="FFmpeg tools not installed")
def test_stream_decode_seek_uses_audio_stream_origin(tmp_path):
    wav = tmp_path / "soundtrack.wav"
    rate = 16000
    with wave.open(str(wav), "wb") as out:
        out.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        out.writeframes((np.arange(5 * rate) % 1021).astype("<i2").tobytes())
    video = tmp_path / "delayed.mkv"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=size=16x16:rate=1:duration=8",
         "-itsoffset", "3", "-i", str(wav), "-c:v", "ffv1", "-c:a", "pcm_s16le", str(video)],
        check=True,
    )
    start = 3 * rate
    full = np.concatenate(list(media.decode_audio_pcm16k(video)))
    resumed = np.concatenate(list(media.decode_audio_pcm16k(video, start_sample=start)))
    np.testing.assert_array_equal(resumed, full[start:])


@pytest.mark.parametrize("func", [media.extract_docx_text, media.extract_pptx_slides,
                                  media.extract_xlsx_sheets, media.extract_epub_chapters,
                                  media.sample_video_frames, lambda p: list(media.decode_audio_pcm16k(p))])
def test_dataless_file_is_never_opened(func, monkeypatch, tmp_path):
    path = tmp_path / "placeholder"
    path.touch()
    seen = []
    monkeypatch.setattr(media.fs_guards, "is_dataless", lambda p: seen.append(p) or True)

    def forbidden(*args, **kwargs):
        pytest.fail("tried to open a dataless file")

    import cv2

    monkeypatch.setattr(cv2, "VideoCapture", forbidden)
    monkeypatch.setattr(media.zipfile, "ZipFile", forbidden)
    monkeypatch.setattr(media.subprocess, "Popen", forbidden)
    monkeypatch.setattr(Path, "open", forbidden)
    with pytest.raises(OSError, match="dataless"):
        func(path)
    assert seen == [path]


def test_guard_checks_symlink_target(monkeypatch, tmp_path):
    path = tmp_path / "alias.docx"
    target = tmp_path / "stub.docx"
    target.touch()
    path.symlink_to(target)
    monkeypatch.setattr(media.fs_guards, "is_dataless", lambda p: Path(p).name == target.name)
    with pytest.raises(OSError, match="dataless"):
        media.extract_docx_text(path)


def test_screenshot_xattr_guard_and_fallbacks(monkeypatch, tmp_path):
    path = tmp_path / "ordinary.png"
    path.touch()
    calls = []

    def xattr(p, key):
        calls.append((p, key))
        return b"bplist00"

    monkeypatch.setattr(media.os, "getxattr", xattr, raising=False)
    assert media.is_screenshot(path)
    assert calls == [(path, "com.apple.metadata:kMDItemIsScreenCapture")]
    monkeypatch.setattr(media.fs_guards, "is_dataless", lambda p: True)
    assert not media.is_screenshot(path)
    assert media.is_screenshot(tmp_path / "Screenshot 2026.png")
    assert calls == [(path, "com.apple.metadata:kMDItemIsScreenCapture")]
    monkeypatch.setattr(media.fs_guards, "is_dataless", lambda p: False)

    def missing_xattr(*args):
        raise OSError("attribute missing")

    monkeypatch.setattr(media.os, "getxattr", missing_xattr)
    for name in ("CleanShot.png", "SCR-2026.png", "Screenshots/notes/capture.png"):
        assert media.is_screenshot(tmp_path / name)
    assert not media.is_screenshot(path)


@pytest.mark.skipif(sys.platform != "darwin", reason="Darwin xattr API")
def test_screenshot_reads_native_macos_xattr(monkeypatch, tmp_path):
    import ctypes

    path = tmp_path / "ordinary.png"
    path.touch()
    monkeypatch.delattr(media.os, "getxattr", raising=False)
    assert not media.is_screenshot(path)
    setxattr = ctypes.CDLL(None, use_errno=True).setxattr
    setxattr.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_void_p,
                         ctypes.c_size_t, ctypes.c_uint32, ctypes.c_int]
    setxattr.restype = ctypes.c_int
    result = setxattr(os.fsencode(path), b"com.apple.metadata:kMDItemIsScreenCapture", b"1", 1, 0, 0)
    assert result == 0, os.strerror(ctypes.get_errno())
    assert media.is_screenshot(path)


def test_pdf_route_exact_threshold_and_visual_probe_flags():
    text = "word" * 20
    route = media.route_pdf_page(text, page_number=1)
    assert (route.page_number, route.route, route.prompt_text) == (1, "text", text)
    assert route.run_text_probe and not route.needs_ocr
    route = media.route_pdf_page(f" {text}  ", page_number=2, has_visual_layout=True)
    assert (route.route, route.prompt_text) == ("composite_vision", f"{text} <|image|>")
    assert route.run_text_probe and not route.needs_ocr
    route = media.route_pdf_page(f" {text[:-1]}  ", page_number=3, has_visual_layout=True)
    assert (route.route, route.prompt_text) == ("image", "<|image|>")
    assert route.needs_ocr and not route.run_text_probe


def _archive(tmp_path, name, members):
    path = tmp_path / name
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        for member, content in members.items():
            archive.writestr(member, content)
    return path


W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
A = "http://schemas.openxmlformats.org/drawingml/2006/main"
S = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"


def test_extract_docx_paragraphs_runs_tabs_and_table(tmp_path):
    path = _archive(tmp_path, "report.docx", {"word/document.xml": f"""
        <w:document xmlns:w="{W}"><w:body><w:p><w:r><w:t>One &amp; </w:t><w:t>two</w:t><w:tab/>
        <w:t>three</w:t><w:br/><w:t>four</w:t></w:r></w:p><w:tbl><w:tr><w:tc>
        <w:p><w:r><w:t>Table text</w:t></w:r></w:p></w:tc></w:tr></w:tbl>
        <w:p><w:r><w:t>Paragraph</w:t></w:r><w:txbxContent><w:p><w:r><w:t>Box</w:t></w:r></w:p>
        </w:txbxContent></w:p></w:body></w:document>
    """})
    assert media.extract_docx_text(path) == "One & two\tthree\nfour\nTable text\nParagraph\nBox"


def test_extract_pptx_in_presentation_order_and_natural_fallback(tmp_path):
    def slide(body):
        return f'<sld xmlns:a="{A}"><a:p><a:r><a:t>{body}</a:t></a:r></a:p></sld>'

    members = {"ppt/slides/slide10.xml": slide("Ten"), "ppt/slides/slide2.xml": slide("Two"),
               "ppt/notesSlides/notesSlide1.xml": slide("Not a slide")}
    assert media.extract_pptx_slides(_archive(tmp_path, "fallback.pptx", members)) == ["Two", "Ten"]
    members.update({
        "ppt/presentation.xml": f'<presentation xmlns:r="{R}"><sldIdLst><sldId r:id="b"/>'
        '<sldId r:id="a"/></sldIdLst></presentation>',
        "ppt/_rels/presentation.xml.rels": '<Relationships><Relationship Id="a" Target="slides/slide2.xml"/>'
        '<Relationship Id="b" Target="slides/slide10.xml"/></Relationships>',
    })
    assert media.extract_pptx_slides(_archive(tmp_path, "ordered.pptx", members)) == ["Ten", "Two"]


def test_extract_xlsx_named_sheets_shared_inline_and_cached_cells(tmp_path):
    path = _archive(tmp_path, "sheets.xlsx", {
        "xl/workbook.xml": f'<workbook xmlns="{S}" xmlns:r="{R}"><sheets>'
        '<sheet name="Inputs" r:id="i"/><sheet name="Empty" r:id="e"/></sheets></workbook>',
        "xl/_rels/workbook.xml.rels": '<Relationships><Relationship Id="i" Target="/xl/worksheets/sheet2.xml"/>'
        '<Relationship Id="e" Target="worksheets/sheet1.xml"/></Relationships>',
        "xl/sharedStrings.xml": f'<sst xmlns="{S}"><si><r><t>Rich</t></r><r><t> text</t></r>'
        '<rPh><t>Not visible</t></rPh></si></sst>',
        "xl/worksheets/sheet1.xml": f'<worksheet xmlns="{S}"><sheetData/></worksheet>',
        "xl/worksheets/sheet2.xml": f'<worksheet xmlns="{S}"><sheetData><row>'
        '<c t="s"><v>0</v></c><c t="inlineStr"><is><t>Inline</t></is></c></row>'
        '<row><c><f>6*7</f><v>42</v></c><c t="b"><v>1</v></c></row></sheetData></worksheet>',
    })
    assert media.extract_xlsx_sheets(path) == [("Inputs", "Rich text\tInline\n42\tTRUE"), ("Empty", "")]


def test_xlsx_caps_text_expanded_from_repeated_shared_strings(monkeypatch, tmp_path):
    path = _archive(tmp_path, "repeated.xlsx", {
        "xl/sharedStrings.xml": "<sst><si><t>12345</t></si></sst>",
        "xl/worksheets/sheet1.xml": '<worksheet><row>' + '<c t="s"><v>0</v></c>' * 4 + '</row></worksheet>',
    })
    monkeypatch.setattr(media, "_MAX_SHEET_TEXT_CHARS", 20)
    with pytest.raises(ValueError, match="extracted text size limit"):
        media.extract_xlsx_sheets(path)


def test_extract_epub_resolves_spine_and_strips_html(tmp_path):
    path = _archive(tmp_path, "book.epub", {
        "META-INF/container.xml": '<container><rootfiles><rootfile full-path="OPS/book.opf"/></rootfiles></container>',
        "OPS/book.opf": '<package><manifest><item id="second" href="text/two.xhtml" media-type="application/xhtml+xml"/>'
        '<item id="first" href="text/one%20here.xhtml#start" media-type="application/xhtml+xml"/>'
        '<item id="external" href="https://example.com/remote.xhtml" media-type="application/xhtml+xml"/>'
        '<item id="traversal" href="../../outside.xhtml" media-type="application/xhtml+xml"/></manifest>'
        '<spine><itemref idref="first"/><itemref idref="second"/><itemref idref="external"/>'
        '<itemref idref="traversal"/></spine></package>',
        "OPS/text/two.xhtml": '<html><head><title>Chapter Two</title></head><body><p>Second</p></body></html>',
        "OPS/text/one here.xhtml": '<html><head><title>Book</title></head><body><h1>Chapter One</h1>'
        '<p>Hello <em>world</em> &amp; EPUB<br/>New line</p><script>ignore</script></body></html>',
        "outside.xhtml": "<p>Must not be extracted</p>",
    })
    assert media.extract_epub_chapters(path) == [
        ("Chapter One", "Chapter One\nHello world & EPUB\nNew line"), ("Chapter Two", "Second"),
    ]


def test_archive_checks_member_and_total_uncompressed_sizes_before_read(monkeypatch, tmp_path):
    path = _archive(tmp_path, "large.docx", {"word/document.xml": "<doc/>", "padding": "x" * 1024})

    def forbid_read(*args, **kwargs):
        pytest.fail("entry reads must follow size validation")

    monkeypatch.setattr(ZipFile, "open", forbid_read)
    monkeypatch.setattr(media, "_MAX_ZIP_UNCOMPRESSED", 512)
    with pytest.raises(ValueError, match="size limit"):
        media.extract_docx_text(path)
    monkeypatch.setattr(media, "_MAX_ZIP_UNCOMPRESSED", 2048)
    monkeypatch.setattr(media, "_MAX_MEMBER_BYTES", 4)
    with pytest.raises(ValueError, match="size limit"):
        media.extract_docx_text(path)


def test_archive_xml_forbids_dtd_even_with_utf16(tmp_path):
    path = _archive(tmp_path, "dtd.docx", {"word/document.xml":
        '<!DOCTYPE doc [<!ENTITY e "expanded">]><doc>&e;</doc>'.encode("utf-16")})
    with pytest.raises(ValueError, match="DOCTYPE"):
        media.extract_docx_text(path)


def test_image_and_caption_composites_have_no_filename_wrapper():
    path = Path("family/dinner.jpg")
    unit = media.build_standalone_image_unit(path)
    assert unit == media.CompositeUnit("image", "<|image|>", (path,))
    assert media.build_caption_composite(" \n", path) == unit
    caption = media.build_caption_composite(" Dinner with friends.  ", path)
    assert (caption.centering_bucket, caption.prompt_text, caption.image_paths) == (
        "composite_vision", "Dinner with friends. <|image|>", (path,),
    )


def test_markdown_section_text_and_local_path_scope(monkeypatch, tmp_path):
    root = tmp_path / "root"
    docs = root / "docs"
    docs.mkdir(parents=True)
    outside = tmp_path / "external.png"
    outside.touch()
    for name in ("flow chart.png", "stub.png", "code.png"):
        (docs / name).touch()
    (root / "second.png").touch()
    (docs / "alias.png").symlink_to(outside)
    monkeypatch.setattr(media.fs_guards, "is_dataless", lambda p: Path(p).name == "stub.png")
    text = (
        '# First\nSee ![Pipeline](flow%20chart.png "Diagram") in context.\n'
        '# Second\n![Preview](../second.png)\n'
        '# Ignored\n![Net](https://example.com/p.png) ![Proto](//example.com/p.png)\n'
        '![Data](data:image/png;base64,AA==) ![Outside](../../external.png) ![Alias](alias.png)\n'
        '![Stub](stub.png) ![Missing](missing.png) ![Encoded](%2e%2e/%2e%2e/external.png)\n'
        '```md\n![Fenced](code.png)\n```\n`![Inline code](code.png)`\n\\![Escaped](code.png)\n'
    )
    units = media.extract_markdown_composites(text, docs / "post.md", root_dir=root)
    assert [(u.centering_bucket, u.prompt_text, u.image_paths) for u in units] == [
        ("composite_vision", "# First\nSee Pipeline in context. <|image|>", (docs.resolve() / "flow chart.png",)),
        ("composite_vision", "# Second\nPreview <|image|>", (root.resolve() / "second.png",)),
    ]
    assert [u.title for u in units] == ["First", "Second"]
    assert len(media.extract_markdown_composites(text, docs / "post.md")) == 1


def test_markdown_watch_eligibility_checks_unresolved_link_and_each_ancestor(monkeypatch, tmp_path):
    root = tmp_path.resolve() / "root"
    docs = root / "docs"
    docs.mkdir(parents=True)
    good = root / "good.png"
    good.touch()
    outside = tmp_path / "outside.png"
    outside.touch()
    for name in ("marked", "Example.app", "state"):
        folder = docs / name
        folder.mkdir()
        (folder / "image.png").touch()
    (docs / "marked" / ".noindex").touch()
    (docs / "link.png").symlink_to(good)
    (docs / "via-link").symlink_to(root, target_is_directory=True)
    (docs / ".env.diagram.png").touch()
    (docs / "stub.png").touch()
    monkeypatch.setattr(media.fs_guards, "is_dataless", lambda path: path.name == "stub.png")
    policy = media.fs_guards.WatchEligibility(root, excluded_trees=[docs / "state"])
    seen = {}

    def eligible(path):
        reason, _ = policy.check(path)
        seen[path] = reason
        return reason is None

    read_candidates = []
    local_file = media._local_file

    def local_candidate(path):
        read_candidates.append(path)
        return local_file(path)

    monkeypatch.setattr(media, "_local_file", local_candidate)
    text = (f"![Outside](../../{outside.name}) ![Diagram](../good.png) "
            "![Marked](marked/image.png) ![Package](Example.app/image.png) ![State](state/image.png) "
            "![Link](link.png) ![Directory link](via-link/good.png) "
            "![Secret](.env.diagram.png) ![Stub](stub.png)")
    units = media.extract_markdown_composites(text, docs / "post.md", root_dir=root, image_eligible=eligible)
    assert read_candidates == [good]
    assert [unit.image_paths for unit in units] == [(good,)]
    assert seen == {
        good: None, docs / "marked" / "image.png": "noindex", docs / "Example.app" / "image.png": "system_package",
        docs / "state" / "image.png": "excluded", docs / "link.png": "symlink",
        docs / "via-link" / "good.png": "symlink", docs / ".env.diagram.png": "path_rule",
        docs / "stub.png": "dataless",
    }


def test_folder_gist_eligibility_caps_and_placeholders():
    paths = [Path(f"img-{i}.png") for i in range(14)]
    assert media.build_folder_gist(paths[:3], folder_context="context", readme_head=" \t") is None
    unit = media.build_folder_gist(paths, folder_context=" Context ", readme_head=" Readme ",
                                   max_thumbnails=25, max_soft_tokens=280)
    assert unit.centering_bucket == "folder_gist" and unit.max_soft_tokens == 70
    assert unit.image_paths == tuple(paths[:12])
    assert unit.prompt_text == "Context Readme " + " ".join(["<|image|>"] * 12)
    four = media.build_folder_gist(paths[:4])
    assert four.image_paths == tuple(paths[:4]) and four.max_soft_tokens == 70
    unit = media.build_folder_gist(paths[:2], readme_head="Readme", max_thumbnails=1)
    assert unit.image_paths == (paths[0],) and unit.prompt_text == "Readme <|image|>"


def test_sample_video_frames_closes_discarded_frames_without_closing_kept(monkeypatch, tmp_path):
    import cv2

    path = tmp_path / "clip.mp4"
    path.touch()
    opened_images = []
    real_fromarray = Image.fromarray

    def tracking_fromarray(arr, *args, **kwargs):
        img = real_fromarray(arr, *args, **kwargs)
        opened_images.append(img)
        return img

    class Capture:
        def __init__(self, _):
            self.index = 0

        def isOpened(self):
            return True

        def get(self, prop):
            return {cv2.CAP_PROP_FPS: 1, cv2.CAP_PROP_FRAME_COUNT: 4}[prop]

        def set(self, prop, index):
            self.index = int(index)
            return True

        def read(self):
            arr = np.zeros((16, 16, 3), dtype=np.uint8)
            if self.index >= 2:
                arr[:, :8] = (255, 255, 255)
            return True, arr

        def release(self):
            pass

    monkeypatch.setattr(media.fs_guards, "is_dataless", lambda _p: False)
    monkeypatch.setattr(cv2, "VideoCapture", Capture)
    monkeypatch.setattr(Image, "fromarray", tracking_fromarray)

    shots = media.sample_video_frames(path, interval_sec=0.5, max_frames=8)
    assert len(opened_images) == 4  # positions 0, 1, 2, 3 (half-second repeats reuse cached frame)
    assert [(s.loc_start, s.loc_end) for s in shots] == [(0.0, 2.0), (2.0, 4.0)]
    kept = {id(s.image) for s in shots}
    for shot in shots:
        assert shot.image.getpixel((0, 0)) is not None
    for img in opened_images:
        if id(img) not in kept:
            with pytest.raises(ValueError, match="closed image"):
                _ = img.im


def test_load_image_input_closes_handles_and_preresize_matches_processor(monkeypatch, tmp_path):
    pytest.importorskip("mlx_vlm", reason="MLX backend test")
    from types import SimpleNamespace

    from mlx_vlm.models.embedding_gemma2.image_processing_embedding_gemma2 import (
        EmbeddingGemma2ImageProcessor,
    )

    from evsearch.engine import EmbeddingEngine, load_image_input

    opened_handles = []
    real_open = Image.open

    def tracked_open(fp, *args, **kwargs):
        handle = real_open(fp, *args, **kwargs)
        opened_handles.append(handle)
        return handle

    rng = np.random.default_rng(7)
    specs = [
        (1080, 1920), (300, 400), (1, 50), (3, 120), (640, 480), (480, 640),
        (512, 512), (240, 320), (720, 1280), (96, 144), (200, 100), (150, 250),
    ]
    sources = []
    caller_imgs = []
    baseline_imgs = []
    for i, (h, w) in enumerate(specs):
        arr = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
        im = Image.fromarray(arr)
        baseline_imgs.append(im)
        if i % 3 == 0:
            p = tmp_path / f"img_{i}.png"
            im.save(p)
            sources.append(p)
        elif i % 3 == 1:
            rgba = im.convert("RGBA")
            caller_imgs.append(rgba)
            sources.append(rgba)
            baseline_imgs[-1] = rgba.convert("RGB")
        else:
            import io

            buf = io.BytesIO()
            im.save(buf, format="PNG")
            sources.append(buf.getvalue())

    with monkeypatch.context() as mp:
        mp.setattr(Image, "open", tracked_open)
        first_loaded = load_image_input(sources[0])
        assert len(opened_handles) == 1 and opened_handles[0].fp is None
        first_loaded.close()

    ip = EmbeddingGemma2ImageProcessor(
        patch_size=16,
        max_soft_tokens=280,
        pooling_kernel_size=3,
        resample=3,
        do_convert_rgb=True,
        do_resize=True,
        do_rescale=True,
        rescale_factor=1.0 / 255.0,
        do_normalize=False,
        image_mean=[0.0, 0.0, 0.0],
        image_std=[1.0, 1.0, 1.0],
    )
    engine = EmbeddingEngine(mode=None, auto_upgrade=False)
    engine._processor = SimpleNamespace(image_processor=ip)

    for budget in (70, 280):
        images, owned, pre_resized = engine._prepare_images_for_processor(sources, max_soft_tokens=budget)
        assert pre_resized is True
        assert len(images) == 12
        ref = ip.preprocess(baseline_imgs, do_resize=True, max_soft_tokens=budget, return_tensors="np")
        opt = ip.preprocess(images, do_resize=False, max_soft_tokens=budget, return_tensors="np")
        for key in ref:
            if isinstance(ref[key], np.ndarray):
                assert np.array_equal(opt[key], ref[key]), (budget, key)
            else:
                assert opt[key] == ref[key], (budget, key)
        for im in owned:
            im.close()
        for caller_im in caller_imgs:
            assert caller_im.getpixel((0, 0)) is not None


def _cached_snapshot_or_skip() -> Path:
    from evsearch.engine import DEFAULT_MODEL_ID, resolve_local_model_path

    try:
        snap = resolve_local_model_path(DEFAULT_MODEL_ID)
    except Exception:
        pytest.skip("Local EmbeddingGemma 2 HF snapshot not available")
    if not (snap / "tokenizer.json").is_file() or not (snap / "processor_config.json").is_file():
        pytest.skip("Local EmbeddingGemma 2 HF snapshot incomplete")
    return snap


def test_fast_tokenizer_and_processor_match_upstream_pretrained():
    pytest.importorskip("mlx_vlm", reason="MLX backend test")
    from mlx_vlm.utils import load_processor
    from transformers import AutoTokenizer

    from evsearch.engine import (
        _load_fast_processor,
        _load_fast_tokenizer,
        _patch_embedding_gemma2_processor,
    )

    snap = _cached_snapshot_or_skip()
    _patch_embedding_gemma2_processor()

    fast_tok = _load_fast_tokenizer(snap)
    ref_tok = AutoTokenizer.from_pretrained(snap)
    assert fast_tok.padding_side == ref_tok.padding_side
    assert fast_tok.model_max_length == ref_tok.model_max_length
    for attr in (
        "bos_token_id", "eos_token_id", "pad_token_id", "unk_token_id",
        "image_token_id", "audio_token_id", "video_token_id",
    ):
        assert getattr(fast_tok, attr) == getattr(ref_tok, attr), attr

    corpus = [
        "Hello world",
        "Análise local em português",
        "日本語のテスト",
        "def f(x): return x + 1",
        "Caption <|image|> audio <|audio|> clip <|video|>",
    ]
    fast_enc = fast_tok(corpus, padding=True, truncation=True, max_length=8192, return_tensors="np")
    ref_enc = ref_tok(corpus, padding=True, truncation=True, max_length=8192, return_tensors="np")
    assert np.array_equal(fast_enc["input_ids"], ref_enc["input_ids"])
    assert np.array_equal(fast_enc["attention_mask"], ref_enc["attention_mask"])

    fast_proc = _load_fast_processor(snap, fast_tok)
    ref_proc = load_processor(snap, add_detokenizer=False)
    img = Image.fromarray(np.random.default_rng(11).integers(0, 255, (48, 64, 3), dtype=np.uint8))
    wave = (0.2 * np.sin(2 * np.pi * 440.0 * np.arange(16000) / 16000.0)).astype(np.float32)

    fast_mm = fast_proc(
        text=["Caption <|image|> and audio <|audio|>"],
        images=[[img]],
        audio=[wave],
        return_tensors="np",
    )
    ref_mm = ref_proc(
        text=["Caption <|image|> and audio <|audio|>"],
        images=[[img]],
        audio=[wave],
        return_tensors="np",
    )
    for key in ("input_ids", "attention_mask", "pixel_values", "image_position_ids", "input_features"):
        assert np.array_equal(fast_mm[key], ref_mm[key]), key


def test_preresize_through_real_processor_matches_raw_resize():
    pytest.importorskip("mlx_vlm", reason="MLX backend test")
    from evsearch.engine import (
        EmbeddingEngine,
        _load_fast_processor,
        _load_fast_tokenizer,
        _patch_embedding_gemma2_processor,
    )

    snap = _cached_snapshot_or_skip()
    _patch_embedding_gemma2_processor()
    proc = _load_fast_processor(snap, _load_fast_tokenizer(snap))

    engine = EmbeddingEngine(mode=None, auto_upgrade=False)
    engine._processor = proc

    rng = np.random.default_rng(19)
    raw_imgs = [
        Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8))
        for h, w in [(1, 50), (3, 120), (300, 500), (800, 1200)]
    ]
    prompt = " ".join(["<|image|>"] * len(raw_imgs))
    for budget in (70, 280):
        pre_imgs, owned, pre_resized = engine._prepare_images_for_processor(raw_imgs, max_soft_tokens=budget)
        assert pre_resized is True
        try:
            opt = proc(
                text=[prompt],
                images=[pre_imgs],
                images_kwargs={"max_soft_tokens": budget, "do_resize": False},
                return_tensors="np",
            )
            ref = proc(
                text=[prompt],
                images=[raw_imgs],
                images_kwargs={"max_soft_tokens": budget},
                return_tensors="np",
            )
            for key in ("input_ids", "attention_mask", "pixel_values", "image_position_ids"):
                assert np.array_equal(opt[key], ref[key]), (budget, key)
        finally:
            for im in owned:
                im.close()
