"""Image decoding: HEIC support and a clear error for files that aren't readable images."""

from __future__ import annotations

import io

import pytest
from _heic_sample import HEIC_BYTES, HEIC_CENTER_RGB, HEIC_SIZE
from PIL import Image

from evsearch.engine_common import ImageDecodeError, load_image_input, register_heif


def test_heic_photos_decode(tmp_path):
    assert register_heif()
    path = tmp_path / "IMG_0001.HEIC"
    path.write_bytes(HEIC_BYTES)
    for source in (path, str(path), HEIC_BYTES):
        image = load_image_input(source)
        assert image.mode == "RGB" and image.size == HEIC_SIZE
        center = image.getpixel((HEIC_SIZE[0] // 2, HEIC_SIZE[1] // 2))
        assert all(abs(a - b) <= 8 for a, b in zip(center, HEIC_CENTER_RGB))


def test_unreadable_images_raise_image_decode_error(tmp_path):
    garbage = tmp_path / "broken.heic"
    garbage.write_bytes(b"not really a photo")
    with pytest.raises(ImageDecodeError, match="broken.heic"):
        load_image_input(garbage)
    truncated = tmp_path / "cut.png"
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (1, 2, 3)).save(buf, format="PNG")
    truncated.write_bytes(buf.getvalue()[:60])
    with pytest.raises(ImageDecodeError):
        load_image_input(truncated)
    with pytest.raises(ImageDecodeError):
        load_image_input(b"\x00\x01")
    # A missing file isn't a decoding problem.
    with pytest.raises(FileNotFoundError):
        load_image_input(tmp_path / "missing.jpg")


def _rotated_jpeg(path, orientation=6):
    """A 60x40 photo, left half red and right half blue, stored sideways with an EXIF orientation tag."""
    image = Image.new("RGB", (60, 40), (220, 20, 20))
    image.paste((20, 20, 220), (30, 0, 60, 40))
    exif = Image.Exif()
    exif[0x0112] = orientation
    image.save(path, format="JPEG", quality=95, exif=exif)


def test_photos_are_turned_upright(tmp_path):
    path = tmp_path / "phone.jpg"
    _rotated_jpeg(path, orientation=6)  # "Rotate 90 CW to display", as phones save portrait shots.
    image = load_image_input(path)
    assert image.size == (40, 60)
    top, bottom = image.getpixel((20, 5)), image.getpixel((20, 55))
    assert top[0] > 150 and top[2] < 100  # The red half is now on top.
    assert bottom[2] > 150 and bottom[0] < 100


def test_thumbnails_are_turned_upright(tmp_path):
    from evsearch.server_library import _image_thumbnail

    path = tmp_path / "phone.jpg"
    _rotated_jpeg(path, orientation=8)
    with Image.open(io.BytesIO(_image_thumbnail(path, 256))) as thumb:
        assert thumb.size == (40, 60)


def test_very_large_images_are_decoded_smaller(tmp_path, monkeypatch):
    from evsearch import engine_common

    monkeypatch.setattr(engine_common, "LARGE_IMAGE_PIXELS", 10_000)
    monkeypatch.setattr(engine_common, "LARGE_IMAGE_MAX_SIDE", 64)
    for name in ("pano.png", "pano.jpg"):
        path = tmp_path / name
        Image.new("RGB", (400, 100), (90, 140, 200)).save(path)
        image = load_image_input(path)
        assert max(image.size) == 64 and image.size[0] == 4 * image.size[1]


def test_panoramas_beyond_pillows_default_limit_are_read(tmp_path, monkeypatch):
    # Pillow refuses images over about 179 megapixels by default; scale that down for the test.
    from evsearch import engine_common

    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 2_000)
    monkeypatch.setattr(engine_common, "MAX_DECODE_PIXELS", 40_000)
    monkeypatch.setattr(engine_common, "_heif_registered", None)  # Apply the limit again.
    path = tmp_path / "pano.png"
    Image.new("RGB", (200, 100), (10, 10, 10)).save(path)  # 20,000 pixels: over Pillow's limit, under ours.
    assert load_image_input(path).size == (200, 100)
    Image.new("RGB", (400, 200), (10, 10, 10)).save(path)  # 80,000 pixels: a likely decompression bomb.
    with pytest.raises(ImageDecodeError, match="pano.png"):
        load_image_input(path)


@pytest.mark.skipif(not __import__("PIL.features").features.check("avif"), reason="Pillow built without AVIF")
def test_avif_and_heif_photos_decode(tmp_path):
    from _heic_sample import HEIC_BYTES

    avif = tmp_path / "photo.avif"
    Image.new("RGB", (48, 32), (200, 60, 30)).save(avif)
    assert load_image_input(avif).size == (48, 32)
    heif = tmp_path / "photo.heif"
    heif.write_bytes(HEIC_BYTES)
    assert load_image_input(heif).size == HEIC_SIZE


def test_new_photo_types_are_watched():
    from pathlib import Path

    from evsearch import fs_guards
    from evsearch.watch_v2 import _classify_watch_kind

    for name in ("a.avif", "b.HEIF", "c.heic"):
        assert _classify_watch_kind(Path(name)) == "image"
        assert Path(name).suffix.lower() in fs_guards._MEDIA_EXTENSIONS["image"]
