"""llama.cpp picture bytes, sent as uncompressed BMP."""

from __future__ import annotations

import io

import pytest
from PIL import Image


@pytest.mark.parametrize("size,expected", [((500, 375), (768, 576)), ((900, 800), (900, 800)), ((4000, 3000), (2048, 1536))])
def test_llama_image_bytes_bmp(size, expected):
    engine_llama = pytest.importorskip("evsearch.engine_llama")
    src = Image.new("RGB", size, (10, 120, 200))
    data = engine_llama._image_bytes(src, None)
    with Image.open(io.BytesIO(data)) as im:
        assert im.format == "BMP"
        assert im.size == expected
        assert im.getpixel((5, 5)) == (10, 120, 200)


@pytest.mark.parametrize("budget,expected", [(None, (768, 576)), (70, (432, 336)), (140, (624, 480)), (280, (768, 576))])
def test_llama_image_bytes_budget(budget, expected):
    """Budgets under llama-server's own 280 cap are sized like Google's processor."""
    engine_llama = pytest.importorskip("evsearch.engine_llama")
    with Image.open(io.BytesIO(engine_llama._image_bytes(Image.new("RGB", (500, 375)), budget))) as im:
        assert im.size == expected


def test_llama_image_bytes_default_is_140():
    engine_llama = pytest.importorskip("evsearch.engine_llama")
    with Image.open(io.BytesIO(engine_llama._image_bytes(Image.new("RGB", (500, 375))))) as im:
        assert im.size == (624, 480)
    with pytest.raises(ValueError):
        engine_llama._image_bytes(Image.new("RGB", (64, 64)), 100)
