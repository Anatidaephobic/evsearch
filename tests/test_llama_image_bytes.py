"""llama.cpp picture bytes: same pixels as before, sent as uncompressed BMP."""

from __future__ import annotations

import io

import pytest
from PIL import Image


@pytest.mark.parametrize("size,expected", [((500, 375), (768, 576)), ((900, 800), (900, 800)), ((4000, 3000), (2048, 1536))])
def test_llama_image_bytes_bmp(size, expected):
    engine_llama = pytest.importorskip("evsearch.engine_llama")
    src = Image.new("RGB", size, (10, 120, 200))
    data = engine_llama._image_bytes(src)
    with Image.open(io.BytesIO(data)) as im:
        assert im.format == "BMP"
        assert im.size == expected
        assert im.getpixel((5, 5)) == (10, 120, 200)
