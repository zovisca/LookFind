import io

import pytest
from PIL import Image

from app.imagecheck import ImageCheckError, prepare


def _png(w, h, mode="RGB", fmt="PNG"):
    buf = io.BytesIO()
    Image.new(mode, (w, h), (200, 100, 50, 0) if mode == "RGBA" else (200, 100, 50)).save(buf, fmt)
    return buf.getvalue()


def test_valid_image_passes():
    p = prepare(_png(400, 300), 64, 1333)
    assert p.image.size == (400, 300) and p.scale_back == 1.0


def test_large_image_is_downscaled_and_scale_back_is_set():
    p = prepare(_png(4000, 2000), 64, 1000)
    assert p.image.size == (1000, 500)
    assert p.original_size == (4000, 2000)
    assert abs(p.scale_back - 4.0) < 1e-9


def test_transparent_png_becomes_rgb():
    assert prepare(_png(200, 200, "RGBA"), 64, 1333).image.mode == "RGB"


@pytest.mark.parametrize(
    "data, code",
    [
        (b"", "empty_file"),
        (b"not an image at all", "invalid_image"),
        (_png(30, 300), "image_too_small"),
        (_png(200, 200, fmt="BMP"), "unsupported_type"),
    ],
)
def test_rejections(data, code):
    with pytest.raises(ImageCheckError) as e:
        prepare(data, 64, 1333)
    assert e.value.code == code
