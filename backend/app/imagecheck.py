"""Decode and check an uploaded image before inference.

Checks: real image content (not just the file extension), allowed formats, decompression bombs, minimum size,
EXIF rotation (phone photos), RGB conversion, and downscaling of very large photos. Boxes are predicted on the
downscaled image and mapped back to the original size with `scale_back`.
"""

from __future__ import annotations

import io
from dataclasses import dataclass

from PIL import Image, ImageOps, UnidentifiedImageError

ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
Image.MAX_IMAGE_PIXELS = 60_000_000  # refuse decompression bombs


class ImageCheckError(ValueError):
    def __init__(self, code: str, message: str, status: int = 400):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status


@dataclass
class PreparedImage:
    image: Image.Image       # RGB, possibly downscaled, used for inference
    original_size: tuple[int, int]
    scale_back: float        # multiply predicted coordinates by this to get original-size coordinates


def prepare(data: bytes, min_side: int, max_side: int) -> PreparedImage:
    if not data:
        raise ImageCheckError("empty_file", "The uploaded file is empty.")
    try:
        img = Image.open(io.BytesIO(data))
        fmt = img.format
        img.load()
    except Image.DecompressionBombError:
        raise ImageCheckError("image_too_large", "The image has too many pixels.", 413)
    except (UnidentifiedImageError, OSError, SyntaxError):
        raise ImageCheckError("invalid_image", "The file could not be read as an image.")
    if fmt not in ALLOWED_FORMATS:
        raise ImageCheckError("unsupported_type", "Unsupported image type. Use a JPG, PNG or WEBP image.", 415)

    img = ImageOps.exif_transpose(img)
    if img.mode != "RGB":
        # Flatten transparency onto white so transparent PNGs do not turn black.
        if img.mode in ("RGBA", "LA", "P"):
            img = img.convert("RGBA")
            bg = Image.new("RGB", img.size, (255, 255, 255))
            bg.paste(img, mask=img.split()[-1])
            img = bg
        else:
            img = img.convert("RGB")

    w, h = img.size
    if min(w, h) < min_side:
        raise ImageCheckError("image_too_small", f"The image is too small. Use one at least {min_side} px on each side.")

    factor = 1.0
    if max(w, h) > max_side:
        factor = max_side / max(w, h)
        img = img.resize((max(1, round(w * factor)), max(1, round(h * factor))), Image.Resampling.LANCZOS)
    return PreparedImage(img, (w, h), 1.0 / factor)
