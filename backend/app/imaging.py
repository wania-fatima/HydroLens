"""Server-side image validation and preprocessing (Module 2: FR3.4, FR3.5, FR3.6, SEC-3).

validate_upload  checks the real file signature (magic bytes), that it matches the declared type,
                 that Pillow can decode it, and that its dimensions are sensible
preprocess       EXIF-rotates, converts to RGB, shrinks the longest side to 1024 px (LI-4: larger
                 images are reduced, smaller ones are left as they are) and makes a 256 px thumbnail
"""
import io
from dataclasses import dataclass

from PIL import Image, ImageOps, UnidentifiedImageError

from app.config import get_settings

settings = get_settings()

SIGNATURES = {
    "image/jpeg": (b"\xff\xd8\xff",),
    "image/png": (b"\x89PNG\r\n\x1a\n",),
}
EXTENSIONS = {"image/jpeg": ".jpg", "image/png": ".png"}
MIN_SIDE = 32
MAX_PIXELS = 50_000_000  # 50 MP; anything larger in a <=10 MB file is a "decompression bomb"
Image.MAX_IMAGE_PIXELS = MAX_PIXELS


class InvalidImage(ValueError):
    """Message is shown to the user, so it states the cause and the fix (USE-2)."""


@dataclass
class ValidImage:
    mime: str
    width: int
    height: int


def sniff_mime(data: bytes) -> str | None:
    for mime, sigs in SIGNATURES.items():
        if any(data.startswith(s) for s in sigs):
            return mime
    return None


def validate_upload(data: bytes, declared_mime: str | None, filename: str) -> ValidImage:
    if not data:
        raise InvalidImage(f"File {filename} is empty. Please choose a valid JPEG or PNG image.")
    if len(data) > settings.max_upload_bytes:
        raise InvalidImage(f"File {filename} is larger than {settings.max_upload_mb} MB. "
                           "Please upload a smaller image.")
    real = sniff_mime(data)
    if real is None:
        raise InvalidImage(f"File {filename} is not supported. Please upload a JPEG or PNG image.")
    declared = (declared_mime or "").lower().replace("image/jpg", "image/jpeg")
    if declared and declared != real:
        # SEC-3: content does not match the declared type (e.g. a renamed file)
        raise InvalidImage(f"File {filename} says it is {declared} but its content is {real}. "
                           "Please upload the original image file.")
    try:
        with Image.open(io.BytesIO(data)) as im:
            w, h = im.size
            im.verify()  # structural check without decoding all pixels
    except Image.DecompressionBombError:
        raise InvalidImage(f"File {filename} has too many pixels. Please upload an image under 50 megapixels.") from None
    except (UnidentifiedImageError, OSError, SyntaxError):
        raise InvalidImage(f"File {filename} is damaged or incomplete. Please upload a valid JPEG or PNG image.") from None
    if w * h > MAX_PIXELS:
        raise InvalidImage(f"File {filename} has too many pixels. Please upload an image under 50 megapixels.")
    if min(w, h) < MIN_SIDE:
        raise InvalidImage(f"File {filename} is too small ({w}x{h}). Please upload an image at least "
                           f"{MIN_SIDE} pixels on each side.")
    return ValidImage(real, w, h)


@dataclass
class Prepared:
    processed: Image.Image  # RGB, longest side <= 1024
    thumbnail: Image.Image  # RGB, longest side <= 256


def preprocess(data: bytes) -> Prepared:
    with Image.open(io.BytesIO(data)) as im:
        im = ImageOps.exif_transpose(im)  # phone photos: apply the camera's rotation flag
        if im.mode in ("RGBA", "LA", "P"):
            im = im.convert("RGBA")
            bg = Image.new("RGB", im.size, (0, 0, 0))
            bg.paste(im, mask=im.split()[-1])  # transparent areas become black, like deep water
            im = bg
        im = im.convert("RGB")
        processed = im.copy()
    processed.thumbnail((settings.process_max_side, settings.process_max_side), Image.LANCZOS)
    thumb = processed.copy()
    thumb.thumbnail((settings.thumbnail_size, settings.thumbnail_size), Image.LANCZOS)
    return Prepared(processed, thumb)
