"""Bounded validation and safe persistence for user-supplied images."""

from __future__ import annotations

import hashlib
from io import BytesIO
from pathlib import Path

from PIL import Image, UnidentifiedImageError


MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_UPLOAD_PIXELS = 16_000_000
_FORMAT_SUFFIXES = {"JPEG": ".jpg", "PNG": ".png"}


class UploadValidationError(ValueError):
    """Raised when an upload is unsafe or unsupported."""


def persist_validated_upload(
    payload: bytes,
    destination: Path,
    *,
    max_bytes: int = MAX_UPLOAD_BYTES,
    max_pixels: int = MAX_UPLOAD_PIXELS,
) -> Path:
    """Validate image bytes and persist them under a content-derived safe name."""
    if not payload:
        raise UploadValidationError("The uploaded file is empty.")
    if len(payload) > max_bytes:
        raise UploadValidationError(
            f"The uploaded file exceeds the {max_bytes // (1024 * 1024)} MiB limit."
        )

    try:
        with Image.open(BytesIO(payload)) as image:
            image_format = image.format
            width, height = image.size
            if image_format not in _FORMAT_SUFFIXES:
                raise UploadValidationError("Only genuine PNG and JPEG images are accepted.")
            if width <= 0 or height <= 0 or width * height > max_pixels:
                raise UploadValidationError(
                    f"Image dimensions exceed the {max_pixels:,}-pixel limit."
                )
            image.verify()
    except UploadValidationError:
        raise
    except (Image.DecompressionBombError, OSError, UnidentifiedImageError) as exc:
        raise UploadValidationError("The upload is not a valid PNG or JPEG image.") from exc

    destination.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(payload).hexdigest()
    output = destination / f"{digest}{_FORMAT_SUFFIXES[image_format]}"
    if not output.exists():
        output.write_bytes(payload)
    return output
