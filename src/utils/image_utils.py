# src/utils/image_utils.py
"""Shared image I/O helpers for pipeline stages."""

import base64
from pathlib import Path
from typing import Tuple, Optional


_MIME_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
}


def get_mime_type(path: Path) -> str:
    """Return MIME type for an image path based on file extension."""
    return _MIME_TYPES.get(path.suffix.lower(), "image/jpeg")


def resolve_image_path(
    base_dir: Path, img_key: str
) -> Tuple[Optional[Path], Optional[str]]:
    """
    Resolve an image path from base_dir + img_key.

    Returns:
        (path, None) if the file exists.
        (None, error_message) if it does not.
    """
    img_path = base_dir / img_key
    if not img_path.exists():
        return None, f"Image not found: {img_path}"
    return img_path, None


def load_image_as_base64(path: Path) -> Tuple[str, str]:
    """
    Load an image file and return (base64_string, mime_type).
    """
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    return b64, get_mime_type(path)


def save_base64_image(b64_str: str, path: Path) -> None:
    """Decode a base64 string and write image bytes to path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    image_bytes = base64.b64decode(b64_str)
    with open(path, "wb") as f:
        f.write(image_bytes)


def load_image_as_pil(path: Path):
    """Load an image as a PIL RGB Image. Imports PIL lazily."""
    from PIL import Image
    return Image.open(path).convert("RGB")
