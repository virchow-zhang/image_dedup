"""Shared first-frame decoder. Coordinates always refer to the displayed image."""

import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".gif",
    ".webp",
    ".svs",
    ".ndpi",
    ".vsi",
}
EXCLUDE_DIRS = {
    "visualization",
    "venv",
    ".venv",
    ".git",
    "__pycache__",
    "node_modules",
    "_thumbnails",
}


def discover(root, issues=None):
    def failed(exc):
        if issues is None:
            raise exc
        issues.append(dict(path=exc.filename, stage="目录", error=str(exc)))

    paths = []
    for directory, folders, names in os.walk(root, onerror=failed):
        folders[:] = sorted(set(folders) - EXCLUDE_DIRS)
        for name in names:
            path = Path(directory, name)
            if path.suffix.lower() in IMAGE_EXTENSIONS and path.is_file():
                paths.append(str(path))
    return sorted(paths)


def stretch(values):
    x = np.asarray(values, dtype=np.float32)
    finite = np.isfinite(x)
    if not finite.any():
        raise ValueError("没有有限像素值")
    valid = x[finite]
    low, high = np.percentile(valid, (1, 99))
    if high <= low:  # sparse fluorescent signals
        low, high = valid.min(), valid.max()
    if high <= low:
        return np.zeros(x.shape, np.uint8)
    return np.clip((np.where(finite, x, low) - low) * (255 / (high - low)), 0, 255).astype(np.uint8)


def decode(path, limit=None, color=False):
    with Image.open(path) as im:
        size = im.size
        if im.getexif().get(274) in (5, 6, 7, 8):
            size = size[::-1]
        if limit and im.format == "JPEG":
            im.draft("RGB" if color else "L", (limit, limit))
        im = ImageOps.exif_transpose(im)
        if im.mode.startswith("I") or im.mode == "F":
            arr = stretch(im)
            if color:
                arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
        else:
            arr = np.asarray(im.convert("RGB" if color else "L"))
            if color:
                arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    h, w = arr.shape[:2]
    if limit and max(h, w) > limit:
        s = limit / max(h, w)
        arr = cv2.resize(
            arr, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA
        )
    return np.ascontiguousarray(arr), size


def read_gray_capped(path, max_dim=1024):
    try:
        return decode(path, max_dim)[0]
    except (OSError, ValueError, Image.DecompressionBombError, cv2.error):
        return None


def original_box(box, shape, record):
    """Map both edges independently to avoid accumulating rounding errors."""
    x, y, w, h = box
    sx, sy = record.width / shape[1], record.height / shape[0]
    left, top = round(x * sx), round(y * sy)
    return [
        left,
        top,
        min(record.width, round((x + w) * sx)) - left,
        min(record.height, round((y + h) * sy)) - top,
    ]
