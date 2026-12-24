"""Deterministic image geometry: field-of-view cropping and optic-nerve crops."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .. import config as C


@dataclass(frozen=True)
class Box:
    """Square crop in source-pixel coordinates. It may extend past the image."""

    x: int
    y: int
    size: int

    def to_dict(self) -> dict:
        return {"x": self.x, "y": self.y, "size": self.size}


def read_rgb(path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    return decode_rgb(data)


def decode_rgb(data: bytes | np.ndarray) -> np.ndarray:
    buf = np.frombuffer(data, np.uint8) if isinstance(data, (bytes, bytearray)) else data
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("The file is not a readable image")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def crop(img: np.ndarray, box: Box, size: int | None = None, interp=cv2.INTER_AREA) -> np.ndarray:
    """Cut a square box, padding with zeros outside the image, and resize it."""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = box.x, box.y, box.x + box.size, box.y + box.size
    cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    out = np.zeros((box.size, box.size) + img.shape[2:], img.dtype)
    if cx1 > cx0 and cy1 > cy0:
        out[cy0 - y0 : cy1 - y0, cx0 - x0 : cx1 - x0] = img[cy0:cy1, cx0:cx1]
    if size and size != box.size:
        if interp == cv2.INTER_AREA and size > box.size:
            interp = cv2.INTER_CUBIC
        out = cv2.resize(out, (size, size), interpolation=interp)
    return out


def paste(mask: np.ndarray, box: Box, shape: tuple[int, int], interp=cv2.INTER_LINEAR) -> np.ndarray:
    """Inverse of :func:`crop`: put a crop-space map back into the source frame."""
    h, w = shape
    resized = cv2.resize(mask, (box.size, box.size), interpolation=interp)
    out = np.zeros((h, w), resized.dtype)
    x0, y0, x1, y1 = box.x, box.y, box.x + box.size, box.y + box.size
    cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    if cx1 > cx0 and cy1 > cy0:
        out[cy0:cy1, cx0:cx1] = resized[cy0 - y0 : cy1 - y0, cx0 - x0 : cx1 - x0]
    return out


def fov_mask(img: np.ndarray) -> np.ndarray:
    """Binary mask of the illuminated retina (the circular field of view)."""
    small_w = 256
    scale = small_w / img.shape[1]
    small = cv2.resize(img, (small_w, max(1, int(round(img.shape[0] * scale)))), interpolation=cv2.INTER_AREA)
    lum = cv2.GaussianBlur(small.max(axis=2), (5, 5), 0)
    corner = np.concatenate([lum[:6, :6].ravel(), lum[:6, -6:].ravel(), lum[-6:, :6].ravel(), lum[-6:, -6:].ravel()])
    # Background level is read from the corners. It is capped so that crops with
    # no black border are treated as fully illuminated.
    thresh = min(max(float(np.median(corner)) + 12, 18), 40)
    mask = (lum > thresh).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n > 1:
        mask = (lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    return cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)


def fov_box(img: np.ndarray) -> Box:
    """Square box around the field of view, so the retina always fills the input."""
    h, w = img.shape[:2]
    ys, xs = np.where(fov_mask(img) > 0)
    if xs.size < 0.05 * h * w:
        size = max(h, w)
        return Box((w - size) // 2, (h - size) // 2, size)
    x0, x1 = np.percentile(xs, [0.1, 99.9])
    y0, y1 = np.percentile(ys, [0.1, 99.9])
    size = int(round(max(x1 - x0, y1 - y0) * 1.01)) + 1
    return Box(int(round((x0 + x1 - size) / 2)), int(round((y0 + y1 - size) / 2)), size)


def roi_box(disc: np.ndarray, multiple: float = C.ROI_DISC_MULTIPLE) -> Box | None:
    """Square crop centred on a binary disc mask, scaled to the disc diameter."""
    ys, xs = np.where(disc > 0)
    if xs.size == 0:
        return None
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    size = int(round(max(x1 - x0 + 1, y1 - y0 + 1) * multiple))
    return Box(int(round((x0 + x1 + 1 - size) / 2)), int(round((y0 + y1 + 1 - size) / 2)), size)


def normalise(img: np.ndarray) -> np.ndarray:
    """RGB uint8 HWC to normalised float32 CHW."""
    x = img.astype(np.float32) / 255.0
    x = (x - np.asarray(C.MEAN, np.float32)) / np.asarray(C.STD, np.float32)
    return x.transpose(2, 0, 1)
