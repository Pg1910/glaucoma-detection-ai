"""Optic-nerve-head measurements computed from the disc and cup masks."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np


@dataclass
class DiscMetrics:
    valid: bool
    vcdr: float = float("nan")  # vertical cup-to-disc ratio
    hcdr: float = float("nan")  # horizontal cup-to-disc ratio
    acdr: float = float("nan")  # area cup-to-disc ratio
    rim_area_ratio: float = float("nan")  # rim area / disc area
    rim_inferior: float = float("nan")  # rim widths, as a fraction of disc diameter
    rim_superior: float = float("nan")
    rim_nasal: float = float("nan")
    rim_temporal: float = float("nan")
    min_rim: float = float("nan")  # thinnest rim over all directions
    min_rim_angle: float = float("nan")  # degrees, 0 = image right, counter-clockwise
    isnt_ok: bool | None = None
    disc_height: float = 0.0
    disc_width: float = 0.0

    def to_dict(self) -> dict:
        out = {}
        for k, v in asdict(self).items():
            if isinstance(v, (float, np.floating)):
                v = None if not np.isfinite(v) else round(float(v), 4)
            elif isinstance(v, np.bool_):
                v = bool(v)
            out[k] = v
        return out


def largest_component(mask: np.ndarray) -> np.ndarray:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    if n <= 1:
        return np.zeros_like(mask, dtype=np.uint8)
    return (lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)


def fill_holes(mask: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return cv2.drawContours(np.zeros(mask.shape, np.uint8), contours, -1, 1, cv2.FILLED)


def clean_masks(disc: np.ndarray, cup: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One filled region each, with the cup constrained to lie inside the disc."""
    disc = fill_holes(largest_component(disc))
    cup = fill_holes(largest_component(cup & disc))
    return disc, cup & disc


def fit_ellipse_mask(mask: np.ndarray) -> np.ndarray:
    """Replace a mask by its best-fit ellipse, removing vessel-shaped notches."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return mask.astype(np.uint8)
    c = max(contours, key=cv2.contourArea)
    if len(c) < 20:
        return mask.astype(np.uint8)
    return cv2.ellipse(np.zeros(mask.shape, np.uint8), cv2.fitEllipse(cv2.convexHull(c)), 1, cv2.FILLED)


def _extent(mask: np.ndarray, axis: int) -> int:
    idx = np.where(mask.any(axis=axis))[0]
    return int(idx[-1] - idx[0] + 1) if idx.size else 0


def _radii(mask: np.ndarray, cx: float, cy: float, angles: np.ndarray) -> np.ndarray:
    """Distance from a centre to the mask edge along each direction."""
    reach = np.arange(0, max(mask.shape), 0.5)
    xs = np.clip(np.round(cx + np.cos(angles)[:, None] * reach), 0, mask.shape[1] - 1).astype(int)
    ys = np.clip(np.round(cy - np.sin(angles)[:, None] * reach), 0, mask.shape[0] - 1).astype(int)
    hit = mask[ys, xs] > 0
    last = np.where(hit.any(1), hit.shape[1] - 1 - np.argmax(hit[:, ::-1], axis=1), 0)
    return reach[last]


def measure(disc: np.ndarray, cup: np.ndarray, nasal_on_right: bool | None = None) -> DiscMetrics:
    """Measure cup-to-disc ratios and rim widths.

    ``nasal_on_right`` is the image side of the nose: True for a right eye in the
    usual orientation. Without it, nasal and temporal rims are left undefined.
    """
    disc, cup = disc.astype(np.uint8), cup.astype(np.uint8)
    dh, dw = _extent(disc, 1), _extent(disc, 0)
    if dh < 12 or dw < 12:
        return DiscMetrics(valid=False)
    ch, cw = _extent(cup, 1), _extent(cup, 0)
    da, ca = float(disc.sum()), float(cup.sum())
    m = DiscMetrics(
        valid=True,
        vcdr=ch / dh,
        hcdr=cw / dw,
        acdr=ca / da,
        rim_area_ratio=1 - ca / da,
        disc_height=float(dh),
        disc_width=float(dw),
    )
    ref = cup if ca > 0 else disc
    ys, xs = np.where(ref > 0)
    cx, cy = float(xs.mean()), float(ys.mean())
    deg = np.arange(0, 360, 2)
    ang = np.deg2rad(deg)
    diameter = (dh + dw) / 2
    cup_r = _radii(cup, cx, cy, ang) if ca > 0 else np.zeros(len(deg))
    rim = np.clip(_radii(disc, cx, cy, ang) - cup_r, 0, None) / diameter

    def sector(centre: float, half: float = 20) -> float:
        d = np.abs((deg - centre + 180) % 360 - 180)
        return float(rim[d <= half].mean())

    m.rim_superior, m.rim_inferior = sector(90), sector(270)
    right, left = sector(0), sector(180)
    if nasal_on_right is not None:
        m.rim_nasal, m.rim_temporal = (right, left) if nasal_on_right else (left, right)
        m.isnt_ok = bool(m.rim_inferior >= m.rim_superior >= m.rim_nasal >= m.rim_temporal)
    k = int(np.argmin(rim))
    m.min_rim, m.min_rim_angle = float(rim[k]), float(deg[k])
    return m


def rim_profile(disc: np.ndarray, cup: np.ndarray, step: int = 5) -> list[dict]:
    """Rim width by direction, for the polar plot in the interface."""
    if disc.sum() == 0:
        return []
    ys, xs = np.where((cup if cup.sum() else disc) > 0)
    deg = np.arange(0, 360, step)
    ang = np.deg2rad(deg)
    diameter = (_extent(disc, 1) + _extent(disc, 0)) / 2
    cup_r = _radii(cup, xs.mean(), ys.mean(), ang) if cup.sum() else np.zeros(len(deg))
    rim = np.clip(_radii(disc, xs.mean(), ys.mean(), ang) - cup_r, 0, None) / diameter
    return [{"angle": int(a), "rim": round(float(r), 4)} for a, r in zip(deg, rim)]


# Order of the numeric features given to the fusion classifier.
FEATURES = ("vcdr", "hcdr", "acdr", "rim_inferior", "rim_superior", "min_rim", "disc_aspect", "valid")


def feature_vector(m: DiscMetrics) -> np.ndarray:
    if not m.valid:
        return np.zeros(len(FEATURES), np.float32)
    vals = [m.vcdr, m.hcdr, m.acdr, m.rim_inferior, m.rim_superior, m.min_rim, m.disc_height / m.disc_width, 1.0]
    return np.nan_to_num(np.asarray(vals, np.float32), nan=0.0, posinf=0.0, neginf=0.0)
