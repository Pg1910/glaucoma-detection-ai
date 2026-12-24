"""Image quality gate.

The first version rejected images on one number, the variance of the Laplacian.
That number rises with noise and compression and falls on healthy, evenly lit
retinas, so it says little about whether an image can be read. This gate looks at
several properties inside the field of view only and reports each one, so a
rejection always comes with a reason.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import cv2
import numpy as np

from .. import config as C
from .preprocess import fov_mask

LIMITS_PATH = C.MODEL_DIR / "quality.json"

# feature: (reject below, warn below, warn above, reject above). None = no limit.
# scripts/fit_quality.py replaces these with percentiles of the training images.
DEFAULT_LIMITS: dict[str, tuple] = {
    "sharpness": (0.010, 0.020, None, None),
    "brightness": (0.12, 0.20, 0.75, 0.88),
    "contrast": (0.020, 0.035, None, None),
    "evenness": (0.25, 0.40, None, None),
    "coverage": (0.30, 0.45, None, None),
    "redness": (0.36, 0.40, None, None),
}

MESSAGES = {
    "sharpness": "The image is out of focus",
    "brightness": "The exposure is too dark or too bright",
    "contrast": "The contrast is too low to see the vessels",
    "evenness": "The illumination is uneven",
    "coverage": "Too little of the retina is visible",
    "redness": "The colours do not look like a fundus photograph",
}


@dataclass
class QualityReport:
    status: str  # "good", "usable" or "reject"
    score: float  # 0 to 100, for display
    features: dict[str, float]
    issues: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "status": self.status, "score": round(self.score, 1),
            "features": {k: round(v, 4) for k, v in self.features.items()}, "issues": self.issues,
        }


def features(img: np.ndarray) -> dict[str, float]:
    """Quality features of an RGB fundus image already cropped to its field of view."""
    img = cv2.resize(img, (512, 512), interpolation=cv2.INTER_AREA) if img.shape[:2] != (512, 512) else img
    mask = fov_mask(img)
    inner = cv2.erode(mask, np.ones((25, 25), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    if inner.sum() < 2000:
        inner = np.ones(mask.shape, bool)
    f = img.astype(np.float32) / 255.0
    green = f[..., 1]
    lum = f.max(axis=2)
    # Vessel-scale detail relative to local brightness, after removing pixel noise.
    fine = cv2.GaussianBlur(green, (0, 0), 1.0)
    detail = fine - cv2.GaussianBlur(green, (0, 0), 4.0)
    local = cv2.GaussianBlur(green, (0, 0), 16.0) + 0.05
    gx, gy = cv2.Sobel(fine, cv2.CV_32F, 1, 0), cv2.Sobel(fine, cv2.CV_32F, 0, 1)
    grad = np.sqrt(gx**2 + gy**2) / local
    broad = cv2.GaussianBlur(lum, (0, 0), 24.0)[inner]
    rgb = f[inner].mean(axis=0)
    return {
        "sharpness": float(np.percentile(grad[inner], 90)),
        "brightness": float(lum[inner].mean()),
        "contrast": float((detail / local)[inner].std()),
        "evenness": float(np.percentile(broad, 5) / (np.percentile(broad, 95) + 1e-6)),
        "coverage": float(mask.mean()),
        "redness": float(rgb[0] / (rgb.sum() + 1e-6)),
    }


def load_limits() -> dict[str, tuple]:
    if LIMITS_PATH.exists():
        return {k: tuple(v) for k, v in json.loads(LIMITS_PATH.read_text())["limits"].items()}
    return DEFAULT_LIMITS


def assess(img: np.ndarray, limits: dict[str, tuple] | None = None) -> QualityReport:
    limits = limits or load_limits()
    feats = features(img)
    issues, margins = [], []
    for name, (rej_lo, warn_lo, warn_hi, rej_hi) in limits.items():
        v, level, margin = feats[name], None, 1.0
        if rej_lo is not None:
            margin = min(margin, (v - rej_lo) / max(warn_lo - rej_lo, 1e-6))
            level = "reject" if v < rej_lo else "warn" if v < warn_lo else level
        if rej_hi is not None:
            margin = min(margin, (rej_hi - v) / max(rej_hi - warn_hi, 1e-6))
            level = "reject" if v > rej_hi else "warn" if v > warn_hi and level is None else level
        margins.append(float(np.clip(margin, 0, 1)))
        if level:
            issues.append({"check": name, "level": level, "message": MESSAGES[name], "value": round(v, 4)})
    status = "reject" if any(i["level"] == "reject" for i in issues) else "usable" if issues else "good"
    # The worst check dominates: one failed property makes an image unreadable.
    return QualityReport(status, 100 * (0.6 * min(margins) + 0.4 * float(np.mean(margins))), feats, issues)
