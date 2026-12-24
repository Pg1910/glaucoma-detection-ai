"""The complete pipeline: bytes in, structured finding out."""

from __future__ import annotations

import base64
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch

from .. import __version__
from .. import config as C
from ..data.preprocess import crop, decode_rgb, fov_box, normalise
from ..data.quality import assess
from ..evaluation.calibration import at_prevalence, sigmoid
from ..evaluation.evaluate import load_model
from .explain import relevance
from .morphology import FEATURES, feature_vector, measure, rim_profile
from .segment import Segmenter

MAX_PIXELS = 60_000_000
DISAGREEMENT = 0.3  # gap between branch scores worth telling the reader about


class ImageRejected(ValueError):
    """The upload cannot be analysed. The message is shown to the user."""


def _png(img: np.ndarray) -> str:
    return "data:image/png;base64," + base64.b64encode(cv2.imencode(".png", img)[1]).decode()


def _jpg(rgb: np.ndarray) -> str:
    buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])[1]
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


def _outline(mask: np.ndarray, to_unit) -> list[list[float]]:
    """Largest contour as points in unit coordinates, for crisp vector overlays."""
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return []
    c = max(cs, key=cv2.contourArea)[:, 0].astype(np.float32)
    n = len(c)
    if n > 16:  # circular smoothing removes the pixel staircase
        k = max(3, n // 40) | 1
        pad = np.concatenate([c[-k:], c, c[:k]])
        c = np.stack([np.convolve(pad[:, i], np.ones(k) / k, "same")[k:-k] for i in (0, 1)], 1)
        c = c[:: max(1, n // 120)]
    return [[round(float(v), 5) for v in to_unit(x + 0.5, y + 0.5)] for x, y in c]


def _heat(cam: np.ndarray) -> str:
    """Relevance as a transparent single-hue PNG; the interface picks the strength."""
    m = cv2.resize(cam.astype(np.float32), (448, 448), interpolation=cv2.INTER_CUBIC).clip(0, 1)
    m = cv2.GaussianBlur(m, (0, 0), 7)
    m = m / max(float(m.max()), 1e-6)
    stops = np.array([[255, 214, 92], [255, 140, 60], [214, 40, 70]], np.float32)  # RGB, low to high
    t = m * 2
    i = np.clip(t.astype(int), 0, 1)
    rgb = stops[i] + (stops[i + 1] - stops[i]) * (t - i)[..., None]
    rgba = np.dstack([rgb[..., ::-1], 255 * m**1.2]).astype(np.uint8)
    return _png(rgba)


class Engine:
    def __init__(self, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.cal = json.loads((C.MODEL_DIR / "calibration.json").read_text())
        self.segmenter = Segmenter(self.device)
        self.models = [load_model(n, self.device) for n in self.cal["models"]]
        # Every new thread pays about nine seconds for its first GPU convolution, and a web server
        # answers from many threads. One permanent thread pays once and keeps cases in order.
        self.worker = ThreadPoolExecutor(1, "inference")
        digest = hashlib.sha256()
        for n in ("seg_locate", "seg_roi", *self.cal["models"]):
            digest.update((C.MODEL_DIR / f"{n}.pt").read_bytes())
        self.version = f"{__version__}+{digest.hexdigest()[:8]}"

    def warm_up(self) -> None:
        """Run every network once, so the first patient is as fast as the next."""
        blank = np.zeros((C.FUNDUS_SIZE, C.FUNDUS_SIZE, 3), np.uint8)
        self.worker.submit(self.segmenter._predict, self.segmenter.roi_net, [blank[: C.ROI_SIZE, : C.ROI_SIZE]]).result()
        seg = self.worker.submit(self.segmenter, [blank]).result()[0]
        self.worker.submit(self._classify, blank, seg).result()

    def info(self) -> dict:
        return {
            "version": self.version,
            "device": torch.cuda.get_device_name(0) if self.device == "cuda" else "CPU",
            "models": self.cal["models"],
            "threshold": self.cal["threshold"],
            "target_sensitivity": self.cal["target_sensitivity"],
        }

    def _classify(self, fundus: np.ndarray, seg) -> tuple[dict, dict[str, np.ndarray]]:
        """Fused score, branch opinions and relevance maps, averaged over models and mirroring."""
        valid = seg.valid
        roi = seg.roi if valid else np.zeros((C.ROI_SIZE, C.ROI_SIZE, 3), np.uint8)
        prob = seg.prob.transpose(1, 2, 0) if valid else np.zeros((C.ROI_SIZE, C.ROI_SIZE, 2), np.float32)
        feats = feature_vector(seg.metrics) if valid else np.zeros(len(FEATURES), np.float32)
        logits, branch, gate, cams = [], [], [], {}
        for m in self.models:
            g, s = m.cfg.global_size, m.cfg.local_size
            image = normalise(cv2.resize(fundus, (g, g), interpolation=cv2.INTER_AREA))
            local = normalise(cv2.resize(roi, (s, s), interpolation=cv2.INTER_AREA))
            masks = cv2.resize(prob.astype(np.float32), (s, s), interpolation=cv2.INTER_AREA).transpose(2, 0, 1)
            pair = lambda a: torch.from_numpy(np.stack([a, a[..., ::-1]])).to(self.device)  # noqa: E731
            x = {
                "image": pair(image),
                "roi": pair(local),
                "masks": pair(masks),
                "feats": torch.from_numpy(np.stack([feats, feats])).to(self.device),
                "roi_valid": torch.tensor([valid, valid], device=self.device),
            }
            with torch.inference_mode(), torch.autocast(self.device, dtype=torch.float16, enabled=self.device == "cuda"):
                r = m(**x)
            logits.append(r["logit"].float().mean().item())
            branch.append(r["branch_logits"].float().mean(0).cpu().numpy())
            gate.append(r["weights"].float().mean(0).cpu().numpy())
            for n, c in relevance(m, {k: v[:1] for k, v in x.items()}).items():
                cams.setdefault(n, []).append(c[0])
        names = self.models[0].names
        a, b = self.cal["slope"], self.cal["intercept"]
        return {
            "logit": float(np.mean(logits)),
            "spread": float(np.std(sigmoid(a * np.array(logits) + b))) if len(logits) > 1 else None,
            "branches": [
                {
                    "name": n,
                    "probability": round(float(sigmoid(a * lo + b)), 4),
                    "weight": round(float(w), 4),
                    "used": bool(valid or n == "global"),
                }
                for n, lo, w in zip(names, np.mean(branch, 0), np.mean(gate, 0))
            ],
        }, {n: np.mean(c, 0) for n, c in cams.items()}

    def analyse(self, data: bytes, eye: str | None = None, prevalence: float = 0.5) -> dict:
        """``eye`` is "OD", "OS" or None; it is only used to name the nasal and temporal rims."""
        t0 = time.perf_counter()
        try:
            img = decode_rgb(data)
        except Exception as e:
            raise ImageRejected("This file is not a readable image. Use a JPEG, PNG, BMP or TIFF fundus photograph.") from e
        if img.shape[0] * img.shape[1] > MAX_PIXELS:
            raise ImageRejected("This image is larger than 60 megapixels. Export it at a smaller size.")
        if min(img.shape[:2]) < 200:
            raise ImageRejected("This image is smaller than 200 pixels. The optic nerve cannot be measured at that size.")
        fundus = crop(img, fov_box(img), C.FUNDUS_SIZE)
        quality = assess(fundus)
        t1 = time.perf_counter()
        seg = self.worker.submit(self.segmenter, [fundus]).result()[0]
        t2 = time.perf_counter()
        out: dict = {
            "version": self.version,
            "sha256": hashlib.sha256(data).hexdigest(),
            "source": {"width": img.shape[1], "height": img.shape[0]},
            "eye": eye,
            "quality": quality.to_dict(),
            "fundus": _jpg(fundus),
            "nerve": None,
            "risk": None,
            "heatmaps": {},
        }
        if seg.valid:
            nasal_right = {"OD": True, "OS": False}.get(eye)
            m = measure(seg.disc, seg.cup, nasal_right)
            rank = lambda key, v: round(float(np.searchsorted(self.cal["healthy_quantiles"][key], v)) / 101, 3)  # noqa: E731
            b, k = seg.box, C.FUNDUS_SIZE
            unit_roi = lambda x, y: (x / C.ROI_SIZE, y / C.ROI_SIZE)  # noqa: E731
            unit_full = lambda x, y: ((b.x + x * b.size / C.ROI_SIZE) / k, (b.y + y * b.size / C.ROI_SIZE) / k)  # noqa: E731
            out["nerve"] = {
                "image": _jpg(crop(fundus, b, 448)),
                "metrics": m.to_dict(),
                "confidence": round(seg.confidence, 4),
                "reference": {"vcdr": rank("vcdr", m.vcdr), "min_rim": rank("min_rim", m.min_rim)},
                "box": {"x": b.x / k, "y": b.y / k, "size": b.size / k},
                "rim": rim_profile(seg.disc, seg.cup),
                "disc": _outline(seg.disc, unit_roi),
                "cup": _outline(seg.cup, unit_roi),
                "disc_full": _outline(seg.disc, unit_full),
                "cup_full": _outline(seg.cup, unit_full),
            }
        # An unreadable photograph gets no risk score: a number would be taken seriously.
        unreadable = quality.status == "reject" or (not seg.valid and quality.status != "good")
        if unreadable:
            out["decision"] = {
                "code": "ungradable",
                "title": "Retake the photograph",
                "reasons": [i["message"] for i in quality.issues] + ([] if seg.valid else ["The optic disc was not found"]),
            }
        else:
            score, cams = self.worker.submit(self._classify, fundus, seg).result()
            out["risk"], out["decision"] = self.interpret(score, prevalence)
            out["heatmaps"] = {n: _heat(c) for n, c in cams.items() if n == "global" or seg.valid}
            if not seg.valid:
                out["decision"]["reasons"].append("The optic disc was not found, so only the whole-retina branch was used")
        t3 = time.perf_counter()
        out["timing_ms"] = {
            "prepare": round(1000 * (t1 - t0)),
            "segment": round(1000 * (t2 - t1)),
            "classify": round(1000 * (t3 - t2)),
            "total": round(1000 * (t3 - t0)),
        }
        return out

    def interpret(self, score: dict, prevalence: float) -> tuple[dict, dict]:
        cal = self.cal
        p = float(sigmoid(cal["slope"] * score["logit"] + cal["intercept"]))
        lims = sorted((cal["conformal"]["glaucoma_limit"], cal["conformal"]["healthy_limit"]))
        certain = p > lims[1] or p < lims[0]
        positive = p >= cal["threshold"]
        if certain:
            code = "refer" if p > lims[1] else "clear"
        else:
            code = "uncertain"
        titles = {"refer": "Glaucoma suspected", "clear": "No sign of glaucoma", "uncertain": "Not certain either way"}
        risk = {
            "score": round(p, 4),
            "at_prevalence": round(float(at_prevalence(p, prevalence)), 4),
            "prevalence": prevalence,
            "threshold": round(cal["threshold"], 4),
            "above_threshold": positive,
            "limits": [round(v, 4) for v in lims],
            "branches": score["branches"],
            "model_spread": score["spread"],
        }
        seen = [b["probability"] for b in score["branches"] if b["used"]]
        split = min(seen) < 0.5 <= max(seen) and max(seen) - min(seen) >= DISAGREEMENT
        reasons = ["The parts of the model disagree"] if split else []
        return risk, {"code": code, "title": titles[code], "reasons": reasons}
