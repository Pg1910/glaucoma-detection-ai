"""Disc and cup segmentation as used both to prepare training data and to serve.

Sharing one implementation is deliberate: the classifier is trained on exactly
the crops, masks and measurements that it will be given in deployment.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch

from .. import config as C
from ..data.preprocess import Box, crop, normalise, roi_box
from ..models.segmenter import build_unet
from .morphology import DiscMetrics, clean_masks, largest_component, measure

MIN_DISC_PIXELS = 150  # on the 512-pixel fundus; a normal disc covers about 4000


@dataclass
class Segmentation:
    valid: bool
    confidence: float  # mean certainty of the disc and cup edges, 0 to 1
    box: Box | None = None  # optic-nerve crop, in 512-pixel fundus coordinates
    roi: np.ndarray | None = None  # RGB crop, ROI_SIZE square
    prob: np.ndarray | None = None  # 2 x ROI_SIZE x ROI_SIZE, disc and cup
    disc: np.ndarray | None = None  # binary masks in the crop
    cup: np.ndarray | None = None
    metrics: DiscMetrics | None = None


def load_segmenter(path, device: str) -> torch.nn.Module:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    m = build_unet(ck["encoder"], ck["classes"], pretrained=False)
    m.load_state_dict(ck["state_dict"])
    return m.to(device).eval()


class Segmenter:
    def __init__(self, device: str = "cuda", locate=None, roi=None):
        self.device = device
        self.locate = load_segmenter(locate or C.MODEL_DIR / "seg_locate.pt", device)
        self.roi_net = load_segmenter(roi or C.MODEL_DIR / "seg_roi.pt", device)

    @torch.inference_mode()
    def _predict(self, net, images: list[np.ndarray]) -> np.ndarray:
        """Mean of the prediction and its mirrored twin."""
        x = torch.from_numpy(np.stack([normalise(i) for i in images])).to(self.device)
        with torch.autocast(self.device, dtype=torch.float16, enabled=self.device == "cuda"):
            p = torch.sigmoid(net(x)) + torch.sigmoid(net(x.flip(3))).flip(3)
        return (p.float() / 2).cpu().numpy()

    def __call__(self, fundus: list[np.ndarray]) -> list[Segmentation]:
        size = C.FUNDUS_SIZE
        small = [cv2.resize(f, (C.LOCATE_SIZE,) * 2, interpolation=cv2.INTER_AREA) for f in fundus]
        out = [Segmentation(False, 0.0) for _ in fundus]
        boxes: dict[int, Box] = {}
        for i, p in enumerate(self._predict(self.locate, small)[:, 0]):
            disc = largest_component(cv2.resize(p, (size, size), interpolation=cv2.INTER_LINEAR) > 0.5)
            if disc.sum() >= MIN_DISC_PIXELS:
                boxes[i] = roi_box(disc)
        # Pass 1 refines the disc outline; pass 2 repeats on a crop centred on the
        # refined disc, so that every nerve is seen at the same scale.
        for final in (False, True):
            idx = list(boxes)
            if not idx:
                break
            crops = [crop(fundus[i], boxes[i], C.ROI_SIZE) for i in idx]
            for i, roi, p in zip(idx, crops, self._predict(self.roi_net, crops)):
                box = boxes[i]
                disc, cup = clean_masks((p[0] > 0.5).astype(np.uint8), (p[1] > 0.5).astype(np.uint8))
                scale = box.size / C.ROI_SIZE
                if disc.sum() * scale**2 < MIN_DISC_PIXELS:
                    del boxes[i]
                elif not final:
                    b = roi_box(disc)
                    boxes[i] = Box(box.x + int(round(b.x * scale)), box.y + int(round(b.y * scale)), max(16, int(round(b.size * scale))))
                else:
                    # How decisive the network is around both outlines.
                    ring = cv2.dilate(disc, np.ones((9, 9), np.uint8)) > 0
                    conf = float(np.mean([2 * abs(q[ring] - 0.5).mean() for q in p]))
                    m = measure(disc, cup)
                    out[i] = Segmentation(m.valid, conf, box, roi, p, disc, cup, m)
        return out
