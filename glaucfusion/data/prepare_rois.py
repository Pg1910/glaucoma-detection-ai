"""Run the trained segmenter over every image and store what the classifier needs.

    python -m glaucfusion.data.prepare_rois

Writes data/processed/{roi,roi_prob} and data/manifests/features.csv.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd

from .. import config as C
from ..inference.morphology import FEATURES, feature_vector
from ..inference.segment import Segmenter
from .datasets import image_path, load_manifest
from .preprocess import read_rgb


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    df = load_manifest()
    uids = df[df.split != "excluded"].uid.tolist()[: a.limit]
    for d in ("roi", "roi_prob"):
        (C.PROCESSED_DIR / d).mkdir(parents=True, exist_ok=True)
    seg, rows = Segmenter(), []

    def save(uid, s) -> None:
        cv2.imwrite(str(C.PROCESSED_DIR / "roi" / f"{uid}.jpg"), cv2.cvtColor(s.roi, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        p = np.zeros((*s.disc.shape, 3), np.uint8)
        p[..., :2] = np.round(s.prob.transpose(1, 2, 0) * 255)
        cv2.imwrite(str(C.PROCESSED_DIR / "roi_prob" / f"{uid}.png"), p)

    with ThreadPoolExecutor(8) as pool:
        chunks = [uids[i : i + a.batch] for i in range(0, len(uids), a.batch)]
        load = lambda c: [read_rgb(image_path(u)) for u in c]  # noqa: E731
        pending = [pool.submit(load, c) for c in chunks[:4]]
        for k, c in enumerate(chunks):
            images = pending[k].result()
            pending[k] = None
            if k + 4 < len(chunks):
                pending.append(pool.submit(load, chunks[k + 4]))
            for uid, s in zip(c, seg(images)):
                if s.valid:
                    pool.submit(save, uid, s)
                    f = feature_vector(s.metrics)
                else:
                    f = np.zeros(len(FEATURES), np.float32)
                box = s.box.to_dict() if s.valid else {"x": 0, "y": 0, "size": 0}
                rows.append({"uid": uid, "roi_valid": s.valid, "seg_conf": s.confidence,
                             **{f"box_{q}": v for q, v in box.items()}, **{f"f_{n}": float(v) for n, v in zip(FEATURES, f)}})
            if k % 100 == 0:
                print(f"{k * a.batch}/{len(uids)}", flush=True)
    feats = pd.DataFrame(rows)
    feats.to_csv(C.MANIFEST_DIR / "features.csv", index=False)
    m = df.merge(feats, on="uid")
    print("disc found, by source"); print(m.groupby("source").roi_valid.mean().round(3).to_string())
    m = m[m.roi_valid & (m.label >= 0)]
    print("mean vCDR by label"); print(m.groupby(["source", "label"]).f_vcdr.mean().unstack().round(3).to_string())


if __name__ == "__main__":
    main()
