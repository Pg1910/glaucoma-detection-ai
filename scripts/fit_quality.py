"""Set the limits of the quality gate and test it.

Limits are percentiles of the training photographs. The focus limits also use
training photographs blurred on purpose: reject what looks like those, as long as
that costs at most 3% of the untouched ones. The gate is then checked in
two ways it was not fitted on: against the expert quality scores of HYGD, and on
sharp photographs that are blurred, darkened, overexposed or washed out here.
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from glaucfusion import config as C  # noqa: E402
from glaucfusion.data import quality as Q  # noqa: E402
from glaucfusion.data.preprocess import read_rgb  # noqa: E402

DAMAGE = {
    "none": lambda x: x,
    "out of focus": lambda x: cv2.GaussianBlur(x, (0, 0), 5.0),
    "underexposed": lambda x: (x * 0.18).astype(np.uint8),
    "overexposed": lambda x: np.where(x.max(2, keepdims=True) > 25, np.clip(x * 2.0 + 90.0, 0, 255), x).astype(np.uint8),
    "washed out": lambda x: np.where(x.max(2, keepdims=True) > 25, x * 0.22 + 105, x).astype(np.uint8),
    "not a fundus": lambda x: np.ascontiguousarray(x[..., ::-1]),
}


def laplacian(img):
    return float(cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var())


def one(job):
    cv2.setNumThreads(1)
    uid, damage = job
    x = DAMAGE[damage](read_rgb(C.PROCESSED_DIR / "fundus" / f"{uid}.jpg"))
    return Q.features(x) | {"laplacian": laplacian(x)}


def main() -> None:
    import pandas as pd

    df = pd.read_csv(C.MANIFEST_DIR / "manifest.csv", dtype={"uid": str}, low_memory=False)
    tr = df[df.split == "train"].groupby("source").sample(frac=1, random_state=0).groupby("source").head(110)
    hygd = df[df.source == "HYGD"]
    clean = df[(df.split == "external") & (df.source != "HYGD")].sample(150, random_state=0)
    blur_uids = tr.sample(240, random_state=1).uid
    jobs = (
        [(u, "none") for u in [*tr.uid, *hygd.uid]] + [(u, k) for k in DAMAGE for u in clean.uid] + [(u, "out of focus") for u in blur_uids]
    )
    with ProcessPoolExecutor(5) as ex:
        res = pd.DataFrame(ex.map(one, jobs, chunksize=16))
    a, b = len(tr), len(tr) + len(hygd)
    c = b + len(DAMAGE) * len(clean)
    t, hq, dmg, blurred = res[:a], res[a:b].reset_index(drop=True), res[b:c].reset_index(drop=True), res[c:]
    p = lambda k, q: float(np.percentile(t[k], q))  # noqa: E731
    limits = {k: (p(k, 0.7), p(k, 4), None, None) for k in ("sharpness", "contrast", "evenness", "coverage", "redness")}
    for k in ("sharpness", "contrast"):
        reject = min(float(np.percentile(blurred[k], 85)), p(k, 3))
        limits[k] = (reject, max(p(k, 8), reject * 1.15), None, None)
    limits["brightness"] = (p("brightness", 0.5), p("brightness", 3), p("brightness", 97.5), min(0.97, p("brightness", 99.8) + 0.01))
    # Shadows and a narrow view mostly concern the edge of the picture. The nerve can
    # still be readable, so these two warn and only reject at an extreme.
    limits["evenness"] = (0.05, p("evenness", 4), None, None)
    limits["coverage"] = (0.25, p("coverage", 4), None, None)
    C.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    Q.LIMITS_PATH.write_text(json.dumps({"limits": limits}, indent=2))

    def status(row):
        lv = []
        for k, (r0, w0, w1, r1) in limits.items():
            v = row[k]
            lv.append(2 if v < r0 or (r1 and v > r1) else 1 if v < w0 or (w1 and v > w1) else 0)
        return max(lv)

    s = hygd["quality_score"].to_numpy(float)
    st = hq.apply(status, axis=1).to_numpy()
    out = {
        "limits": limits,
        "hygd": {
            "n": int(len(s)),
            "sharpness_spearman": float(spearmanr(hq.sharpness, s)[0]),
            "contrast_spearman": float(spearmanr(hq.contrast, s)[0]),
            "laplacian_spearman": float(spearmanr(hq.laplacian, s)[0]),
            "expert_score_by_status": {
                n: {"n": int((st == i).sum()), "mean": float(s[st == i].mean()) if (st == i).any() else None}
                for i, n in enumerate(("good", "usable", "reject"))
            },
        },
    }
    kinds = [k for _, k in jobs[b:c]]
    dmg["kind"], dmg["status"] = kinds, dmg.apply(status, axis=1)
    out["damage"] = {
        k: {
            "rejected": float((g.status == 2).mean()),
            "flagged": float((g.status >= 1).mean()),
            "laplacian_rejected": float((g.laplacian < 15).mean()),
        }
        for k, g in dmg.groupby("kind", sort=False)
    }
    (C.METRIC_DIR / "quality.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
