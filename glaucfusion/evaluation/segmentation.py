"""Score the complete segmentation pipeline (locate, crop, segment, clean, measure).

    python -m glaucfusion.evaluation.segmentation

Scored on the 512-pixel fundus against the graders, on internal test images and
on external hospitals. A missed disc counts as a Dice of zero, not as missing.
"""

from __future__ import annotations

import json

import cv2
import numpy as np

from .. import config as C
from ..data.datasets import image_path, load_manifest, read_masks
from ..data.preprocess import paste, read_rgb
from ..inference.segment import Segmenter
from .metrics import bootstrap, dice


def height(m: np.ndarray) -> int:
    r = np.where(m.any(1))[0]
    return int(r[-1] - r[0] + 1) if r.size else 0


def summary(rows: list[dict], n_boot: int = 500) -> dict:
    g = np.array([r["group"] for r in rows])
    col = lambda k: np.array([r[k] for r in rows], float)  # noqa: E731
    out = {"n": len(rows), "disc_found": float(col("found").mean())}
    for k in ("dice_disc", "dice_cup", "vcdr_error"):
        v = col(k)
        keep = np.isfinite(v)
        out[k] = float(v[keep].mean())
        out[k + "_ci"] = bootstrap(lambda a: float(a.mean()), v[keep], groups=g[keep], n=n_boot)
    t, p = col("vcdr_true"), col("vcdr_pred")
    k = np.isfinite(t) & np.isfinite(p)
    out["vcdr_correlation"] = float(np.corrcoef(t[k], p[k])[0, 1])
    out["vcdr_bias"] = float((p[k] - t[k]).mean())
    return out


def main() -> None:
    df = load_manifest()
    df = df[df.has_disc & df.has_cup & df.split.isin(["test", "external"])].reset_index(drop=True)
    seg, rows = Segmenter(), []
    for s in range(0, len(df), 24):
        part = df.iloc[s : s + 24]
        images = [read_rgb(image_path(u)) for u in part.uid]
        for r, im, z in zip(part.itertuples(), images, seg(images)):
            d, c = read_masks(r.uid)
            row = {
                "source": r.source,
                "split": r.split,
                "group": r.group,
                "found": z.valid,
                "vcdr_true": height(c) / height(d),
                "dice_disc": 0.0,
                "dice_cup": 0.0,
                "vcdr_pred": np.nan,
                "vcdr_error": np.nan,
            }
            if z.valid:
                pd_, pc = (paste(m.astype(np.float32), z.box, im.shape[:2], cv2.INTER_LINEAR) > 0.5 for m in (z.disc, z.cup))
                row |= {
                    "dice_disc": dice(pd_, d > 0),
                    "dice_cup": dice(pc, c > 0),
                    "vcdr_pred": z.metrics.vcdr,
                    "vcdr_error": abs(z.metrics.vcdr - row["vcdr_true"]),
                }
            rows.append(row)
    out = {"test": {}, "external": {}}
    for split, src in sorted({(r["split"], r["source"]) for r in rows}):
        part = [r for r in rows if r["split"] == split and r["source"] == src]
        if len(part) >= 20:
            out[split][src] = summary(part)
    p = df[df.source == "PAPILA"].dropna(subset=["vcdr_expert1", "vcdr_expert2"])
    out["graders"] = {"source": "PAPILA", "n": int(len(p)), "vcdr_difference": float((p.vcdr_expert1 - p.vcdr_expert2).abs().mean())}
    (C.METRIC_DIR / "segmentation.json").write_text(json.dumps(out, indent=2))
    for split in ("test", "external"):
        for src, v in out[split].items():
            print(split, src, {k: round(x, 3) for k, x in v.items() if isinstance(x, (int, float))})
    print(out["graders"])


if __name__ == "__main__":
    main()
