"""Do the attention maps point at what the model really uses?

Deletion test: grey out the 20% of patches ranked highest by the map, and the
same number of random patches. If the map is faithful, removing its patches
lowers the glaucoma score of glaucoma eyes much more than removing random ones.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from glaucfusion import config as C  # noqa: E402
from glaucfusion.data.datasets import FusionDataset  # noqa: E402
from glaucfusion.evaluation.evaluate import load_model  # noqa: E402
from glaucfusion.evaluation.metrics import bootstrap  # noqa: E402
from glaucfusion.inference.explain import relevance  # noqa: E402
from glaucfusion.train.classifier import INPUTS, load_table  # noqa: E402

SHARE = 0.2


def remove(x: torch.Tensor, rank: np.ndarray) -> torch.Tensor:
    """Replace the top-ranked patches by the mean colour of the image."""
    side, k = rank.shape[-1], int(SHARE * rank.size)
    keep = np.ones(rank.size, np.float32)
    keep[np.argsort(-rank.ravel())[:k]] = 0
    m = torch.from_numpy(keep.reshape(1, 1, side, side)).to(x.device)
    m = torch.nn.functional.interpolate(m, size=x.shape[-2:], mode="nearest")
    return x * m + x.mean((2, 3), keepdim=True) * (1 - m)


def main(name: str = "fusion", n: int = 120) -> None:
    df = load_table()
    df = df[(df.split == "test") & (df.label == 1) & df.roi_valid].sample(n, random_state=0).reset_index(drop=True)
    net, ds, rng = load_model(name), FusionDataset(df, False), np.random.default_rng(0)
    rows = []
    for i in range(len(df)):
        b = ds[i]
        x = {k: b[k][None].cuda() for k in INPUTS}
        maps = relevance(net, x)
        with torch.no_grad():
            score = lambda **new: net(**(x | new))["logit"].item()  # noqa: E731
            base = score()
            for view, branch in (("image", "global"), ("roi", "local")):
                r = maps[branch][0]
                top = base - score(**{view: remove(x[view], r)})
                rnd = base - np.mean([score(**{view: remove(x[view], rng.random(r.shape))}) for _ in range(3)])
                rows.append((branch, top, rnd))
    out = {"n": n, "share_removed": SHARE}
    for branch in ("global", "local"):
        v = np.array([r[1:] for r in rows if r[0] == branch])
        d = v[:, 0] - v[:, 1]
        out[branch] = {
            "drop_top": float(v[:, 0].mean()),
            "drop_random": float(v[:, 1].mean()),
            "difference": float(d.mean()),
            "difference_ci": bootstrap(lambda a: float(a.mean()), d),
        }
    (C.METRIC_DIR / "explanations.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
