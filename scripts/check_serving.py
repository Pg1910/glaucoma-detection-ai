"""Does the running application give the scores that were evaluated?

The first version of this project prepared images differently in training and in use.
This check sends original files through the complete pipeline and compares the result
with the cached evaluation predictions for the same photographs.

    python scripts/check_serving.py [number of photographs per collection]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_samples import original  # noqa: E402

from glaucfusion import config as C  # noqa: E402
from glaucfusion.evaluation.evaluate import EXTERNAL, apply, load_predictions  # noqa: E402
from glaucfusion.inference.engine import Engine  # noqa: E402


def main(per: int) -> None:
    eng = Engine()
    preds = [load_predictions(n) for n in eng.cal["models"]]
    df = preds[0].assign(p=apply(eng.cal, np.mean([p.logit for p in preds], axis=0)))
    rows, refused = [], 0
    for src in EXTERNAL:
        for r in df[df.source == src].sample(per, random_state=1).itertuples():
            out = eng.analyse(original(r).read_bytes())
            if out["risk"] is None:
                refused += 1
            else:
                rows.append((src, r.p, out["risk"]["score"], r.f_vcdr, out["nerve"]["metrics"]["vcdr"], out["timing_ms"]["total"]))
    p, q, a, b, ms = (np.array([r[i] for r in rows], float) for i in range(1, 6))
    res = {
        "n": len(rows),
        "refused_by_quality_gate": refused,
        "score_mean_difference": float(np.abs(p - q).mean()),
        "score_largest_difference": float(np.abs(p - q).max()),
        "score_correlation": float(np.corrcoef(p, q)[0, 1]),
        "vcdr_mean_difference": float(np.abs(a - b).mean()),
        "median_ms": float(np.median(ms)),
        "device": eng.device,
    }
    (C.METRIC_DIR / "serving.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 25)
