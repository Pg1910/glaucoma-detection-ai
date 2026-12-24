"""Contact sheet: predicted outlines (solid) against the graders (dotted) on held-out images."""

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from glaucfusion.data.datasets import image_path, load_manifest, read_masks  # noqa: E402
from glaucfusion.data.preprocess import crop, read_rgb  # noqa: E402
from glaucfusion.inference.segment import Segmenter  # noqa: E402

out, per = sys.argv[1], 7
df = load_manifest()
df = df[(df.split == "external") & df.has_disc & df.has_cup]
seg, rows = Segmenter("cpu"), []
for src, part in df.groupby("source"):
    row = []
    for uid in part.sample(per, random_state=3).uid:
        img = read_rgb(image_path(uid))
        s = seg([img])[0]
        if not s.valid:
            tile = cv2.resize(img, (260, 260))
            cv2.putText(tile, "NOT FOUND", (40, 130), 0, 1, (255, 255, 255), 2)
        else:
            tile = cv2.resize(crop(img, s.box, 256), (260, 260))
            d, c = read_masks(uid)
            for m, col, truth in (
                (s.disc, (127, 227, 208), 0),
                (s.cup, (255, 201, 77), 0),
                (d, (255, 255, 255), 1),
                (c, (255, 255, 255), 1),
            ):
                m = crop(m * 255, s.box, 256) if truth else m * 255
                cs, _ = cv2.findContours((cv2.resize(m, (260, 260)) > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                for k in cs:
                    if truth:
                        for p in k[::6, 0]:
                            cv2.circle(tile, tuple(int(v) for v in p), 1, col, -1)
                    else:
                        cv2.polylines(tile, [k], True, col, 1, cv2.LINE_AA)
            cv2.putText(tile, f"{src} {s.metrics.vcdr:.2f}", (6, 16), 0, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        row.append(tile)
    rows.append(np.hstack(row))
cv2.imwrite(out, cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))
