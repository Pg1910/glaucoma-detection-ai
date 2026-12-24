"""Save a grid of processed images with their masks, to check the data by eye."""

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from glaucfusion.data.datasets import image_path, load_manifest, read_masks  # noqa: E402
from glaucfusion.data.preprocess import read_rgb  # noqa: E402

df, rows = load_manifest(), []
for _, g in df.groupby("source"):
    tiles = []
    for r in g.sample(min(6, len(g)), random_state=1).itertuples():
        im = read_rgb(image_path(r.uid)).copy()
        if r.has_disc:
            d, c = read_masks(r.uid)
            for m, col in ((d, (0, 255, 0)), (c, (0, 160, 255))):
                cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(im, cs, -1, col, 2)
        im = cv2.resize(im, (200, 200), interpolation=cv2.INTER_AREA)
        cv2.putText(im, f"{r.source} {r.label}", (4, 14), 0, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(im)
    tiles += [np.zeros((200, 200, 3), np.uint8)] * (6 - len(tiles))
    rows.append(np.concatenate(tiles, 1))
half = (len(rows) + 1) // 2
rows += [np.zeros_like(rows[0])] * (2 * half - len(rows))
sheet = np.concatenate([np.concatenate(rows[:half], 0), np.concatenate(rows[half:], 0)], 1)
cv2.imwrite(sys.argv[1], cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
