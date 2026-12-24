"""Pick the held-out photographs offered for a live demonstration.

Chosen at random with a fixed seed, never by looking at what the model says about
them, so a demonstration can and sometimes will show a mistake.
"""

from __future__ import annotations

import glob
import json
import shutil
import sys
from pathlib import Path

import cv2
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from glaucfusion import config as C  # noqa: E402
from glaucfusion.data.preprocess import read_rgb  # noqa: E402

NOTE = {
    "PAPILA": "Reina Sofia hospital, Murcia, Spain. Diagnosis from a full clinical examination. PAPILA dataset.",
    "HYGD": "Hillel Yaffe Medical Center, Hadera, Israel. Diagnosis from a full clinical examination. HYGD dataset, ODC-By.",
    "DRISHTI-GS": "Aravind Eye Hospital, Madurai, India. Diagnosis by ophthalmologists. Drishti-GS dataset.",
    "REFUGE-val": "Several hospitals in China, with a camera the model never trained on. Diagnosis from clinical records. REFUGE challenge validation set.",
}


def original(r) -> Path:
    if r.source == "HYGD":
        return Path(glob.glob(str(C.RAW_DIR / "hygd" / "x" / "*" / "Images" / f"{r.uid.removeprefix('hygd_')}.jpg"))[0])
    if r.source == "PAPILA":
        return Path(glob.glob(str(C.RAW_DIR / "papila" / "x" / "*" / "FundusImages" / f"{r.uid.removeprefix('papila_')}.jpg"))[0])
    return C.RAW_DIR / "smdg" / "x" / "full-fundus" / "full-fundus" / f"{r.uid.removeprefix('smdg_')}.png"


def main() -> None:
    out = C.ROOT / "samples"
    (out / "thumbs").mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(C.MANIFEST_DIR / "manifest.csv", dtype={"uid": str}, low_memory=False)
    df = df[(df.split == "external") & (df.label >= 0)]
    picks = pd.concat(
        [
            df[(df.source == s) & (df.label == y)].sample(n, random_state=11)
            for s, y, n in [
                ("PAPILA", 1, 2),
                ("PAPILA", 0, 2),
                ("HYGD", 1, 2),
                ("HYGD", 0, 1),
                ("DRISHTI-GS", 1, 1),
                ("DRISHTI-GS", 0, 1),
                ("REFUGE-val", 1, 1),
                ("REFUGE-val", 0, 2),
            ]
        ]
    )
    picks = picks.sample(frac=1, random_state=5)
    rows = []
    for i, r in enumerate(picks.itertuples(), 1):
        src, name = original(r), f"patient-{i:02d}"
        shutil.copyfile(src, out / f"{name}{src.suffix.lower()}")
        t = cv2.resize(read_rgb(C.PROCESSED_DIR / "fundus" / f"{r.uid}.jpg"), (208, 208), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out / "thumbs" / f"{name}.jpg"), cv2.cvtColor(t, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
        rows.append(
            {
                "id": name,
                "file": f"{name}{src.suffix.lower()}",
                "title": f"Unseen patient {i}",
                "source": r.source,
                "eye": r.eye if r.eye in ("OD", "OS") else None,
                "truth": {"label": int(r.label), "note": NOTE[r.source]},
                "uid": r.uid,
            }
        )
    (out / "samples.json").write_text(json.dumps(rows, indent=1))
    print(len(rows), "samples")


if __name__ == "__main__":
    main()
