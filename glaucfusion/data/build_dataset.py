"""Build one clean, deduplicated, patient-split dataset from the raw downloads.

    python -m glaucfusion.data.build_dataset

Writes data/processed/{fundus,masks} and data/manifests/manifest.csv.

Rules that keep the evaluation honest:

* External sources (PAPILA, HYGD, Drishti-GS, REFUGE validation) are never used
  for training, model selection, calibration or threshold choice.
* Internal splits are made by patient wherever a patient can be identified.
* Copies of one photograph are found by correlating every pair of images across
  every source, and a copy can never sit on both sides of a split.
* Sources containing only one class are left out: the network would learn to
  recognise the camera instead of the disease.
"""

from __future__ import annotations

import argparse
import glob
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .. import config as C
from .preprocess import crop, fov_box, read_rgb

EXTERNAL = {"PAPILA", "HYGD", "DRISHTI-GS", "REFUGE-val"}
SMDG_NAMES = {
    "BEH": "BEH", "CRFO-v4": "CRFO", "DRISHTI-GS1-test": "DRISHTI-GS", "DRISHTI-GS1-train": "DRISHTI-GS",
    "FIVES": "FIVES", "G1020": "G1020", "HRF": "HRF", "LES-AV": "LES-AV", "OIA-ODIR-TEST-OFFLINE": "ODIR",
    "OIA-ODIR-TEST-ONLINE": "ODIR", "OIA-ODIR-TRAIN": "ODIR", "ORIGA": "ORIGA",
    "REFUGE1-train": "REFUGE-train", "REFUGE1-val": "REFUGE-val", "sjchoi86-HRF": "SJCHOI",
}


def smdg_rows() -> pd.DataFrame:
    root = C.RAW_DIR / "smdg" / "x"
    d = pd.read_csv(root / "metadata - standardized.csv", low_memory=False)
    d["src"] = d.names.str.replace(r"-?\d+$", "", regex=True)
    d = d[d.src.isin(SMDG_NAMES) & d.types.isin([0, 1])]
    rows = []
    for r in d.itertuples():
        source = SMDG_NAMES[r.src]
        find = lambda rel: next(iter(glob.glob(f"{glob.escape(str(root))}{glob.escape(str(rel))}")), None) or _nested(root, rel)  # noqa: E731
        stem = str(r.original_name)
        patient = f"{source}:{r.names}"
        if source == "ODIR":
            patient = f"ODIR:{stem.split('_')[0]}"
        elif source in {"CRFO", "BEH"} and "_" in stem:
            patient = f"{source}:{stem.replace('Left Eye', '').replace('Right Eye', '').replace('_L.', '.').replace('_R.', '.')}"
        rows.append(dict(
            uid=f"smdg_{r.names}", source=source, image=find(r.fundus), label=int(r.types), patient=patient,
            disc=find(r.fundus_od_seg) if isinstance(r.fundus_od_seg, str) else None,
            cup=find(r.fundus_oc_seg) if isinstance(r.fundus_oc_seg, str) else None,
            eye=r.eye if isinstance(r.eye, str) else None, subset=r.src,
        ))
    return pd.DataFrame(rows)


def _nested(root: Path, rel: str) -> str | None:
    """The archive repeats folder names: /full-fundus/x.png is full-fundus/full-fundus/x.png."""
    p = Path(str(rel).lstrip("/"))
    q = root / p.parts[0] / p
    return str(q) if q.exists() else None


def airogs_rows() -> pd.DataFrame:
    root = C.RAW_DIR / "airogs" / "x" / "eyepac-light-v2-512-jpg"
    d = pd.read_csv(root / "metadata.csv")
    return pd.DataFrame([dict(
        uid=f"airogs_{Path(r.file_name).stem}", source="AIROGS", label=int(r.label_binary), subset=r.folder,
        image=str(root / r.folder / r.label / r.file_name), patient=f"AIROGS:{r.file_name}",
    ) for r in d.itertuples()])


def hygd_rows() -> pd.DataFrame:
    csv = Path(glob.glob(str(C.RAW_DIR / "hygd" / "x" / "*" / "Labels.csv"))[0])
    d = pd.read_csv(csv)
    return pd.DataFrame([dict(
        uid=f"hygd_{Path(n).stem}", source="HYGD", label=int(lab == "GON+"), patient=f"HYGD:{p}",
        image=str(csv.parent / "Images" / n), quality_score=q, subset="HYGD",
    ) for n, p, lab, q in zip(d["Image Name"], d["Patient"], d["Label"], d["Quality Score"])])


def papila_rows() -> pd.DataFrame:
    root = Path(glob.glob(str(C.RAW_DIR / "papila" / "x" / "*" / ""))[0])
    rows = []
    for eye in ("OD", "OS"):
        t = pd.read_excel(root / "ClinicalData" / f"patient_data_{eye.lower()}.xlsx", header=None).iloc[3:]
        for r in t.itertuples(index=False):
            pid = str(r[0]).lstrip("#")
            stem = f"RET{pid}{eye}"
            contours = root / "ExpertsSegmentations" / "Contours"
            rows.append(dict(
                # 0 healthy, 1 glaucoma, 2 suspect. Suspects have no ground truth.
                uid=f"papila_{stem}", source="PAPILA", label={0: 0, 1: 1}.get(int(r[3]), -1), patient=f"PAPILA:{pid}",
                image=str(root / "FundusImages" / f"{stem}.jpg"), eye=eye, subset="PAPILA",
                contours=str(contours / stem),
            ))
    return pd.DataFrame(rows)


def signature(img: np.ndarray) -> bytes:
    """Vessel-scale fingerprint of a fundus: a normalised band-pass 88 x 88 patch."""
    g = cv2.resize(img[..., 1], (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32)
    g = (cv2.GaussianBlur(g, (0, 0), 0.8) - cv2.GaussianBlur(g, (0, 0), 4.0))[20:108, 20:108]
    g = (g - g.mean()) / (g.std() + 1e-6)
    return np.clip(g * 24, -127, 127).astype(np.int8).tobytes()


def _contour_mask(path: str, shape) -> np.ndarray:
    pts = np.loadtxt(path)
    return cv2.fillPoly(np.zeros(shape, np.uint8), [np.round(pts).astype(np.int32)], 1)


def process(row: dict) -> dict:
    cv2.setNumThreads(1)
    out = {"uid": row["uid"], "ok": False, "has_disc": False, "has_cup": False}
    done = C.PROCESSED_DIR / "fundus" / f"{row['uid']}.jpg"
    if row.get("reuse") and done.exists() and not isinstance(row.get("contours"), str):
        mask = C.PROCESSED_DIR / "masks" / f"{row['uid']}.png"
        if mask.exists():
            m = cv2.imread(str(mask), cv2.IMREAD_GRAYSCALE)
            out |= {"has_disc": bool((m >= 1).any()), "has_cup": bool((m >= 2).sum() > 20)}
        return out | {"ok": True, "sig": signature(read_rgb(done))}
    try:
        img = read_rgb(row["image"])
    except Exception as e:  # unreadable files are recorded, not hidden
        return out | {"error": str(e)[:120]}
    box = fov_box(img)
    small = crop(img, box, C.FUNDUS_SIZE)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(small, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
    buf.tofile(str(C.PROCESSED_DIR / "fundus" / f"{row['uid']}.jpg"))
    out |= {"ok": True, "sig": signature(small)}
    disc = cup = None
    if isinstance(row.get("contours"), str):
        shape = img.shape[:2]
        experts = [[_contour_mask(f"{row['contours']}_{part}_exp{e}.txt", shape) for part in ("disc", "cup")] for e in (1, 2)]
        extent = lambda m: np.ptp(np.where(m.any(1))[0]) + 1 if m.any() else 0  # noqa: E731
        for e, (d, c) in enumerate(experts, 1):
            out[f"vcdr_expert{e}"] = float(extent(c) / max(extent(d), 1))
        # Pixels marked by either grader at half weight; the union/intersection midline.
        dist = lambda m: cv2.distanceTransform(m, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)  # noqa: E731
        disc, cup = ((dist(experts[0][k]) + dist(experts[1][k]) > 0).astype(np.uint8) for k in (0, 1))
    elif isinstance(row.get("disc"), str):
        read = lambda p: cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_GRAYSCALE)  # noqa: E731
        disc = (read(row["disc"]) > 0).astype(np.uint8)
        cup = (read(row["cup"]) > 0).astype(np.uint8) if isinstance(row.get("cup"), str) else np.zeros_like(disc)
        if disc.shape != img.shape[:2]:
            return out | {"error": f"mask shape {disc.shape} != {img.shape[:2]}"}
    if disc is not None and disc.sum() > 0:
        lab = (disc + (cup & disc)).astype(np.float32)
        d = crop((lab >= 1).astype(np.float32), box, C.FUNDUS_SIZE, cv2.INTER_LINEAR) > 0.5
        c = crop((lab >= 2).astype(np.float32), box, C.FUNDUS_SIZE, cv2.INTER_LINEAR) > 0.5
        cv2.imwrite(str(C.PROCESSED_DIR / "masks" / f"{row['uid']}.png"), (d.astype(np.uint8) + (c & d)).astype(np.uint8))
        out |= {"has_disc": bool(d.any()), "has_cup": bool((c & d).sum() > 20)}
    return out


def near_duplicates(signatures: list[bytes], min_corr: float = 0.85) -> np.ndarray:
    """Group copies of the same photograph by correlating every pair of images.

    A perceptual hash is not enough here: healthy fundi look so alike that a hash
    loose enough to catch re-encoded copies also merges different eyes. The
    correlation of the vessel pattern is close to 1 for copies and below 0.5 for
    different eyes.
    """
    f = np.stack([np.frombuffer(s, np.int8) for s in signatures]).astype(np.float32)
    f -= f.mean(1, keepdims=True)
    f /= np.linalg.norm(f, axis=1, keepdims=True) + 1e-6
    parent = np.arange(len(f))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for s in range(0, len(f), 1024):
        for i, j in zip(*np.where(f[s : s + 1024] @ f[s:].T >= min_corr)):
            if i < j:
                a, b = find(int(i) + s), find(int(j) + s)
                if a != b:
                    parent[max(a, b)] = min(a, b)
    return np.array([find(i) for i in range(len(f))])


def assign_splits(df: pd.DataFrame) -> pd.DataFrame:
    """70/12/18 train/val/test within each source, by linked patient group."""
    rng = np.random.default_rng(C.SEED)
    # Patients joined by a duplicated image become one group.
    parent: dict[str, str] = {}

    def find(a: str) -> str:
        parent.setdefault(a, a)
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for p, d in zip(df.patient, df.dup_group):
        a, b = find(p), find(f"dup:{d}")
        if a != b:
            parent[a] = b
    df["group"] = [find(p) for p in df.patient]
    df["split"] = ""
    df.loc[df.source.isin(EXTERNAL), "split"] = "external"
    leaked = set(df[df.split == "external"].group)
    df.loc[(df.split == "") & df.group.isin(leaked), "split"] = "excluded"
    # AIROGS-light ships its own split, which is kept.
    is_a = (df.source == "AIROGS") & (df.split == "")
    df.loc[is_a, "split"] = df.loc[is_a, "subset"].map({"train": "train", "validation": "val", "test": "test"})
    for _, part in df[df.split == ""].groupby("source"):
        for _, stratum in part.groupby(part.groupby("group").label.transform("max")):
            groups = rng.permutation(stratum.group.unique())
            n = len(groups)
            cut = [int(round(0.70 * n)), int(round(0.82 * n))]
            where = {g: "train" if k < cut[0] else "val" if k < cut[1] else "test" for k, g in enumerate(groups)}
            df.loc[stratum.index, "split"] = stratum.group.map(where)
    # A group that still spans splits goes to the most protected one.
    rank = {"train": 0, "val": 1, "test": 2, "external": 3, "excluded": 4}
    top = df.assign(r=df.split.map(rank)).groupby("group").r.transform("max")
    spans = df.groupby("group").split.transform("nunique") > 1
    fix = spans & ~df.split.isin(["external", "excluded"])
    df.loc[fix, "split"] = np.where(top[fix] >= 3, "excluded", np.where(top[fix] == 2, "test", "val"))
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--dup-corr", type=float, default=0.85)
    ap.add_argument("--reuse", action="store_true", help="keep images that were already processed")
    a = ap.parse_args()
    for p in ("fundus", "masks"):
        (C.PROCESSED_DIR / p).mkdir(parents=True, exist_ok=True)
    C.MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.concat([smdg_rows(), airogs_rows(), hygd_rows(), papila_rows()], ignore_index=True)
    print("collected", len(df), "missing files", int(df.image.isna().sum()), flush=True)
    df = df[df.image.notna()].reset_index(drop=True)
    df["reuse"] = a.reuse
    with ProcessPoolExecutor(a.workers) as ex:
        res = pd.DataFrame(ex.map(process, df.to_dict("records"), chunksize=32))
    df = df.merge(res, on="uid")
    bad = df[~df.ok]
    df = df[df.ok].reset_index(drop=True)
    df["dup_group"] = near_duplicates(df.sig.tolist(), a.dup_corr)
    n_dup = int(df.dup_group.duplicated().sum())
    df = assign_splits(df)
    # Keep one copy of each duplicate inside a split, and drop groups whose copies disagree on the label.
    known = df[df.label >= 0]
    conflict = known.groupby("dup_group").label.nunique()
    conflict = set(conflict[conflict > 1].index)
    df.loc[df.dup_group.isin(conflict) & (df.split != "external"), "split"] = "excluded"
    repeat = df.duplicated(["dup_group", "split"]) & ~df.split.isin(["external", "excluded"])
    df.loc[repeat, "split"] = "excluded"
    # Segmentation uses the same split; external masks are only ever scored.
    df["seg_split"] = np.where(df.has_disc, df.split, "")
    df.drop(columns=["image", "disc", "cup", "contours", "ok", "error", "sig", "reuse"], errors="ignore").to_csv(C.MANIFEST_DIR / "manifest.csv", index=False)
    table = df[df.label >= 0].groupby(["split", "source", "label"]).size().unstack(fill_value=0)
    print(table.to_string())
    print("segmentation", df[df.has_disc].groupby(["seg_split", "source"]).size().to_dict())
    kept = df[~df.split.isin(["excluded"])]
    overlap = kept.groupby("group").split.nunique().max()
    summary = {
        "images": int(len(kept)), "unreadable": int(len(bad)), "near_duplicates": n_dup, "label_conflicts": len(conflict),
        "excluded": int((df.split == "excluded").sum()), "max_splits_per_group": int(overlap),
        "by_split": {s: {src: {"negative": int((g.label == 0).sum()), "positive": int((g.label == 1).sum()), "suspect": int((g.label == -1).sum()), "patients": int(g.group.nunique())}
                         for src, g in part.groupby("source")} for s, part in kept.groupby("split")},
    }
    C.METRIC_DIR.mkdir(parents=True, exist_ok=True)
    (C.METRIC_DIR / "dataset.json").write_text(json.dumps(summary, indent=2))
    print({k: v for k, v in summary.items() if k != "by_split"})
    assert overlap == 1, "a patient or duplicate spans two splits"


if __name__ == "__main__":
    main()
