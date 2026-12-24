"""Calibrate on validation data, then report on test and external data.

    python -m glaucfusion.evaluation.evaluate --predict fusion   # one per model
    python -m glaucfusion.evaluation.evaluate --report

Predictions are cached in artifacts/metrics/pred_<name>.csv, so the report can be
rebuilt without a GPU.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import torch

from .. import config as C
from ..data.datasets import FusionDataset
from ..models.fusion import FusionConfig, GlaucFusionNet
from . import metrics as M
from .calibration import at_prevalence, balanced_weights, conformal_quantiles, decide, fit_platt, sigmoid

EXTERNAL = ("PAPILA", "HYGD", "DRISHTI-GS", "REFUGE-val")
TARGET_SENSITIVITY = 0.90
ALPHA = 0.10


def load_model(name: str, device: str = "cuda") -> GlaucFusionNet:
    ck = torch.load(C.MODEL_DIR / f"{name}.pt", map_location="cpu", weights_only=True)
    m = GlaucFusionNet(FusionConfig(**ck["config"]), pretrained=False)
    m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["state_dict"].items()})
    return m.to(device).eval()


def write_predictions(name: str, workers: int) -> None:
    from ..train.classifier import load_table, predict
    from ..train.common import ThreadLoader

    df = load_table()
    df = df[df.split.isin(["val", "test", "external"])].reset_index(drop=True)
    m = load_model(name)
    dl = ThreadLoader(FusionDataset(df, False, m.cfg.global_size, m.cfg.local_size), 48, workers=workers)
    r = predict(m, dl, tta=True)
    out = df[["uid", "source", "split", "label", "group", "roi_valid", "seg_conf", "f_vcdr"]].copy()
    out["logit"] = r["logit"]
    for i, n in enumerate(m.names):
        out[f"logit_{n}"], out[f"gate_{n}"] = r["branch_logits"][:, i], r["weights"][:, i]
    out.to_csv(C.METRIC_DIR / f"pred_{name}.csv", index=False)
    e = out[out.split == "external"]
    print(name, {s: round(M._safe_auc(g.label.to_numpy(), g.logit.to_numpy()), 4) for s, g in e.groupby("source")})


def load_predictions(name: str) -> pd.DataFrame:
    return pd.read_csv(C.METRIC_DIR / f"pred_{name}.csv", dtype={"uid": str, "group": str})


def balanced_threshold(z, y, w, target: float) -> float:
    """Highest threshold whose weighted sensitivity still reaches the target."""
    pos = y == 1
    order = np.argsort(-z[pos])
    cum = np.cumsum(w[pos][order]) / w[pos].sum()
    return float(z[pos][order][np.searchsorted(cum, target)])


def fit_decision(z: np.ndarray, y: np.ndarray, source: np.ndarray) -> dict:
    w = balanced_weights(y, source)
    a, b = fit_platt(z, y, w)
    p = sigmoid(a * z + b)
    low, high = conformal_quantiles(p, y, ALPHA, w)
    return {
        "slope": a,
        "intercept": b,
        "reference_prevalence": 0.5,
        "threshold": balanced_threshold(p, y, w, TARGET_SENSITIVITY),
        "target_sensitivity": TARGET_SENSITIVITY,
        "threshold_youden": M.threshold_youden(y, p),
        "conformal": {"alpha": ALPHA, "glaucoma_limit": low, "healthy_limit": high},
    }


def apply(cal: dict, z: np.ndarray) -> np.ndarray:
    return sigmoid(cal["slope"] * z + cal["intercept"])


def selective(y: np.ndarray, p: np.ndarray, cal: dict) -> dict:
    d = decide(p, cal["conformal"]["glaucoma_limit"], cal["conformal"]["healthy_limit"])
    k = d >= 0
    s = M.at_threshold(y[k], d[k].astype(float), 0.5) if k.any() else {}
    return {
        "decided": float(k.mean()),
        **{m: s.get(m) for m in ("accuracy", "sensitivity", "specificity")},
        "glaucoma_cleared": float((d[y == 1] == 0).mean()),
        "healthy_referred": float((d[y == 0] == 1).mean()),
        "accuracy_if_forced": float(((p >= cal["threshold_youden"]) == y).mean()),
    }


def healthy_quantiles() -> dict:
    """Percentiles of nerve measurements in healthy training eyes, to put a patient in context."""
    from ..train.classifier import load_table

    d = load_table()
    d = d[(d.split == "train") & (d.label == 0) & d.roi_valid & ~d.source.isin(C.UNRELIABLE_LABELS)]
    return {k: np.round(np.percentile(d[f"f_{k}"], np.arange(101)), 4).tolist() for k in ("vcdr", "min_rim")}


def section(df: pd.DataFrame, z: np.ndarray, cal: dict, n_boot: int) -> dict:
    y, p, g = df.label.to_numpy(), apply(cal, z), df.group.to_numpy()
    s = M.summarise(y, p, cal["threshold"], groups=g, n_boot=n_boot)
    adj = at_prevalence(p, y.mean())
    s |= {
        "ece_prevalence_adjusted": M.ece(y, adj),
        "reliability": M.reliability(y, adj, 8),
        "roc": M.roc_points(y, p),
        "selective": selective(y, p, cal),
        "youden": M.at_threshold(y, p, cal["threshold_youden"]),
    }
    return s


def report(names: list[str], ablations: list[str], n_boot: int) -> dict:
    preds = [load_predictions(n) for n in names]
    base = preds[0]
    assert all((p.uid == base.uid).all() for p in preds)
    z = np.mean([p.logit for p in preds], axis=0)
    trusted = ~base.source.isin(C.UNRELIABLE_LABELS).to_numpy()
    val = (base.split == "val").to_numpy() & trusted
    cal = fit_decision(z[val], base.label.to_numpy()[val], base.source.to_numpy()[val])
    cal["models"] = names
    cal["healthy_quantiles"] = healthy_quantiles()
    (C.MODEL_DIR / "calibration.json").write_text(json.dumps(cal, indent=2))
    test_all, ext = (base.split == "test").to_numpy(), (base.split == "external").to_numpy()
    test = test_all & trusted
    out = {"calibration": cal, "models": names}
    out["validation"] = section(base[val], z[val], cal, n_boot)
    out["test"] = {"overall": section(base[test], z[test], cal, n_boot)}
    for s, i in base[test_all].groupby("source").indices.items():
        part = base[test_all].iloc[i]
        if min(part.label.sum(), (part.label == 0).sum()) >= 10:
            out["test"][s] = section(part, z[test_all][i], cal, n_boot)
    out["external"] = {}
    for s in EXTERNAL:
        k = ext & (base.source == s).to_numpy()
        out["external"][s] = section(base[k], z[k], cal, n_boot)
    out["external_macro_auc"] = float(np.mean([v["auc"] for v in out["external"].values()]))

    # Every comparator is scored on the same external images, with a paired test.
    comparators: dict[str, np.ndarray] = {}
    vcdr = np.where(base.roi_valid, base.f_vcdr, base.f_vcdr[base.roi_valid].median())
    comparators["vcdr_only"] = vcdr
    for b in ("global", "local", "biomarker"):
        if all(f"logit_{b}" in p for p in preds):
            comparators[f"branch_{b}"] = np.mean([p[f"logit_{b}"] for p in preds], axis=0)
    for a in ablations:
        q = load_predictions(a)
        assert (q.uid == base.uid).all()
        comparators[a] = q.logit.to_numpy()
    e = base[ext].reset_index(drop=True)
    for tag in ("dino", "eomt"):
        for mode in ("as_written", "repaired"):
            f = C.METRIC_DIR / f"original_{tag}_{mode}.npy"
            u = C.METRIC_DIR / f"original_{tag}_uids.json"
            if f.exists() and u.exists():
                look = dict(zip(json.loads(u.read_text()), np.load(f)))
                full = np.full(len(base), np.nan)
                full[ext] = e.uid.map(look).to_numpy()
                comparators[f"original_{tag}_{mode}"] = full
    rows = {}
    for n, s in comparators.items():
        r, parts = {}, []
        for src in EXTERNAL:
            k = ext & (base.source == src).to_numpy() & np.isfinite(s)
            if k.sum() < 20:
                continue
            y, g = base.label.to_numpy()[k], base.group.to_numpy()[k]
            parts.append((y, z[k], s[k], g))
            r[src] = {"auc": M._safe_auc(y, s[k]), "vs_fusion": M.paired_auc_test(y, z[k], s[k], groups=g, n=n_boot)}
        rows[n] = {"external": r, "macro_auc": float(np.mean([v["auc"] for v in r.values()])) if r else None}
        if len(parts) == len(EXTERNAL):
            rows[n]["average_vs_fusion"] = M.average_auc_test(parts, n=n_boot)
        t = test & np.isfinite(s)
        if t.any():
            y, g = base.label.to_numpy()[t], base.group.to_numpy()[t]
            rows[n]["test_auc"] = M._safe_auc(y, s[t])
            rows[n]["test_vs_fusion"] = M.paired_auc_test(y, z[t], s[t], groups=g, n=n_boot)
    out["comparators"] = rows
    f = C.METRIC_DIR / "evaluation.json"
    f.write_text(json.dumps(out, indent=1, default=float))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--predict", nargs="*", default=[])
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--models", nargs="+", default=["fusion"])
    ap.add_argument("--ablations", nargs="*", default=[])
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    for n in a.predict:
        write_predictions(n, a.workers)
    if a.report:
        r = report(a.models, a.ablations, a.boot)
        f = lambda s: (
            f"AUC {s['auc']:.3f} [{s['auc_ci'][0]:.3f}-{s['auc_ci'][1]:.3f}]  sens {s['operating_point']['sensitivity']:.3f} spec {s['operating_point']['specificity']:.3f}  ece {s['ece_prevalence_adjusted']:.3f}  decided {s['selective']['decided']:.2f} acc {s['selective']['accuracy']:.3f}"
        )  # noqa: E731
        print("test      ", f(r["test"]["overall"]))
        for s, v in r["external"].items():
            print(f"{s:10s}", f(v))
        print("external macro AUC", round(r["external_macro_auc"], 4))
        for n, v in r["comparators"].items():
            print(f"  {n:28s} macro {v['macro_auc']:.3f} ", {s: round(q["auc"], 3) for s, q in v["external"].items()})


if __name__ == "__main__":
    main()
