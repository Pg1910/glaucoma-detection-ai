"""Classification, calibration and segmentation statistics with confidence intervals."""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_curve


def _safe_auc(y, p) -> float:
    """Area under the ROC curve from ranks: the chance that a glaucoma eye outscores a
    healthy one. Same value as scikit-learn, and fast enough for the bootstrap."""
    pos = np.asarray(y) == 1
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if not n1 or not n0:
        return float("nan")
    return float((rankdata(p)[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error with equal-count bins."""
    order = np.argsort(p)
    parts = np.array_split(order, bins)
    return float(sum(len(i) * abs(y[i].mean() - p[i].mean()) for i in parts if len(i)) / len(y))


def reliability(y: np.ndarray, p: np.ndarray, bins: int = 10) -> list[dict]:
    parts = np.array_split(np.argsort(p), bins)
    return [{"p": float(p[i].mean()), "observed": float(y[i].mean()), "n": int(len(i))} for i in parts if len(i)]


def at_threshold(y: np.ndarray, p: np.ndarray, t: float) -> dict:
    pred = p >= t
    tp, fp = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum())
    fn, tn = int((~pred & (y == 1)).sum()), int((~pred & (y == 0)).sum())
    div = lambda a, b: a / b if b else float("nan")  # noqa: E731
    sens, spec, prec = div(tp, tp + fn), div(tn, tn + fp), div(tp, tp + fp)
    return {
        "threshold": float(t),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "sensitivity": sens,
        "specificity": spec,
        "precision": prec,
        "npv": div(tn, tn + fn),
        "accuracy": div(tp + tn, len(y)),
        "balanced_accuracy": (sens + spec) / 2,
        "f1": div(2 * tp, 2 * tp + fp + fn),
    }


def sens_at_spec(y: np.ndarray, p: np.ndarray, spec: float = 0.95) -> float:
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.interp(1 - spec, fpr, tpr))


def threshold_for_sensitivity(y: np.ndarray, p: np.ndarray, target: float) -> float:
    """Highest threshold that still reaches the target sensitivity."""
    pos = np.sort(p[y == 1])
    return float(pos[int(np.floor((1 - target) * len(pos)))])


def threshold_youden(y: np.ndarray, p: np.ndarray) -> float:
    fpr, tpr, thr = roc_curve(y, p)
    return float(thr[1:][np.argmax((tpr - fpr)[1:])])


def _group_index(groups):
    _, inv = np.unique(groups, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    return np.split(order, np.cumsum(np.bincount(inv))[:-1])


def bootstrap(fn, *arrays, groups=None, n: int = 1000, seed: int = 0) -> list[float]:
    """95% percentile interval. Resamples whole patients when groups are given."""
    rng = np.random.default_rng(seed)
    size = len(arrays[0])
    members = _group_index(np.asarray(groups)) if groups is not None else None
    vals = []
    for _ in range(n):
        if members is None:
            idx = rng.integers(0, size, size)
        else:
            idx = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
        v = fn(*[a[idx] for a in arrays])
        if np.isfinite(v):
            vals.append(v)
    if not vals:
        return [float("nan")] * 2
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def paired_auc_test(y, p_a, p_b, groups=None, n: int = 1000, seed: int = 0) -> dict:
    """Bootstrap comparison of two models on the same images."""
    diff = lambda yy, a, b: _safe_auc(yy, a) - _safe_auc(yy, b)  # noqa: E731
    lo, hi = bootstrap(diff, y, p_a, p_b, groups=groups, n=n, seed=seed)
    return {"delta": diff(y, p_a, p_b), "ci": [lo, hi], "significant": bool(lo > 0 or hi < 0)}


def average_auc_test(parts: list[tuple], n: int = 1000, seed: int = 0) -> dict:
    """Paired comparison of the AUC averaged over collections.

    Each part is (labels, scores of a, scores of b, groups). Patients are resampled inside each
    collection, so every collection keeps its size and its equal weight in the average.
    """
    rng = np.random.default_rng(seed)
    diff = lambda yy, a, b: _safe_auc(yy, a) - _safe_auc(yy, b)  # noqa: E731
    members = [_group_index(np.asarray(g)) for *_, g in parts]
    vals = []
    for _ in range(n):
        d = []
        for (y, a, b, _g), m in zip(parts, members):
            idx = np.concatenate([m[i] for i in rng.integers(0, len(m), len(m))])
            d.append(diff(y[idx], a[idx], b[idx]))
        if np.isfinite(d).all():
            vals.append(np.mean(d))
    lo, hi = (float(np.percentile(vals, q)) for q in (2.5, 97.5))
    return {"delta": float(np.mean([diff(y, a, b) for y, a, b, _ in parts])), "ci": [lo, hi], "significant": bool(lo > 0 or hi < 0)}


def summarise(y, p, threshold: float, groups=None, n_boot: int = 1000) -> dict:
    y, p = np.asarray(y).astype(int), np.asarray(p, dtype=float)
    out = {"n": int(len(y)), "n_pos": int(y.sum()), "prevalence": float(y.mean())}
    out["auc"], out["auc_ci"] = _safe_auc(y, p), bootstrap(_safe_auc, y, p, groups=groups, n=n_boot)
    out["ap"] = float(average_precision_score(y, p)) if y.any() else float("nan")
    out["sens_at_95spec"] = sens_at_spec(y, p, 0.95)
    out["ece"], out["brier"] = ece(y, p), float(np.mean((p - y) ** 2))
    out["operating_point"] = at_threshold(y, p, threshold)
    for k in ("sensitivity", "specificity"):
        out["operating_point"][k + "_ci"] = bootstrap(lambda yy, pp, k=k: at_threshold(yy, pp, threshold)[k], y, p, groups=groups, n=n_boot)
    return out


def roc_points(y, p, n: int = 101) -> list[list[float]]:
    fpr, tpr, _ = roc_curve(y, p)
    grid = np.linspace(0, 1, n)
    return [[round(float(a), 4), round(float(b), 4)] for a, b in zip(grid, np.interp(grid, fpr, tpr))]


def dice(a: np.ndarray, b: np.ndarray) -> float:
    s = a.sum() + b.sum()
    return float(2 * np.logical_and(a, b).sum() / s) if s else 1.0


def iou(a: np.ndarray, b: np.ndarray) -> float:
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 1.0
