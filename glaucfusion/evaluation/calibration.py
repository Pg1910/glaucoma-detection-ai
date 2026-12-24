"""Turn network outputs into probabilities, decisions and honest abstentions."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


def sigmoid(z):
    return 1 / (1 + np.exp(-np.asarray(z, dtype=float)))


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def balanced_weights(y: np.ndarray, source: np.ndarray | None = None) -> np.ndarray:
    """Weights that make the reference prevalence one half, and no single source decide.

    A new hospital resembles a new source, not the pooled mix, and one source holds
    78% of the validation glaucoma. Inside each class, a source therefore counts by the
    square root of its size, as in training.
    """
    y = np.asarray(y)
    w = np.ones(len(y))
    if source is not None:
        _, cell, n = np.unique([f"{s}|{c}" for s, c in zip(source, y)], return_inverse=True, return_counts=True)
        w = 1 / np.sqrt(n[cell])
    for c in (0, 1):
        if (y == c).any():
            w[y == c] *= 0.5 / w[y == c].sum()
    return w


def fit_platt(z: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    """Slope and intercept of the calibrated log-odds, at 50% prevalence."""
    z, y, w = (np.asarray(v, float) for v in (z, y, w))

    def nll(t):
        s = t[0] * z + t[1]
        return float(np.sum(w * (np.logaddexp(0, s) - y * s)) + 1e-4 * (t[0] - 1) ** 2)

    a, b = minimize(nll, [1.0, 0.0], method="L-BFGS-B", bounds=[(0.05, 20), (-10, 10)]).x
    return float(a), float(b)


def at_prevalence(p: np.ndarray, prevalence: float) -> np.ndarray:
    """Bayes' rule: move a probability from 50% prevalence to another one."""
    return sigmoid(logit(p) + logit(prevalence))


def conformal_quantiles(p: np.ndarray, y: np.ndarray, alpha: float, w: np.ndarray | None = None) -> tuple[float, float]:
    """Class-conditional split-conformal limits, optionally with weights per image.

    A label stays plausible while its score is above its limit. When both labels
    stay plausible the system abstains and asks for a human reading.
    Returns (lowest p that keeps "glaucoma", highest p that keeps "healthy").
    """

    w = np.ones(len(p)) if w is None else w

    def limit(s: np.ndarray, v: np.ndarray) -> float:
        order = np.argsort(s)
        # The patient being judged takes part with an average weight.
        share = np.cumsum(v[order]) / (v.sum() + v.mean())
        k = int(np.searchsorted(share, alpha + 1e-12, side="right")) - 1
        return float(s[order][k]) if k >= 0 else float("-inf")

    return limit(p[y == 1], w[y == 1]), -limit(-p[y == 0], w[y == 0])


def decide(p: np.ndarray, low: float, high: float) -> np.ndarray:
    """1 glaucoma suspected, 0 not suspected, -1 undetermined.

    ``low`` is the glaucoma limit and ``high`` the healthy limit. Between them
    both labels are plausible (or, if the limits cross, neither is).
    """
    p = np.asarray(p)
    a, b = min(low, high), max(low, high)
    return np.where(p > b, 1, np.where(p < a, 0, -1))
