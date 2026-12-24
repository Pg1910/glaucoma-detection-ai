import numpy as np
import pandas as pd
import pytest

from glaucfusion.data.build_dataset import assign_splits, near_duplicates
from glaucfusion.evaluation import calibration as cal
from glaucfusion.evaluation import metrics as M

rng = np.random.default_rng(0)


def scores(n=2000, shift=2.0, prev=0.5):
    y = (rng.random(n) < prev).astype(int)
    return y, rng.normal(size=n) + shift * y


def test_threshold_metrics_by_hand():
    r = M.at_threshold(np.array([1, 1, 0, 0]), np.array([0.9, 0.2, 0.8, 0.1]), 0.5)
    assert (r["tp"], r["fn"], r["fp"], r["tn"]) == (1, 1, 1, 1)
    assert r["sensitivity"] == r["specificity"] == r["accuracy"] == 0.5


def test_threshold_for_sensitivity_reaches_target():
    y, p = scores()
    t = M.threshold_for_sensitivity(y, p, 0.9)
    assert M.at_threshold(y, p, t)["sensitivity"] >= 0.9


def test_platt_recovers_probabilities():
    y, z = scores(20000)
    a, b = cal.fit_platt(z, y, cal.balanced_weights(y))
    assert a == pytest.approx(2.0, abs=0.15) and b == pytest.approx(-2.0, abs=0.2)
    assert M.ece(y, cal.sigmoid(a * z + b)) < 0.03


def test_prevalence_shift_is_bayes_rule():
    assert cal.at_prevalence(0.5, 0.03) == pytest.approx(0.03)
    p = 0.9
    expected = 0.9 * 0.1 / (0.9 * 0.1 + 0.1 * 0.9)
    assert cal.at_prevalence(p, 0.1) == pytest.approx(expected)


def test_conformal_error_is_controlled():
    y, z = scores(4000)
    lo, hi = cal.conformal_quantiles(z[:2000], y[:2000], 0.1)
    d = cal.decide(z[2000:], lo, hi)
    t = y[2000:]
    assert (d[t == 1] == 0).mean() <= 0.13
    assert (d[t == 0] == 1).mean() <= 0.13


def test_weighted_limits_match_the_plain_ones_when_weights_are_equal():
    y, z = scores(400)
    assert cal.conformal_quantiles(z, y, 0.1) == cal.conformal_quantiles(z, y, 0.1, np.full(400, 7.0))


def test_a_large_source_does_not_decide_alone():
    y = np.repeat([0, 1, 0, 1], [900, 900, 100, 100])
    source = np.repeat(["big", "small"], [1800, 200])
    w = cal.balanced_weights(y, source)
    assert w[y == 1].sum() == pytest.approx(0.5) and w[y == 0].sum() == pytest.approx(0.5)
    assert w[source == "big"].sum() / w[source == "small"].sum() == pytest.approx(3)  # 9 times larger, counts 3 times as much


def test_bootstrap_by_patient_is_wider_for_repeated_images():
    y, p = scores(150)
    yy, pp, g = np.repeat(y, 8), np.repeat(p, 8), np.repeat(np.arange(150), 8)
    a, b = M.bootstrap(M._safe_auc, yy, pp, n=300), M.bootstrap(M._safe_auc, yy, pp, groups=g, n=300)
    assert (b[1] - b[0]) > 1.8 * (a[1] - a[0])


def test_paired_test_sees_no_difference_between_identical_models():
    y, p = scores(300)
    r = M.paired_auc_test(y, p, p, n=100)
    assert r["delta"] == 0 and not r["significant"]


def test_only_copies_of_a_photograph_are_grouped():
    base = rng.integers(-80, 80, (3, 7744)).astype(np.int8)
    twin = np.clip(base[0] + rng.normal(0, 10, 7744), -127, 127).astype(np.int8)
    g = near_duplicates([b.tobytes() for b in (*base, twin)])
    assert g[0] == g[3] and len(set(g[:3])) == 3


def test_patients_never_span_splits():
    n = 600
    df = pd.DataFrame(
        {
            "source": rng.choice(["ODIR", "ORIGA", "HYGD"], n),
            "label": rng.integers(0, 2, n),
            "subset": "",
            "dup_group": np.where(rng.random(n) < 0.05, 7, np.arange(n) + 100),
        }
    )
    df["patient"] = df.source + ":" + pd.Series(rng.integers(0, 150, n)).astype(str)
    out = assign_splits(df)
    kept = out[out.split != "excluded"]
    assert kept.groupby("group").split.nunique().max() == 1
    assert (kept[kept.source == "HYGD"].split == "external").all()
    assert set(kept[kept.source != "HYGD"].split) <= {"train", "val", "test"}


def test_fast_auc_equals_scikit_learn():
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(3)
    for k in range(20):
        y = rng.integers(0, 2, 150)
        p = rng.normal(size=150) + y
        p = np.round(p, 1) if k % 2 else p  # half the cases have ties
        assert M._safe_auc(y, p) == pytest.approx(roc_auc_score(y, p), abs=1e-12)
    assert np.isnan(M._safe_auc(np.ones(5), np.arange(5)))


def test_average_test_weights_collections_equally():
    rng = np.random.default_rng(3)
    parts = []
    for size, shift in ((2000, 0.0), (200, 2.0)):  # model a is better only in the small collection
        y = rng.integers(0, 2, size)
        b = rng.normal(size=size)
        parts.append((y, b + shift * y, b, np.arange(size)))
    r = M.average_auc_test(parts, n=200)
    small = M._safe_auc(parts[1][0], parts[1][1]) - M._safe_auc(parts[1][0], parts[1][2])
    assert abs(r["delta"] - small / 2) < 1e-9
    assert r["ci"][0] < r["delta"] < r["ci"][1] and r["significant"]


def test_average_test_sees_no_difference_between_identical_models():
    y, p = np.tile([0, 1], 50), np.random.default_rng(1).random(100)
    r = M.average_auc_test([(y, p, p, np.arange(100))] * 2, n=50)
    assert r["delta"] == 0 and not r["significant"]
