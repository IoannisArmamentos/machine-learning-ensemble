from dataclasses import replace
from itertools import product

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from ensemble_lab import experiments, roc
from ensemble_lab.config import load_config


@pytest.fixture
def ties_data():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    s = np.round(rng.normal(y * 0.8, 1.0), 1)  # rounded -> many ties
    return y, s


# --- orientation ----------------------------------------------------------------


def test_orient_positive_is_class1_unchanged():
    y = np.array([0, 1, 1, 0])
    s = np.array([0.1, 0.8, 0.6, 0.3])
    y_pos, s_pos = roc.orient(y, s, 1, "proba")
    np.testing.assert_array_equal(y_pos, y)
    np.testing.assert_array_equal(s_pos, s)


def test_orient_positive_is_class0():
    y = np.array([0, 1, 1, 0])
    p = np.array([0.1, 0.8, 0.6, 0.3])
    y_pos, s_pos = roc.orient(y, p, 0, "proba")
    np.testing.assert_array_equal(y_pos, [1, 0, 0, 1])
    np.testing.assert_allclose(s_pos, 1 - p)
    _, d_pos = roc.orient(y, np.array([-2.0, 3.0, 1.0, -0.5]), 0, "decision")
    np.testing.assert_array_equal(d_pos, [2.0, -3.0, -1.0, 0.5])


def test_orient_rejects_bad_input():
    with pytest.raises(ValueError):
        roc.orient(np.array([0, 1, 2]), np.zeros(3), 0, "proba")
    with pytest.raises(ValueError):
        roc.orient(np.array([0, 1]), np.zeros(2), 5, "proba")
    with pytest.raises(ValueError):
        roc.orient(np.array([0, 1]), np.zeros(2), 0, "logit")


def test_reversal_properties(ties_data):
    y, s = ties_data
    a = roc_auc_score(y, s)
    assert roc_auc_score(1 - y, -s) == pytest.approx(a)        # reverse both: unchanged
    assert roc_auc_score(1 - y, s) == pytest.approx(1 - a)     # reverse labels only
    assert roc_auc_score(y, -s) == pytest.approx(1 - a)        # reverse scores only
    p = (s - s.min()) / (s.max() - s.min())
    for kind, score in (("proba", p), ("decision", s)):
        y0, s0 = roc.orient(y, score, 0, kind)
        assert roc_auc_score(y0, s0) == pytest.approx(roc_auc_score(y, score))


# --- AUC ------------------------------------------------------------------------


def test_mann_whitney_auc_matches_brute_force(ties_data):
    y, s = ties_data
    pos, neg = s[y == 1], s[y == 0]
    brute = np.mean([1.0 if a > b else 0.5 if a == b else 0.0 for a, b in product(pos, neg)])
    assert roc.auc_mann_whitney(y, s) == pytest.approx(brute)
    assert roc_auc_score(y, s) == pytest.approx(brute)


def test_roc_three_auc_estimates_agree(ties_data):
    c = roc.roc("m", *ties_data)
    assert c.auc == pytest.approx(c.auc_trapezoid) == pytest.approx(c.auc_mann_whitney)
    assert c.fpr[0] == c.tpr[0] == 0 and c.fpr[-1] == c.tpr[-1] == 1


def test_binary_scores_give_simplistic_curve():
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
    s = np.array([1, 1, 1, 0, 1, 0, 0, 0, 0, 0])
    c = roc.roc("knn", y, s)
    assert c.n_distinct_scores == 2 and len(c.fpr) == 3  # (0,0), one interior point, (1,1)
    tpr, fpr = 3 / 4, 1 / 6
    np.testing.assert_allclose([c.fpr[1], c.tpr[1]], [fpr, tpr])
    assert c.auc == pytest.approx((1 + tpr - fpr) / 2)  # single point: AUC = balanced accuracy


def test_operating_point():
    op = roc.operating_point(np.array([1, 1, 0, 0, 0]), np.array([1, 0, 1, 0, 0]))
    assert (op["tp"], op["fn"], op["fp"], op["tn"]) == (1, 1, 1, 2)
    assert op["tpr"] == 0.5 and op["fpr"] == pytest.approx(1 / 3)


# --- convex hull ----------------------------------------------------------------


def _curve(name, pts):
    f, t = np.array(pts).T
    return roc.RocCurve(name, f, t, np.arange(len(f))[::-1].astype(float), 0, 0, 0, 0)


def test_convex_hull_known_example():
    a = _curve("A", [(0, 0), (0.1, 0.6), (0.5, 0.7), (1, 1)])
    b = _curve("B", [(0, 0), (0.3, 0.9), (1, 1)])
    h = roc.convex_hull([a, b])
    assert list(zip(h["fpr"], h["tpr"])) == [(0, 0), (0.1, 0.6), (0.3, 0.9), (1, 1)]
    assert list(h["models"]) == ["A, B", "A", "B", "A, B"]
    s = h["slope_left"].to_numpy()
    assert np.all(np.diff(s) < 0)  # concave: slopes strictly decreasing
    np.testing.assert_allclose(h["slope_right"][:-1], h["slope_left"][1:])


def test_hull_dominates_all_points(ties_data):
    y, s = ties_data
    curves = [roc.roc("a", y, s), roc.roc("b", y, np.round(s)), roc.roc("c", y, -s)]
    h = roc.convex_hull(curves)
    for c in curves:
        assert np.all(c.tpr <= np.interp(c.fpr, h["fpr"], h["tpr"]) + 1e-12)


def test_cost_ratio_ranges_contiguous():
    a = _curve("A", [(0, 0), (0.1, 0.6), (0.5, 0.7), (1, 1)])
    b = _curve("B", [(0, 0), (0.3, 0.9), (1, 1)])
    h = roc.cost_ratio_range(roc.convex_hull([a, b]), n_pos=50, n_neg=100)
    np.testing.assert_allclose(h["cost_ratio_max"][:-1], h["cost_ratio_min"][1:])
    # vertex (0.1, 0.6): slopes 6 (left) and 1.5 (right); N/P = 2 -> c(FN)/c(FP) in [1/3, 4/3]
    np.testing.assert_allclose(h.loc[1, ["cost_ratio_min", "cost_ratio_max"]], [2 / 6, 2 / 1.5])


# --- Q2 driver --------------------------------------------------------------------


@pytest.fixture(scope="module")
def small_cfg(tmp_path_factory):
    return replace(load_config(), n_splits=3, n_repeats=2, n_jobs=2,
                   cache_dir=tmp_path_factory.mktemp("cache"))


def test_q2_reuses_q1_without_refitting(small_cfg, monkeypatch):
    q1 = experiments.q1(small_cfg)["breast_cancer"]            # populate the cache
    monkeypatch.setattr(experiments, "run_repeated_cv",
                        lambda *a, **k: pytest.fail("Q2 must not refit models"))
    res = experiments.q2(small_cfg)
    assert [c.model for c in res.curves] == [r.model for r in q1]
    assert (res.n_pos, res.n_neg) == (212, 357)                 # malignant = positive
    by_model = {r.model: r for r in q1}
    svm = next(c for c in res.curves if c.model == "SVM")
    y_pos = (by_model["SVM"].y_true == 0).astype(int)
    expected = roc_auc_score(y_pos, -by_model["SVM"].scores[0])  # repetition 0, oriented
    assert svm.auc == pytest.approx(expected)
    for c in res.curves:  # all 569 instances used once
        assert c.auc == pytest.approx(c.auc_mann_whitney)
    assert set(res.table["rank_auc"]) <= set(range(1, 9))


def test_score_kind():
    assert experiments.score_kind("SVM", 13) == "decision"
    assert {experiments.score_kind(m, 13) for m in
            ("CART", "kNN", "Bagging", "RandomSubspace", "RandomForest", "AdaBoost",
             "GradientBoosting")} == {"proba"}


def test_q2_outputs_written(small_cfg, tmp_path):
    res = experiments.q2(small_cfg)
    experiments.write_q2_outputs(res, tmp_path / "t", tmp_path / "f")
    assert (tmp_path / "f" / "q2_roc_breast_cancer.png").stat().st_size > 10_000
    for name in ("q2_auc_breast_cancer", "q2_roc_hull_breast_cancer"):
        assert (tmp_path / "t" / f"{name}.csv").exists()
        assert (tmp_path / "t" / f"{name}.md").exists()
    agree = experiments.q2_rank_agreement(res.table)
    assert -1 <= agree["spearman_rho"] <= 1 and -1 <= agree["kendall_tau"] <= 1
