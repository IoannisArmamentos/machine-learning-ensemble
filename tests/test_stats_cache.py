import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps

from ensemble_lab import cache, models
from ensemble_lab.stats import (
    compare_best_vs_rest,
    corrected_repeated_cv_ttest,
    fold_size_ratio,
    holm,
)

# --- corrected t-test ----------------------------------------------------------


def test_corrected_ttest_hand_computed():
    a = np.array([2.0, 4.0, 6.0, 8.0])
    b = np.array([1.0, 2.0, 3.0, 4.0])  # d = 1..4, mean 2.5, var 5/3
    t, p = corrected_repeated_cv_ttest(a, b, test_train_ratio=0.25)
    expected_t = 2.5 / np.sqrt((0.25 + 0.25) * 5 / 3)
    assert t == pytest.approx(expected_t)
    assert p == pytest.approx(2 * sps.t.sf(expected_t, df=3))


def test_zero_ratio_reduces_to_paired_ttest():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=30), rng.normal(size=30)
    t, p = corrected_repeated_cv_ttest(a, b, 0.0)
    ref = sps.ttest_rel(a, b)
    assert t == pytest.approx(ref.statistic) and p == pytest.approx(ref.pvalue)


def test_correction_is_more_conservative():
    rng = np.random.default_rng(1)
    a = rng.normal(0.9, 0.02, 100)
    b = a - rng.normal(0.005, 0.01, 100)
    _, p_plain = corrected_repeated_cv_ttest(a, b, 0.0)
    _, p_corr = corrected_repeated_cv_ttest(a, b, 1 / 9)
    assert p_corr > p_plain


def test_identical_scores():
    a = np.full(10, 0.9)
    assert corrected_repeated_cv_ttest(a, a, 0.1) == (0.0, 1.0)


def test_shape_mismatch():
    with pytest.raises(ValueError):
        corrected_repeated_cv_ttest([1, 2], [1, 2, 3], 0.1)


def test_holm():
    np.testing.assert_allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    np.testing.assert_allclose(holm([0.5, 0.9]), [1.0, 1.0])


def test_compare_best_vs_rest():
    rng = np.random.default_rng(2)
    scores = {"A": rng.normal(0.95, 0.01, 100), "B": rng.normal(0.80, 0.01, 100),
              "C": rng.normal(0.9499, 0.01, 100)}
    df = compare_best_vs_rest(scores, "A", 1 / 9)
    assert list(df["other"]) == ["B", "C"]
    assert df.set_index("other").loc["B", "significant"]
    assert (df["p_holm"] >= df["p"]).all()


def test_fold_size_ratio():
    folds = pd.DataFrame({"n_train": [90, 90], "n_test": [10, 10]})
    assert fold_size_ratio(folds) == pytest.approx(1 / 9)


# --- cache ---------------------------------------------------------------------


def _key(**over):
    spec = dict(experiment="q1", dataset={"name": "wine"},
                model=models.q1_models(13)["CART"], seed=13, n_splits=10, n_repeats=10)
    spec.update(over)
    return cache.cache_key(**spec)


def test_cache_key_sensitivity(monkeypatch):
    base = _key()
    assert base == _key()
    assert base != _key(seed=14)
    assert base != _key(dataset={"name": "breast_cancer"})
    assert base != _key(model=models.q1_models(13)["kNN"])
    assert base != _key(model=models.q1_models(14)["CART"])  # nested random_state
    assert base != _key(n_repeats=1)
    monkeypatch.setattr(cache, "environment", lambda: {"scikit-learn": "0.0"})
    assert base != _key()
    monkeypatch.undo()
    monkeypatch.setattr(cache, "_source_hash", lambda: "changed")
    assert base != _key()


def test_cached_compute_once_and_force(tmp_path):
    calls = []

    def compute():
        calls.append(1)
        return {"value": len(calls)}

    assert cache.cached(tmp_path, "k", compute) == {"value": 1}
    assert cache.cached(tmp_path, "k", compute) == {"value": 1}
    assert len(calls) == 1
    assert cache.cached(tmp_path, "k", compute, force=True) == {"value": 2}
