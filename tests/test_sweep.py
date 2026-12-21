"""Q3 (Bagging sweep) driver. Fitting tests use reduced CV (3 folds, 2 repetitions) and
ensemble sizes {2, 3, 20}; the full 171-configuration grid is checked without fitting."""

from dataclasses import replace

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
from matplotlib.colors import to_rgba

from ensemble_lab import experiments, models
from ensemble_lab.config import load_config
from ensemble_lab.data import load_dataset
from ensemble_lab.plotting import MODEL_COLORS


@pytest.fixture(scope="module")
def small_cfg(tmp_path_factory):
    return replace(load_config(), n_splits=3, n_repeats=2, n_jobs=2,
                   cache_dir=tmp_path_factory.mktemp("cache"))


SIZES = (2, 3, 20)


@pytest.fixture(scope="module")
def q3_small(small_cfg):
    return experiments.sweep("bagging", small_cfg, sizes=SIZES)


@pytest.fixture(scope="module")
def q1_small(small_cfg):
    return experiments.q1(small_cfg)


def test_full_grid_has_171_configurations():
    assert experiments.SWEEP_SIZES == tuple(range(2, 21))
    jobs = experiments.sweep_jobs("bagging", 13)
    assert len(jobs) == 171
    assert [ds.name for ds, *_ in jobs[::57]] == ["wine", "breast_cancer", "digits8"]
    assert [name for _, name, _ in jobs[:57]] == [f"{b}_n{n}" for b in ("CART", "kNN", "SVM")
                                                  for n in range(2, 21)]
    for _, name, est in jobs:
        assert est.named_steps["model"].n_estimators == int(name.rsplit("_n", 1)[1])


def test_results_structure(q3_small):
    assert list(q3_small) == ["wine", "breast_cancer", "digits8"]
    for res in q3_small.values():
        assert [r.model for r in res] == [f"{b}_n{n}" for b in ("CART", "kNN", "SVM")
                                          for n in SIZES]
        assert all(len(r.folds) == 6 for r in res)
    table = experiments.sweep_table(q3_small)
    assert len(table) == 3 * 3 * len(SIZES)


def test_same_splits_as_q1(q3_small, q1_small):
    for name in q3_small:
        hashes = {r.meta["splits_hash"] for r in q3_small[name] + q1_small[name]}
        assert len(hashes) == 1


def test_bagging_configuration_footnote1():
    for base, cls in (("CART", "DecisionTreeClassifier"), ("kNN", "KNeighborsClassifier"),
                      ("SVM", "SVC")):
        for n in (2, 11, 20):
            bag = models.sweep_model("bagging", base, n, 13).named_steps["model"]
            assert type(bag.estimator).__name__ == cls
            assert (bag.n_estimators, bag.max_samples, bag.max_features, bag.bootstrap,
                    bag.bootstrap_features, bag.random_state) == (n, 1.0, 1.0, True, False, 13)


def test_cached_rerun_does_not_refit(small_cfg, q3_small, monkeypatch):
    monkeypatch.setattr(experiments, "run_repeated_cv",
                        lambda *a, **k: pytest.fail("cached sweep must not refit"))
    again = experiments.sweep("bagging", small_cfg, sizes=SIZES)
    assert experiments.fingerprints(again) == experiments.fingerprints(q3_small)


def test_baselines_come_from_q1(q1_small):
    b = experiments.single_baselines(q1_small)
    assert len(b) == 9 and set(b["base"]) == {"CART", "kNN", "SVM"}
    for name, res in q1_small.items():
        for r in res:
            if r.model in ("CART", "kNN", "SVM"):
                row = b[(b["dataset"] == name) & (b["base"] == r.model)].iloc[0]
                assert row["macro_f1_mean"] == r.summary()["macro_f1_mean"]


def test_summary_arithmetic(q3_small, q1_small):
    table = experiments.sweep_table(q3_small)
    s = experiments.sweep_summary(table, experiments.single_baselines(q1_small))
    assert len(s) == 9
    np.testing.assert_allclose(s["gain_n20"], s["n20"] - s["single_macro_f1"])
    row = s.iloc[0]
    g = table[(table["dataset"] == row["dataset"]) & (table["base"] == row["base"])]
    assert row["best_macro_f1"] == g["macro_f1_mean"].max()
    assert row["sizes_above_single"] == int((g["macro_f1_mean"] > row["single_macro_f1"]).sum())


def test_outputs_and_dashed_baseline_colours(q3_small, q1_small, tmp_path):
    figs = experiments.write_sweep_outputs("bagging", q3_small, q1_small,
                                           tmp_path / "t", tmp_path / "f")
    for name in ("wine", "breast_cancer", "digits8"):
        assert (tmp_path / "f" / f"q3_bagging_{name}.png").stat().st_size > 10_000
    for f in ("q3_bagging_sweep.csv", "q3_single_baselines.csv", "q3_summary.csv",
              "q3_summary.md"):
        assert (tmp_path / "t" / f).exists()
    ax = figs["wine"].axes[0]
    solid = [ln for ln in ax.lines if ln.get_linestyle() == "-"]
    dashed = [ln for ln in ax.lines if ln.get_linestyle() == "--"]
    assert len(solid) == 3 and len(dashed) == 3
    for base, ln_s, ln_d in zip(("CART", "kNN", "SVM"), solid, dashed):
        assert to_rgba(ln_s.get_color()) == to_rgba(ln_d.get_color()) == to_rgba(MODEL_COLORS[base])
        assert len(ln_s.get_xdata()) == len(SIZES)


def test_ensembles_are_nested_in_size():
    """With a fixed random_state, the size-n ensemble's bootstrap samples are the first n
    of the size-(n+1) ensemble, so each curve follows one growing ensemble."""
    ds = load_dataset("wine")
    small = models.bagging(models.cart(13), 5, 13).fit(ds.X, ds.y)
    large = models.bagging(models.cart(13), 6, 13).fit(ds.X, ds.y)
    for a, b in zip(small.estimators_samples_, large.estimators_samples_[:5]):
        np.testing.assert_array_equal(a, b)
