"""Q4 (Random Subspace sweep) and its comparison with Q3. Fitting tests use reduced CV
(3 folds, 2 repetitions) and ensemble sizes {2, 20}; the full grid is checked without fitting."""

from dataclasses import replace

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from ensemble_lab import experiments, models
from ensemble_lab.config import load_config
from ensemble_lab.data import load_dataset

SIZES = (2, 20)


@pytest.fixture(scope="module")
def small_cfg(tmp_path_factory):
    return replace(load_config(), n_splits=3, n_repeats=2, n_jobs=-1,
                   cache_dir=tmp_path_factory.mktemp("cache"))


@pytest.fixture(scope="module")
def runs(small_cfg):
    return {
        "rs": experiments.sweep("random_subspace", small_cfg, sizes=SIZES),
        "bag": experiments.sweep("bagging", small_cfg, sizes=SIZES),
        "q1": experiments.q1(small_cfg),
    }


def test_full_grid_and_footnote2_configuration():
    jobs = experiments.sweep_jobs("random_subspace", 13)
    assert len(jobs) == 171
    assert [name for _, name, _ in jobs[:57]] == [f"{b}_n{n}" for b in ("CART", "kNN", "SVM")
                                                  for n in range(2, 21)]
    for _, name, est in jobs:
        rs = est.named_steps["model"]
        assert (rs.n_estimators, rs.max_samples, rs.max_features, rs.bootstrap,
                rs.bootstrap_features, rs.random_state) == (
                    int(name.rsplit("_n", 1)[1]), 1.0, 0.5, False, False, 13)
    assert experiments.SWEEP_EXPERIMENTS["random_subspace"] == "q4"


@pytest.mark.parametrize("dataset,n_features", [("wine", 13), ("breast_cancer", 30),
                                                ("digits8", 64)])
def test_members_use_all_samples_and_half_the_features(dataset, n_features):
    ds = load_dataset(dataset)
    rs = models.random_subspace(models.cart(13), 5, 13).fit(ds.X, ds.y)
    assert len(rs.estimators_features_) == 5
    for feats, samples in zip(rs.estimators_features_, rs.estimators_samples_):
        # each member: floor(d/2) features drawn WITHOUT replacement -> no duplicate within it.
        # Different members are drawn independently and may legitimately share a subset,
        # so no uniqueness across members is required.
        assert len(feats) == n_features // 2 == len(set(feats))
        assert ((feats >= 0) & (feats < n_features)).all()
        np.testing.assert_array_equal(np.sort(samples), np.arange(len(ds.y)))  # all rows, once


def test_same_splits_as_q1_and_q3(runs):
    for name in runs["rs"]:
        hashes = {r.meta["splits_hash"] for key in ("rs", "bag", "q1") for r in runs[key][name]}
        assert len(hashes) == 1


def test_cached_rerun_does_not_refit(small_cfg, runs, monkeypatch):
    monkeypatch.setattr(experiments, "run_repeated_cv",
                        lambda *a, **k: pytest.fail("cached sweep must not refit"))
    again = experiments.sweep("random_subspace", small_cfg, sizes=SIZES)
    assert experiments.fingerprints(again) == experiments.fingerprints(runs["rs"])


def test_comparison_arithmetic(runs):
    comp = experiments.sweep_comparison(runs["bag"], runs["rs"])
    assert len(comp) == 3 * 3 * len(SIZES)
    np.testing.assert_allclose(comp["subspace_minus_bagging"],
                               comp["subspace_macro_f1"] - comp["bagging_macro_f1"])
    rs = experiments.sweep_table(runs["rs"]).set_index(["dataset", "base", "n_estimators"])
    row = comp.iloc[0]
    assert row["subspace_macro_f1"] == rs.loc[(row["dataset"], row["base"], row["n_estimators"]),
                                              "macro_f1_mean"]
    summ = experiments.sweep_comparison_summary(comp)
    assert len(summ) == 9 and (summ["n_sizes"] == len(SIZES)).all()
    assert (summ["sizes_subspace_better"] <= summ["n_sizes"]).all()


def test_significance_families(runs):
    sig = experiments.sweep_significance(runs["rs"], runs["bag"], runs["q1"])
    assert len(sig) == 18
    assert sig.groupby("family").size().to_dict() == {"subspace_vs_bagging": 9,
                                                      "subspace_vs_single": 9}
    assert (sig["p_holm"] >= sig["p"] - 1e-15).all() and (sig["p_holm"] <= 1).all()
    assert (sig["n"] == 20).all()
    rs = {r.model: r for r in runs["rs"]["wine"]}
    single = {r.model: r for r in runs["q1"]["wine"]}
    row = sig[(sig["family"] == "subspace_vs_single") & (sig["dataset"] == "wine")
              & (sig["base"] == "kNN")].iloc[0]
    assert row["mean_diff"] == pytest.approx(
        np.mean(rs["kNN_n20"].fold_scores() - single["kNN"].fold_scores()))


def test_significance_requires_identical_splits(runs, small_cfg):
    other = experiments.sweep("bagging", replace(small_cfg, seed=14), sizes=SIZES)
    with pytest.raises(RuntimeError, match="identical CV splits"):
        experiments.sweep_significance(runs["rs"], other, runs["q1"])


def test_outputs_written(runs, tmp_path):
    experiments.write_sweep_outputs("random_subspace", runs["rs"], runs["q1"],
                                    tmp_path / "t", tmp_path / "f")
    experiments.write_sweep_comparison(runs["rs"], runs["bag"], runs["q1"], tmp_path / "t")
    for name in ("wine", "breast_cancer", "digits8"):
        assert (tmp_path / "f" / f"q4_random_subspace_{name}.png").stat().st_size > 10_000
    for f in ("q4_random_subspace_sweep.csv", "q4_single_baselines.csv", "q4_summary.csv",
              "q4_summary.md", "q4_vs_q3_by_size.csv", "q4_vs_q3_summary.csv",
              "q4_vs_q3_summary.md", "q4_significance_n20.csv", "q4_significance_n20.md"):
        assert (tmp_path / "t" / f).exists(), f
