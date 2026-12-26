"""Q6 stacking on synthetic data: generator arguments, grid, aggregation, outputs."""

from dataclasses import replace

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
from matplotlib.colors import to_rgba
from sklearn.datasets import make_classification

from ensemble_lab import experiments, models
from ensemble_lab.config import load_config
from ensemble_lab.data import CLASS_SEPS, make_synthetic
from ensemble_lab.plotting import MODEL_COLORS

SEED = 13
SEEDS = [13, 43, 73, 103, 133]
SMALL_SEPS = (0.1, 0.9)


def test_generator_arguments_and_defaults():
    """Unspecified make_classification arguments are the scikit-learn defaults."""
    d = make_synthetic(0.3, 43)
    X, y = make_classification(
        n_samples=500, n_features=20, n_informative=15, n_redundant=5, n_classes=2,
        n_clusters_per_class=5, class_sep=0.3, random_state=43,
        n_repeated=0, flip_y=0.01, weights=None, shuffle=True, hypercube=True, shift=0.0,
        scale=1.0)
    np.testing.assert_array_equal(d.X, X)
    np.testing.assert_array_equal(d.y, y)
    assert d.positive_label == 1 and min(d.class_counts.values()) > 200  # balanced classes


def test_full_grid_without_fitting():
    """25 datasets x 5 models = 125 jobs; models are exactly the Q5 configurations."""
    jobs = experiments.synthetic_jobs(SEED)
    assert len(jobs) == 125
    grid = [(ds.spec["class_sep"], ds.spec["random_state"]) for ds, _, _ in jobs[::5]]
    assert grid == [(c, s) for c in CLASS_SEPS for s in SEEDS]
    assert len({ds.name for ds, _, _ in jobs}) == 25
    assert len({ds.X.tobytes() for ds, _, _ in jobs[::5]}) == 25  # all datasets differ
    q5 = models.q5_models(SEED)
    for i, (ds, name, est) in enumerate(jobs):
        assert name == experiments.Q5_ORDER[i % 5]
        assert ds.X.shape == (500, 20)
        assert repr(est.get_params(deep=True)) == repr(q5[name].get_params(deep=True))
    keys = {experiments.cache_key(experiment="q6", dataset=ds.spec, model_name=name, model=est,
                                  seed=SEED, n_splits=10, n_repeats=10) for ds, name, est in jobs}
    assert len(keys) == 125  # no two configurations share a cache entry


@pytest.fixture(scope="module")
def small_cfg(tmp_path_factory):
    return replace(load_config(), n_splits=3, n_repeats=2, n_jobs=-1,
                   cache_dir=tmp_path_factory.mktemp("cache"))


@pytest.fixture(scope="module")
def q6_small(small_cfg):
    return experiments.q6(small_cfg, class_seps=SMALL_SEPS)


def test_q6_structure_and_shared_splits(q6_small):
    assert list(q6_small) == [(c, s) for c in SMALL_SEPS for s in SEEDS]
    for (sep, rs), res in q6_small.items():
        assert [r.model for r in res] == list(experiments.Q5_ORDER)
        assert {r.dataset for r in res} == {f"synthetic_sep{sep}_rs{rs}"}
        assert len({r.meta["splits_hash"] for r in res}) == 1  # paired folds
        assert all(len(r.folds) == 6 and r.meta["seed"] == SEED for r in res)
        assert all(np.isfinite(r.scores).all() for r in res)


def test_q6_cached_rerun_does_not_refit(small_cfg, q6_small, monkeypatch):
    def fail(*a, **k):
        raise AssertionError("refit although cached")
    monkeypatch.setattr(experiments, "run_repeated_cv", fail)
    again = experiments.q6(small_cfg, class_seps=SMALL_SEPS)
    assert experiments.fingerprints(again) == experiments.fingerprints(q6_small)


def test_q6_recompute_independent_of_n_jobs(small_cfg, q6_small, tmp_path):
    cfg = replace(small_cfg, n_jobs=2, cache_dir=tmp_path)
    fresh = experiments.q6(cfg, class_seps=(0.9,))
    fp = experiments.fingerprints(q6_small)
    assert experiments.fingerprints(fresh) == {k: v for k, v in fp.items() if "sep0.9" in k[0]}


def test_table_and_aggregation(q6_small):
    t = experiments.q6_table(q6_small)
    assert len(t) == 50 and set(t["class_sep"]) == set(SMALL_SEPS)
    assert (t.groupby(["class_sep", "random_state"])["rank_macro"].min() == 1).all()
    by = experiments.q6_by_class_sep(t)
    assert len(by) == 2 * 5 and (by["n_datasets"] == 5).all()
    # D-9: plotted value = mean over the 5 datasets of each dataset's mean macro-F1
    for (sep, model), row in by.set_index(["class_sep", "model"]).iterrows():
        per_dataset = [r.repetition_scores()["macro_f1"].mean()
                       for (c, _), res in q6_small.items() if c == sep
                       for r in res if r.model == model]
        assert len(per_dataset) == 5
        np.testing.assert_allclose(row["macro_f1_mean"], np.mean(per_dataset))
        np.testing.assert_allclose(row["macro_f1_sd_datasets"], np.std(per_dataset, ddof=1))
    assert (by.groupby("class_sep")["datasets_ranked_first"].sum() >= 5).all()
    f = experiments.q6_formatted(by)
    assert list(f["class_sep"]) == list(SMALL_SEPS)
    assert all(" ± " in v for m in experiments.Q5_ORDER for v in f[m])


def test_significance(q6_small):
    sig = experiments.q6_significance(q6_small)
    assert len(sig) == 10 * 4 and (sig["model"] == "Stacking").all()
    per_dataset = sig.groupby(["class_sep", "random_state"])
    assert (per_dataset["is_best_base"].sum() == 1).all()
    assert (sig["p_holm"] >= sig["p"] - 1e-15).all()
    one = experiments.q5_significance(q6_small[(0.9, 73)])  # Holm within each dataset
    got = sig[(sig["class_sep"] == 0.9) & (sig["random_state"] == 73)]
    np.testing.assert_allclose(got["p_holm"], one["p_holm"])
    summ = experiments.q6_significance_summary(sig)
    assert len(summ) == 2 * 5 and (summ["n_datasets"] == 5).all()
    assert set(summ["other"]) == set(experiments.Q5_BASES) | {"best base (per dataset)"}
    assert ((summ["stacking_sig_better"] + summ["stacking_sig_worse"]) <= 5).all()
    row = summ[(summ["class_sep"] == 0.1) & (summ["other"] == "SVM")].iloc[0]
    d = sig[(sig["class_sep"] == 0.1) & (sig["other"] == "SVM")]
    np.testing.assert_allclose(row["mean_diff"], d["mean_diff_stacking_minus_other"].mean())


def test_outputs_and_line_figure(q6_small, tmp_path):
    fig = experiments.write_q6_outputs(q6_small, tmp_path / "t", tmp_path / "f")
    assert (tmp_path / "f" / "q6_synthetic_class_sep.png").stat().st_size > 10_000
    for f in ("q6_results.csv", "q6_by_class_sep.csv", "q6_by_class_sep.md",
              "q6_significance.csv", "q6_significance_summary.csv",
              "q6_significance_summary.md"):
        assert (tmp_path / "t" / f).exists(), f
    ax = fig.axes[0]
    by = experiments.q6_by_class_sep(experiments.q6_table(q6_small)).set_index("model")
    lines = [c.lines[0] for c in ax.containers]
    assert len(lines) == 5  # one line per algorithm
    assert [c.get_label() for c in ax.containers] == list(experiments.Q5_ORDER)
    for line, model in zip(lines, experiments.Q5_ORDER):
        assert to_rgba(line.get_color()) == to_rgba(MODEL_COLORS[model])
        np.testing.assert_allclose(np.asarray(line.get_xdata(), dtype=float), SMALL_SEPS)
        np.testing.assert_allclose(np.asarray(line.get_ydata(), dtype=float),
                                   by.loc[model, "macro_f1_mean"].to_numpy())
    assert list(ax.get_xticks()) == list(SMALL_SEPS) and ax.get_xlabel() == "class_sep"
