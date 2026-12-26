"""Q5 stacking: configuration, leakage, reuse of Q1 base results, outputs."""

from dataclasses import replace

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
from matplotlib.colors import to_rgba
from sklearn.base import clone
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

from ensemble_lab import experiments, models
from ensemble_lab.config import load_config
from ensemble_lab.data import load_dataset
from ensemble_lab.plotting import MODEL_COLORS

SEED = 13


class SpyScaler(StandardScaler):
    fitted: list = []

    def fit(self, X, y=None, sample_weight=None):
        SpyScaler.fitted.append(frozenset(np.asarray(X)[:, 0].round().astype(int)))
        return super().fit(X, y, sample_weight)


@pytest.fixture
def outer_split():
    X, y = make_classification(n_samples=150, n_features=5, random_state=0)
    Xid = np.column_stack([np.arange(len(X)), X])
    train, test = next(RepeatedStratifiedKFold(n_splits=10, n_repeats=1,
                                               random_state=SEED).split(X, y))
    return Xid, y, train, test


def test_configuration_matches_assignment():
    st = models.stacking(SEED)
    assert (st.cv, st.passthrough, st.stack_method) == (5, False, "auto")
    q1 = models.q1_models(SEED)
    for (name, pipe), q1_name in zip(st.estimators, ("CART", "kNN", "SVM", "RandomForest")):
        assert [n for n, _ in pipe.steps] == ["scaler", "model"]
        assert repr(pipe.get_params(deep=True)) == repr(q1[q1_name].get_params(deep=True))
    default_lr = LogisticRegression().get_params()
    params = st.final_estimator.get_params()
    assert {k: v for k, v in params.items() if repr(v) != repr(default_lr[k])} == {
        "random_state": SEED}  # no effect with the default lbfgs solver


def test_scalers_fitted_only_on_inner_training_folds(outer_split, monkeypatch):
    """Every base scaler is fitted on the outer training set (final refit) or on one of the
    5 inner training folds, never on outer-test or inner-validation rows."""
    Xid, y, train, test = outer_split
    monkeypatch.setattr(models, "StandardScaler", SpyScaler)
    SpyScaler.fitted = []
    models.stacking(SEED).fit(Xid[train], y[train])
    inner = [frozenset(train[tr]) for tr, _ in StratifiedKFold(5).split(Xid[train], y[train])]
    expected = [frozenset(train)] + inner
    assert len(SpyScaler.fitted) == 4 * 6
    for rows in SpyScaler.fitted:
        assert rows in expected
        assert rows.isdisjoint(test)
    for k, (_, val) in enumerate(StratifiedKFold(5).split(Xid[train], y[train])):
        assert inner[k].isdisjoint(train[val])  # inner validation rows never in that fit
    assert sorted(SpyScaler.fitted.count(r) for r in expected) == [4] * 6


def test_meta_learner_trained_on_inner_out_of_fold_predictions(outer_split):
    """The meta-classifier equals a LogisticRegression fitted on the 5-fold out-of-fold
    predictions of the base learners on the outer training set only."""
    Xid, y, train, _ = outer_split
    X, yt = Xid[train], y[train]
    st = models.stacking(SEED).fit(X, yt)
    cols = []
    for (_, est), method in zip(st.estimators, st.stack_method_):
        p = cross_val_predict(clone(est), X, yt, cv=StratifiedKFold(5), method=method)
        cols.append(p[:, 1:] if method == "predict_proba" else p.reshape(len(yt), -1))
    meta = clone(st.final_estimator).fit(np.hstack(cols), yt)
    np.testing.assert_allclose(st.final_estimator_.coef_, meta.coef_, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(st.final_estimator_.intercept_, meta.intercept_, rtol=1e-6,
                               atol=1e-8)


@pytest.mark.parametrize("dataset", ["wine", "breast_cancer"])
def test_static_stack_methods_match_fitted(dataset):
    ds = load_dataset(dataset)
    st = models.stacking(SEED).fit(ds.X, ds.y)
    table = experiments.stack_methods(SEED)
    assert list(table["method"]) == st.stack_method_
    assert list(table["method"]) == ["predict_proba", "predict_proba", "decision_function",
                                     "predict_proba"]
    n_meta = st.transform(ds.X[:3]).shape[1]
    assert table[f"meta_features_{dataset}"].sum() == n_meta  # 12 for wine, 4 for binary


@pytest.fixture(scope="module")
def small_cfg(tmp_path_factory):
    return replace(load_config(), n_splits=3, n_repeats=2, n_jobs=-1,
                   cache_dir=tmp_path_factory.mktemp("cache"))


@pytest.fixture(scope="module")
def q5_small(small_cfg):
    experiments.q1(small_cfg)  # base learners cached first, as in the real workflow
    return experiments.q5(small_cfg)


def test_q5_reuses_q1_base_results(small_cfg, q5_small, monkeypatch):
    calls = []
    real = experiments.run_repeated_cv
    monkeypatch.setattr(experiments, "run_repeated_cv",
                        lambda est, *a, **k: calls.append(k.get("model")) or real(est, *a, **k))
    res = experiments.q5(small_cfg, force=True)  # force recomputes stacking only
    # calls without a model name are the untimed worker warm-up (nothing is stored)
    assert [m for m in calls if m] == ["Stacking"] * 3
    q1 = experiments.q1(small_cfg)
    for name in res:
        assert [r.model for r in res[name]] == list(experiments.Q5_ORDER)
        for r in res[name][:4]:
            base = next(b for b in q1[name] if b.model == r.model)
            assert r.fingerprint() == base.fingerprint()
        assert len({r.meta["splits_hash"] for r in res[name]}) == 1
    assert experiments.fingerprints(res) == experiments.fingerprints(q5_small)


def test_significance_table(q5_small):
    sig = experiments.q5_significance(q5_small["digits8"])
    assert list(sig["other"]) == ["CART", "kNN", "SVM", "RandomForest"]
    assert (sig["model"] == "Stacking").all() and sig["is_best_base"].sum() == 1
    assert (sig["p_holm"] >= sig["p"] - 1e-15).all()


def test_outputs_and_bar_chart(q5_small, tmp_path):
    figs = experiments.write_q5_outputs(q5_small, SEED, tmp_path / "t", tmp_path / "f")
    for name in ("wine", "breast_cancer", "digits8"):
        assert (tmp_path / "f" / f"q5_stacking_{name}.png").stat().st_size > 10_000
    for f in ("q5_stacking_results.csv", "q5_stacking_results.md", "q5_significance.csv",
              "q5_significance.md", "q5_stack_methods.csv", "q5_stack_methods.md"):
        assert (tmp_path / "t" / f).exists(), f
    ax = figs["wine"].axes[0]
    bars = ax.patches
    assert len(bars) == 5 and ax.get_ylim()[0] == 0  # zero baseline
    assert [t.get_text() for t in ax.get_xticklabels()] == list(experiments.Q5_ORDER)
    for bar, model in zip(bars, experiments.Q5_ORDER):
        assert to_rgba(bar.get_facecolor()) == to_rgba(MODEL_COLORS[model])
    t = experiments.q5_table(q5_small["wine"]).set_index("model")
    np.testing.assert_allclose([b.get_height() for b in bars],
                               t.loc[list(experiments.Q5_ORDER), "macro_f1_mean"])
    bar_container = next(c for c in ax.containers if getattr(c, "errorbar", None) is not None)
    assert len(bar_container.errorbar.lines[2][0].get_segments()) == 5  # one error bar per bar


def test_meta_feature_influence_diagnostic():
    d = experiments.meta_feature_influence(SEED)
    assert len(d) == 12 and set(d["base"]) == {"CART", "kNN", "SVM", "RF"}
    assert (d.groupby("dataset")["n_meta_features"].sum().to_dict()
            == {"wine": 12, "breast_cancer": 4, "digits8": 4})
    np.testing.assert_allclose(d["influence"], d["mean_abs_coef"] * d["meta_feature_sd"])
    assert (d.loc[d["base"] != "SVM", "meta_feature_sd"] <= 0.5).all()  # probabilities
