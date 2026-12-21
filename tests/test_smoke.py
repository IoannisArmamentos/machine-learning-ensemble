"""End-to-end smoke runs on the real datasets with ONE repetition of 10-fold CV.

Not the assignment experiments (N=10); run explicitly with:  pytest -m smoke -s
"""

import numpy as np
import pandas as pd
import pytest

from ensemble_lab import models
from ensemble_lab.data import REAL_DATASETS, load_dataset
from ensemble_lab.evaluation import run_repeated_cv, summary_table
from ensemble_lab.stats import compare_best_vs_rest, fold_size_ratio

pytestmark = pytest.mark.smoke
SEED = 13


def _check(res, ds):
    assert len(res.folds) == 10
    assert res.folds[["macro_f1", "micro_f1"]].apply(lambda c: c.between(0, 1)).all().all()
    if ds.positive_label is not None:
        assert np.isfinite(res.scores).all()


@pytest.mark.parametrize("name", REAL_DATASETS)
def test_q1_models_one_repetition(name):
    ds = load_dataset(name)
    results = []
    for mname, est in models.q1_models(SEED).items():
        res = run_repeated_cv(est, ds.X, ds.y, seed=SEED, n_repeats=1, n_jobs=-1,
                              dataset=name, model=mname)
        _check(res, ds)
        results.append(res)
    table = summary_table(results)
    with pd.option_context("display.width", 200, "display.precision", 4):
        print(f"\n[{name}] class counts {ds.class_counts}\n",
              table.drop(columns=["dataset", "macro_f1_std", "micro_f1_std"]).to_string())
        warn = {r.model: r.meta["warnings"] for r in results if r.meta["warnings"]}
        print("warnings:", warn or "none")
    scores = {r.model: r.fold_scores() for r in results}
    best = table.loc[table["macro_f1_mean"].idxmax(), "model"]
    cmp = compare_best_vs_rest(scores, best, fold_size_ratio(results[0].folds))
    assert len(cmp) == 7


@pytest.mark.parametrize("name", REAL_DATASETS)
def test_stacking_one_repetition(name):
    ds = load_dataset(name)
    res = run_repeated_cv(models.stacking(SEED), ds.X, ds.y, seed=SEED, n_repeats=1,
                          n_jobs=-1, dataset=name, model="Stacking")
    _check(res, ds)
    s = res.summary()
    print(f"\n[{name}] Stacking macro-F1 {s['macro_f1_mean']:.4f} "
          f"fit+predict {s['fit_predict_time_s']:.1f}s wall {s['wall_time_s']:.1f}s "
          f"warnings: {res.meta['warnings'] or 'none'}")


def test_sweep_and_synthetic_one_repetition():
    from ensemble_lab.data import make_synthetic

    ds = load_dataset("digits8")
    for kind in ("bagging", "random_subspace"):
        res = run_repeated_cv(models.sweep_model(kind, "SVM", 2, SEED), ds.X, ds.y, seed=SEED,
                              n_repeats=1, n_jobs=-1)
        _check(res, ds)
    syn = make_synthetic(0.1, SEED)
    res = run_repeated_cv(models.stacking(SEED), syn.X, syn.y, seed=SEED, n_repeats=1, n_jobs=-1)
    _check(res, syn)
