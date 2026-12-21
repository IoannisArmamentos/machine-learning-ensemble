"""Repeated stratified k-fold CV engine and result aggregation.

For every fold the engine keeps the test-set predictions, the continuous score of
``classes_[1]`` (binary problems only), fit and prediction times and the fold-level
macro/micro-F1. Per-repetition F1 is computed from the pooled out-of-fold predictions
of that repetition (each sample is predicted exactly once per repetition).
"""

from __future__ import annotations

import hashlib
import time
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, clone
from sklearn.metrics import f1_score
from sklearn.model_selection import RepeatedStratifiedKFold


@dataclass
class CVResult:
    dataset: str
    model: str
    y_true: np.ndarray            # (n_samples,)
    y_pred: np.ndarray            # (n_repeats, n_samples) out-of-fold predictions
    scores: np.ndarray | None     # (n_repeats, n_samples) score of classes_[1]; None if multiclass
    folds: pd.DataFrame           # one row per fold (n_repeats * n_splits rows)
    wall_time: float              # elapsed seconds for the whole run (nondeterministic)
    meta: dict = field(default_factory=dict)

    # -- aggregation -----------------------------------------------------------
    def repetition_scores(self) -> pd.DataFrame:
        """macro/micro-F1 per repetition from pooled out-of-fold predictions."""
        rows = [
            {
                "repeat": r,
                "macro_f1": f1_score(self.y_true, self.y_pred[r], average="macro"),
                "micro_f1": f1_score(self.y_true, self.y_pred[r], average="micro"),
            }
            for r in range(self.y_pred.shape[0])
        ]
        return pd.DataFrame(rows)

    def fold_scores(self, metric: str = "macro_f1") -> np.ndarray:
        """All n_repeats * n_splits fold-level values (for statistical tests)."""
        return self.folds[metric].to_numpy()

    def summary(self) -> dict:
        rep = self.repetition_scores()
        fit = float(self.folds["fit_time"].sum())
        pred = float(self.folds["predict_time"].sum())
        return {
            "dataset": self.dataset,
            "model": self.model,
            "macro_f1_mean": rep["macro_f1"].mean(),
            "macro_f1_std": rep["macro_f1"].std(ddof=1),
            "micro_f1_mean": rep["micro_f1"].mean(),
            "micro_f1_std": rep["micro_f1"].std(ddof=1),
            "fit_time_s": fit,
            "predict_time_s": pred,
            "fit_predict_time_s": fit + pred,
            "wall_time_s": self.wall_time,
            "n_jobs": self.meta.get("n_jobs"),
        }

    def fingerprint(self) -> str:
        """Hash of all deterministic outputs (times and other metadata excluded)."""
        h = hashlib.sha256()
        h.update(np.ascontiguousarray(self.y_true).tobytes())
        h.update(np.ascontiguousarray(self.y_pred).tobytes())
        if self.scores is not None:
            h.update(np.ascontiguousarray(self.scores).tobytes())
        det_cols = ["repeat", "fold", "n_train", "n_test", "macro_f1", "micro_f1"]
        h.update(self.folds[det_cols].to_numpy().tobytes())
        return h.hexdigest()


def _positive_score(est: BaseEstimator, X: np.ndarray) -> np.ndarray:
    """Continuous score for classes_[1]: predict_proba if available, else decision_function
    (same order as StackingClassifier's stack_method='auto')."""
    if hasattr(est, "predict_proba"):
        return est.predict_proba(X)[:, 1]
    if hasattr(est, "decision_function"):
        return est.decision_function(X)
    raise TypeError(f"{type(est).__name__} provides no continuous score.")


def _run_fold(estimator, X, y, train, test, binary: bool) -> dict:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        est = clone(estimator)
        t0 = time.perf_counter()
        est.fit(X[train], y[train])
        t1 = time.perf_counter()
        y_pred = est.predict(X[test])
        score = _positive_score(est, X[test]) if binary else None
        t2 = time.perf_counter()
    return {
        "y_pred": y_pred,
        "score": score,
        "fit_time": t1 - t0,
        "predict_time": t2 - t1,
        "warnings": sorted({f"{w.category.__name__}: {w.message}" for w in caught}),
    }


def run_repeated_cv(
    estimator: BaseEstimator,
    X: np.ndarray,
    y: np.ndarray,
    *,
    seed: int,
    n_splits: int = 10,
    n_repeats: int = 10,
    n_jobs: int = 1,
    dataset: str = "",
    model: str = "",
) -> CVResult:
    """Evaluate ``estimator`` with RepeatedStratifiedKFold(n_splits, n_repeats, seed).

    Folds run in parallel with joblib (``n_jobs``); the estimator is cloned per fold,
    so all preprocessing inside it is fitted on the training part only. Keep the
    estimator's own ``n_jobs`` at its default (1) to avoid nested oversubscription;
    joblib's loky backend additionally caps BLAS/OpenMP threads in each worker.
    """
    X = np.asarray(X)
    y = np.asarray(y)
    binary = np.unique(y).size == 2
    splitter = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    splits = list(splitter.split(X, y))
    splits_hash = hashlib.sha256(b"".join(te.tobytes() for _, te in splits)).hexdigest()

    t0 = time.perf_counter()
    outs = Parallel(n_jobs=n_jobs)(
        delayed(_run_fold)(estimator, X, y, tr, te, binary) for tr, te in splits
    )
    wall = time.perf_counter() - t0

    n = len(y)
    y_pred = np.empty((n_repeats, n), dtype=y.dtype)
    scores = np.full((n_repeats, n), np.nan) if binary else None
    filled = np.zeros((n_repeats, n), dtype=int)
    rows, warn_msgs = [], set()
    for i, ((tr, te), out) in enumerate(zip(splits, outs)):
        r, k = divmod(i, n_splits)
        y_pred[r, te] = out["y_pred"]
        if binary:
            scores[r, te] = out["score"]
        filled[r, te] += 1
        warn_msgs.update(out["warnings"])
        rows.append({
            "repeat": r,
            "fold": k,
            "n_train": len(tr),
            "n_test": len(te),
            "macro_f1": f1_score(y[te], out["y_pred"], average="macro"),
            "micro_f1": f1_score(y[te], out["y_pred"], average="micro"),
            "fit_time": out["fit_time"],
            "predict_time": out["predict_time"],
            "n_warnings": len(out["warnings"]),
        })
    if not (filled == 1).all():  # each sample in exactly one test fold per repetition
        raise RuntimeError("CV splits do not partition the data in every repetition.")

    return CVResult(
        dataset=dataset,
        model=model,
        y_true=y,
        y_pred=y_pred,
        scores=scores,
        folds=pd.DataFrame(rows),
        wall_time=wall,
        meta={"seed": seed, "n_splits": n_splits, "n_repeats": n_repeats, "n_jobs": n_jobs,
              "splits_hash": splits_hash, "warnings": sorted(warn_msgs)},
    )


def summary_table(results: list[CVResult]) -> pd.DataFrame:
    return pd.DataFrame([r.summary() for r in results])
