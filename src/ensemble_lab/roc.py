"""ROC analysis helpers (Fawcett, 2006).

The CV engine stores a continuous score for ``classes_[1]``. For ROC analysis the
labels AND the scores are oriented towards the chosen positive class:

* if the positive class is ``classes_[1]`` nothing changes;
* otherwise ``y_pos = (y == positive)`` and the score is reversed
  (``1 - p`` for probabilities, ``-d`` for decision functions).

Reversing both labels and scores preserves the AUC; reversing only one gives 1 - AUC.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.metrics import auc, roc_auc_score, roc_curve


def orient(y: np.ndarray, score: np.ndarray, positive_label, score_kind: str):
    """Return (y_pos in {0,1}, score_pos) with larger score = more likely positive.

    ``score`` refers to the larger of the two labels (sklearn's ``classes_[1]``);
    ``score_kind`` is "proba" (in [0, 1]) or "decision" (unbounded)."""
    classes = np.unique(y)
    if classes.size != 2 or positive_label not in classes:
        raise ValueError(f"binary labels containing {positive_label!r} required, got {classes}")
    if score_kind not in ("proba", "decision"):
        raise ValueError(f"unknown score_kind {score_kind!r}")
    y_pos = (y == positive_label).astype(int)
    if positive_label == classes[1]:
        return y_pos, score
    return y_pos, (1.0 - score) if score_kind == "proba" else -score


def auc_mann_whitney(y_pos: np.ndarray, score: np.ndarray) -> float:
    """AUC as the normalized Mann-Whitney U statistic (ties count 1/2), computed
    independently of scikit-learn's ROC code."""
    pos, neg = score[y_pos == 1], score[y_pos == 0]
    u = mannwhitneyu(pos, neg, alternative="two-sided").statistic  # U of the first sample
    return float(u / (pos.size * neg.size))


@dataclass
class RocCurve:
    model: str
    fpr: np.ndarray
    tpr: np.ndarray
    thresholds: np.ndarray
    auc: float                 # roc_auc_score
    auc_trapezoid: float       # area under the roc_curve points
    auc_mann_whitney: float    # rank statistic
    n_distinct_scores: int


def roc(model: str, y_pos: np.ndarray, score: np.ndarray) -> RocCurve:
    fpr, tpr, thr = roc_curve(y_pos, score, drop_intermediate=False)
    return RocCurve(
        model=model, fpr=fpr, tpr=tpr, thresholds=thr,
        auc=float(roc_auc_score(y_pos, score)),
        auc_trapezoid=float(auc(fpr, tpr)),
        auc_mann_whitney=auc_mann_whitney(y_pos, score),
        n_distinct_scores=int(np.unique(score).size),
    )


def operating_point(y_pos: np.ndarray, y_pred_pos: np.ndarray) -> dict:
    """TPR/FPR and error counts of hard predictions (1 = positive)."""
    tp = int(((y_pred_pos == 1) & (y_pos == 1)).sum())
    fn = int(((y_pred_pos == 0) & (y_pos == 1)).sum())
    fp = int(((y_pred_pos == 1) & (y_pos == 0)).sum())
    tn = int(((y_pred_pos == 0) & (y_pos == 0)).sum())
    return {"tpr": tp / (tp + fn), "fpr": fp / (fp + tn), "tp": tp, "fn": fn, "fp": fp, "tn": tn}


def convex_hull(curves: list[RocCurve]) -> pd.DataFrame:
    """ROC convex hull (ROCCH) of the points of all curves.

    Each vertex lists the model(s) and threshold(s) that realise it and the range of
    iso-performance slopes m for which it is optimal (Fawcett 2006, Sec. 6):
    vertex i is optimal for slope_right <= m <= slope_left.
    """
    pts = {}
    for c in curves:
        for f, t, th in zip(c.fpr, c.tpr, c.thresholds):
            pts.setdefault((float(f), float(t)), []).append((c.model, float(th)))
    xy = sorted(pts)  # by fpr, then tpr

    hull: list[tuple[float, float]] = []  # upper hull, monotone chain
    for p in xy:
        while len(hull) >= 2:
            (x1, y1), (x2, y2) = hull[-2], hull[-1]
            if (x2 - x1) * (p[1] - y1) - (y2 - y1) * (p[0] - x1) >= 0:  # not a right turn
                hull.pop()
            else:
                break
        hull.append(p)
    rows = []
    for i, (f, t) in enumerate(hull):
        left = np.inf if i == 0 else _slope(hull[i - 1], (f, t))
        right = 0.0 if i == len(hull) - 1 else _slope((f, t), hull[i + 1])
        rows.append({
            "fpr": f, "tpr": t,
            "models": ", ".join(sorted({m for m, _ in pts[(f, t)]})),
            "thresholds": "; ".join(f"{m}: {th:.4g}" for m, th in pts[(f, t)]),
            "slope_left": left, "slope_right": right,
        })
    return pd.DataFrame(rows)


def _slope(a, b) -> float:
    dx = b[0] - a[0]
    return np.inf if dx == 0 else (b[1] - a[1]) / dx


def cost_ratio_range(hull: pd.DataFrame, n_pos: int, n_neg: int) -> pd.DataFrame:
    """Translate the slope range of each hull vertex into the range of the cost ratio
    c(FN)/c(FP) for which the vertex is optimal:  m = c(FP) * N / (c(FN) * P)
    =>  c(FN)/c(FP) = N / (P * m).  No particular cost ratio is assumed."""
    k = n_neg / n_pos
    with np.errstate(divide="ignore"):
        lo = np.where(np.isinf(hull["slope_left"]), 0.0, k / hull["slope_left"])
        hi = np.where(hull["slope_right"] == 0, np.inf, k / hull["slope_right"])
    return hull.assign(cost_ratio_min=lo, cost_ratio_max=hi)
