"""Statistical comparison of models evaluated on the same repeated-CV splits.

Corrected repeated k-fold CV paired t-test (Nadeau & Bengio, 2003; Bouckaert & Frank, 2004):

    t = mean(d) / sqrt((1/n + n_test/n_train) * var(d)),   df = n - 1,  n = k * r

where d are the paired per-fold score differences. The n_test/n_train term inflates the
variance to account for the overlap of training sets between folds/repetitions, which
makes the ordinary paired t-test anti-conservative. Holm's step-down procedure controls
the family-wise error over the (best vs. other) comparisons.

Limitation: the "best" model is chosen from the same results that are then tested,
so the comparisons are post-hoc; p-values are therefore somewhat optimistic.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def corrected_repeated_cv_ttest(a, b, test_train_ratio: float) -> tuple[float, float]:
    """Two-sided corrected paired t-test. Returns (t, p)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("a and b must be 1-D arrays of equal length (paired folds).")
    d = a - b
    n = d.size
    mean, var = d.mean(), d.var(ddof=1)
    if var == 0.0:
        return (0.0, 1.0) if mean == 0.0 else (float(np.sign(mean) * np.inf), 0.0)
    t = mean / np.sqrt((1.0 / n + test_train_ratio) * var)
    p = 2.0 * stats.t.sf(abs(t), df=n - 1)
    return float(t), float(p)


def holm(pvalues) -> np.ndarray:
    """Holm step-down adjusted p-values (same order as input)."""
    p = np.asarray(pvalues, float)
    m = p.size
    order = np.argsort(p, kind="stable")
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def compare_best_vs_rest(
    fold_scores: dict[str, np.ndarray],
    best: str,
    test_train_ratio: float,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Test ``best`` against every other model on paired fold scores, Holm-adjusted."""
    others = [m for m in fold_scores if m != best]
    rows = []
    for m in others:
        t, p = corrected_repeated_cv_ttest(fold_scores[best], fold_scores[m], test_train_ratio)
        rows.append({"best": best, "other": m,
                     "mean_diff": float(np.mean(fold_scores[best] - fold_scores[m])),
                     "t": t, "p": p})
    df = pd.DataFrame(rows)
    df["p_holm"] = holm(df["p"].to_numpy())
    df["significant"] = df["p_holm"] < alpha
    return df


def fold_size_ratio(folds: pd.DataFrame) -> float:
    """Mean n_test / n_train over the folds of a CV run."""
    return float((folds["n_test"] / folds["n_train"]).mean())
