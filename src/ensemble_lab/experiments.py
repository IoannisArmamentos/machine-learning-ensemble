"""Experiment drivers: one function per assignment question.

Each driver evaluates its models with the shared CV engine and caches every
(dataset, model) result. ``force=True`` recomputes everything from scratch.
Usage from a shell:  python -m ensemble_lab.experiments {q1,q2} [--force]
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, replace
from pathlib import Path

import pandas as pd
from scipy.stats import kendalltau, spearmanr
from sklearn.datasets import make_classification

from . import models, plotting, roc
from .cache import cache_key, cached, is_cached
from .config import PROJECT_ROOT, Config, load_config
from .data import REAL_DATASETS, load_dataset
from .evaluation import CVResult, run_repeated_cv, summary_table
from .stats import compare_best_vs_rest, fold_size_ratio

TABLES_DIR = PROJECT_ROOT / "results" / "tables"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"


def _evaluate_all(cfg: Config, experiment: str, jobs, force: bool) -> list[CVResult]:
    """Evaluate (dataset, model_name, estimator) jobs, using the cache where possible.
    Workers are warmed up once, and only if at least one job must be computed."""
    keyed = [(cache_key(experiment=experiment, dataset=ds.spec, model_name=name, model=est,
                        seed=cfg.seed, n_splits=cfg.n_splits, n_repeats=cfg.n_repeats),
              ds, name, est) for ds, name, est in jobs]
    if force or not all(is_cached(cfg.cache_dir, k) for k, *_ in keyed):
        _warm_up_workers(cfg.n_jobs)
    return [cached(cfg.cache_dir, key, lambda ds=ds, name=name, est=est: run_repeated_cv(
        est, ds.X, ds.y, seed=cfg.seed, n_splits=cfg.n_splits, n_repeats=cfg.n_repeats,
        n_jobs=cfg.n_jobs, dataset=ds.name, model=name), force=force)
        for key, ds, name, est in keyed]


def _config(config: Config | None, n_jobs: int | None) -> Config:
    cfg = config or load_config()
    return replace(cfg, n_jobs=n_jobs) if n_jobs is not None else cfg


def _warm_up_workers(n_jobs: int) -> None:
    """Run a throw-away CV on a tiny dataset before any timed run, so that worker
    start-up and the workers' first scikit-learn imports (~1 s) are not charged to
    the first real model. Affects timing only; nothing is stored."""
    X, y = make_classification(n_samples=60, n_features=4, random_state=0)
    run_repeated_cv(models.q1_models(0)["CART"], X, y, seed=0, n_splits=3, n_repeats=32,
                    n_jobs=n_jobs)


# --- Q1 -----------------------------------------------------------------------


def q1(config: Config | None = None, force: bool = False,
       n_jobs: int | None = None) -> dict[str, list[CVResult]]:
    """8 models x {wine, breast_cancer, digits8}. Returns {dataset: [CVResult, ...]}."""
    cfg = _config(config, n_jobs)
    out = {}
    for name in REAL_DATASETS:
        ds = load_dataset(name)
        jobs = [(ds, m, est) for m, est in models.q1_models(cfg.seed).items()]
        out[name] = _evaluate_all(cfg, "q1", jobs, force)
    return out


def q1_table(results: list[CVResult]) -> pd.DataFrame:
    """Numeric Q1 table for one dataset, with rankings by each metric."""
    t = summary_table(results).drop(columns=["dataset"])
    t["rank_macro"] = t["macro_f1_mean"].rank(ascending=False, method="min").astype(int)
    t["rank_micro"] = t["micro_f1_mean"].rank(ascending=False, method="min").astype(int)
    t["micro_minus_macro"] = t["micro_f1_mean"] - t["macro_f1_mean"]
    return t


def q1_formatted(table: pd.DataFrame, digits: int = 4) -> pd.DataFrame:
    """Report-style table: 'mean ± std' cells and times in seconds."""
    f = f"{{:.{digits}f}}"
    return pd.DataFrame({
        "Algorithm": table["model"],
        "macro-F1": [f"{f.format(m)} ± {f.format(s)}"
                     for m, s in zip(table["macro_f1_mean"], table["macro_f1_std"])],
        "micro-F1": [f"{f.format(m)} ± {f.format(s)}"
                     for m, s in zip(table["micro_f1_mean"], table["micro_f1_std"])],
        "fit time (s)": table["fit_time_s"].map("{:.2f}".format),
        "predict time (s)": table["predict_time_s"].map("{:.2f}".format),
        "fit+predict (s)": table["fit_predict_time_s"].map("{:.2f}".format),
        "wall-clock (s)": table["wall_time_s"].map("{:.2f}".format),
    })


def q1_significance(results: list[CVResult], alpha: float = 0.05) -> pd.DataFrame:
    """Best model (highest mean per-repetition macro-F1) vs the other 7, on the
    100 paired fold-level macro-F1 values; corrected t-test + Holm."""
    table = summary_table(results)
    best = table.loc[table["macro_f1_mean"].idxmax(), "model"]
    scores = {r.model: r.fold_scores("macro_f1") for r in results}
    ratio = fold_size_ratio(results[0].folds)
    return compare_best_vs_rest(scores, best, ratio, alpha)


def to_markdown(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def write_q1_tables(results: dict[str, list[CVResult]], out_dir: Path = TABLES_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, res in results.items():
        table = q1_table(res)
        sig = q1_significance(res)
        table.to_csv(out_dir / f"q1_{name}.csv", index=False)
        sig.to_csv(out_dir / f"q1_significance_{name}.csv", index=False)
        (out_dir / f"q1_{name}.md").write_text(to_markdown(q1_formatted(table)))
        sig_fmt = sig.assign(mean_diff=sig["mean_diff"].map("{:.4f}".format),
                             t=sig["t"].map("{:.3f}".format), p=sig["p"].map("{:.4g}".format),
                             p_holm=sig["p_holm"].map("{:.4g}".format))
        (out_dir / f"q1_significance_{name}.md").write_text(to_markdown(sig_fmt))


# --- Q2 -----------------------------------------------------------------------


@dataclass
class Q2Result:
    curves: list[roc.RocCurve]
    table: pd.DataFrame          # one row per model
    hull: pd.DataFrame           # ROC convex hull with cost-ratio ranges
    default_points: dict[str, tuple[float, float]]
    n_pos: int
    n_neg: int
    repeat: int


def score_kind(model_name: str, seed: int) -> str:
    """Which continuous score the engine stored (same rule as evaluation._positive_score)."""
    return "proba" if hasattr(models.q1_models(seed)[model_name], "predict_proba") else "decision"


def q2_analysis(results: list[CVResult], positive_label: int, seed: int,
                repeat: int = 0) -> Q2Result:
    """ROC analysis of stored Q1 out-of-fold scores of one CV repetition (no refitting)."""
    curves, rows, points = [], [], {}
    for r in results:
        y_pos, s = roc.orient(r.y_true, r.scores[repeat], positive_label, score_kind(r.model, seed))
        c = roc.roc(r.model, y_pos, s)
        if max(abs(c.auc - c.auc_trapezoid), abs(c.auc - c.auc_mann_whitney)) > 1e-9:
            raise RuntimeError(f"AUC verification failed for {r.model}")
        op = roc.operating_point(y_pos, (r.y_pred[repeat] == positive_label).astype(int))
        points[r.model] = (op["fpr"], op["tpr"])
        curves.append(c)
        rows.append({
            "model": r.model, "auc": c.auc, "auc_trapezoid": c.auc_trapezoid,
            "auc_mann_whitney": c.auc_mann_whitney,
            "n_distinct_scores": c.n_distinct_scores, "n_roc_points": len(c.fpr),
            "default_tpr": op["tpr"], "default_fpr": op["fpr"], "default_fn": op["fn"],
            "default_fp": op["fp"],
            "macro_f1_q1_mean": r.summary()["macro_f1_mean"],
            "macro_f1_repeat": r.repetition_scores().loc[repeat, "macro_f1"],
        })
    table = pd.DataFrame(rows)
    table["rank_auc"] = table["auc"].rank(ascending=False, method="min").astype(int)
    table["rank_macro_f1_q1"] = table["macro_f1_q1_mean"].rank(ascending=False,
                                                               method="min").astype(int)
    n_pos = int((results[0].y_true == positive_label).sum())
    n_neg = int(results[0].y_true.size - n_pos)
    hull = roc.cost_ratio_range(roc.convex_hull(curves), n_pos, n_neg)
    interior = hull[(hull["fpr"] > 0) | (hull["tpr"] > 0)]
    interior = interior[(interior["fpr"] < 1) | (interior["tpr"] < 1)]
    on_hull = {m.strip() for ms in interior["models"] for m in ms.split(",")}
    table["on_hull"] = table["model"].isin(on_hull)
    return Q2Result(curves, table, hull, points, n_pos, n_neg, repeat)


def q2(config: Config | None = None, force_q1: bool = False, n_jobs: int | None = None,
       repeat: int = 0) -> Q2Result:
    """Q2 on breast_cancer, malignant = positive, from repetition ``repeat`` of Q1.
    Q1 results come from the cache (computed only if the cache is empty or stale)."""
    cfg = _config(config, n_jobs)
    ds = load_dataset("breast_cancer")
    results = q1(cfg, force=force_q1)["breast_cancer"]
    return q2_analysis(results, ds.positive_label, cfg.seed, repeat)


def q2_rank_agreement(table: pd.DataFrame) -> dict:
    """Rank correlation between AUC and Q1 mean macro-F1 over the 8 models."""
    rho = spearmanr(table["auc"], table["macro_f1_q1_mean"])
    tau = kendalltau(table["auc"], table["macro_f1_q1_mean"])
    return {"spearman_rho": float(rho.statistic), "spearman_p": float(rho.pvalue),
            "kendall_tau": float(tau.statistic), "kendall_p": float(tau.pvalue)}


def q2_formatted(table: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "Algorithm": table["model"],
        "AUC": table["auc"].map("{:.4f}".format),
        "AUC rank": table["rank_auc"],
        "Q1 macro-F1": table["macro_f1_q1_mean"].map("{:.4f}".format),
        "macro-F1 rank": table["rank_macro_f1_q1"],
        "distinct scores": table["n_distinct_scores"],
        "default TPR": table["default_tpr"].map("{:.4f}".format),
        "default FPR": table["default_fpr"].map("{:.4f}".format),
        "FN": table["default_fn"],
        "FP": table["default_fp"],
        "on ROCCH": table["on_hull"].map({True: "yes", False: "no"}),
    })


def q2_hull_formatted(hull: pd.DataFrame) -> pd.DataFrame:
    def fmt(v):
        return "∞" if v == float("inf") else f"{v:.3g}"

    def rng(lo, hi):
        return f"[{fmt(lo)}, {fmt(hi)}]"
    return pd.DataFrame({
        "FPR": hull["fpr"].map("{:.4f}".format),
        "TPR": hull["tpr"].map("{:.4f}".format),
        "models": hull["models"],
        "threshold (oriented score)": [t if "," not in m else "—"
                                       for t, m in zip(hull["thresholds"], hull["models"])],
        "optimal for c(FN)/c(FP) in": [rng(a, b) for a, b in
                                       zip(hull["cost_ratio_min"], hull["cost_ratio_max"])],
    })


def write_q2_outputs(res: Q2Result, tables_dir: Path = TABLES_DIR,
                     figures_dir: Path = FIGURES_DIR):
    tables_dir.mkdir(parents=True, exist_ok=True)
    res.table.to_csv(tables_dir / "q2_auc_breast_cancer.csv", index=False)
    (tables_dir / "q2_auc_breast_cancer.md").write_text(to_markdown(q2_formatted(res.table)))
    res.hull.to_csv(tables_dir / "q2_roc_hull_breast_cancer.csv", index=False)
    (tables_dir / "q2_roc_hull_breast_cancer.md").write_text(
        to_markdown(q2_hull_formatted(res.hull)))
    fig = plotting.plot_roc(
        res.curves, res.default_points,
        title=f"breast_cancer — ROC, positive class = malignant "
              f"(out-of-fold scores, CV repetition {res.repeat})")
    plotting.save(fig, figures_dir / "q2_roc_breast_cancer.png")
    return fig


def fingerprints(results: dict[str, list[CVResult]]) -> dict[tuple[str, str], str]:
    """Deterministic fingerprint per (dataset, model); times excluded."""
    return {(r.dataset, r.model): r.fingerprint() for res in results.values() for r in res}


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args or args[0] not in ("q1", "q2"):
        sys.exit("usage: python -m ensemble_lab.experiments {q1,q2} [--force]")
    if args[0] == "q1":
        res = q1(force="--force" in args)
        write_q1_tables(res)
        for name, r in res.items():
            print(f"\n== {name} ==\n{q1_formatted(q1_table(r)).to_string(index=False)}")
    else:
        import matplotlib
        matplotlib.use("Agg")
        res = q2(force_q1="--force" in args)
        write_q2_outputs(res)
        print(q2_formatted(res.table).to_string(index=False))
        print(q2_hull_formatted(res.hull).to_string(index=False))
        print(q2_rank_agreement(res.table))
