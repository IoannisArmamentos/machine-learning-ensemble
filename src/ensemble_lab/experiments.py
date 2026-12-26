"""Experiment drivers: one function per assignment question.

Each driver evaluates its models with the shared CV engine and caches every
(dataset, model) result. ``force=True`` recomputes everything from scratch.
Usage from a shell:  python -m ensemble_lab.experiments {q1,q2,q3,q4,q5,q6} [--force]
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr
from sklearn.datasets import make_classification

from . import models, plotting, roc
from .cache import cache_key, cached, is_cached
from .config import PROJECT_ROOT, Config, load_config
from .data import CLASS_SEPS, REAL_DATASETS, load_dataset, make_synthetic, synthetic_seeds
from .evaluation import CVResult, run_repeated_cv, summary_table
from .stats import compare_best_vs_rest, corrected_repeated_cv_ttest, fold_size_ratio, holm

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


# --- Q3 / Q4: ensemble-size sweeps ----------------------------------------------

SWEEP_BASES = ("CART", "kNN", "SVM")
SWEEP_SIZES = tuple(range(2, 21))
SWEEP_EXPERIMENTS = {"bagging": "q3", "random_subspace": "q4"}
SWEEP_LABELS = {"bagging": "Bagging", "random_subspace": "Random Subspace"}


def sweep_jobs(kind: str, seed: int, sizes=SWEEP_SIZES) -> list[tuple]:
    """(dataset, '<base>_n<size>', estimator) for every configuration of the sweep."""
    jobs = []
    for name in REAL_DATASETS:
        ds = load_dataset(name)
        jobs += [(ds, f"{base}_n{n}", models.sweep_model(kind, base, n, seed))
                 for base in SWEEP_BASES for n in sizes]
    return jobs


def sweep(kind: str, config: Config | None = None, force: bool = False,
          n_jobs: int | None = None, sizes=SWEEP_SIZES) -> dict[str, list[CVResult]]:
    """{bagging -> Q3, random_subspace -> Q4}: 3 datasets x 3 base learners x n = 2..20.
    Result model names are '<base>_n<size>'. All results are cached individually.
    ``sizes`` exists for fast tests; the assignment uses the default 2..20."""
    cfg = _config(config, n_jobs)
    jobs = sweep_jobs(kind, cfg.seed, sizes)
    flat = _evaluate_all(cfg, SWEEP_EXPERIMENTS[kind], jobs, force)
    out: dict[str, list[CVResult]] = {name: [] for name in REAL_DATASETS}
    for r in flat:
        out[r.dataset].append(r)
    return out


def q3(config: Config | None = None, force: bool = False,
       n_jobs: int | None = None) -> dict[str, list[CVResult]]:
    return sweep("bagging", config, force, n_jobs)


def q4(config: Config | None = None, force: bool = False,
       n_jobs: int | None = None) -> dict[str, list[CVResult]]:
    return sweep("random_subspace", config, force, n_jobs)


def sweep_table(results: dict[str, list[CVResult]]) -> pd.DataFrame:
    """Long table: one row per (dataset, base, n_estimators)."""
    rows = []
    for name, res in results.items():
        for r in res:
            base, n = r.model.rsplit("_n", 1)
            rows.append({"dataset": name, "base": base, "n_estimators": int(n),
                         **{k: v for k, v in r.summary().items() if k not in ("dataset", "model")}})
    return pd.DataFrame(rows)


def single_baselines(q1_results: dict[str, list[CVResult]]) -> pd.DataFrame:
    """Q1 macro/micro-F1 of the single base learners (the dashed lines)."""
    rows = [{"dataset": name, "base": r.model, **{k: r.summary()[k] for k in (
                "macro_f1_mean", "macro_f1_std", "micro_f1_mean", "micro_f1_std")}}
            for name, res in q1_results.items() for r in res if r.model in SWEEP_BASES]
    return pd.DataFrame(rows)


def sweep_summary(table: pd.DataFrame, baselines: pd.DataFrame) -> pd.DataFrame:
    """Per (dataset, base): single learner vs ensemble at n = 2, 10, 20, best n, and the
    number of sizes at which the ensemble beats the single learner."""
    rows = []
    base_idx = baselines.set_index(["dataset", "base"])
    for (name, base), g in table.groupby(["dataset", "base"], sort=False):
        g = g.set_index("n_estimators").sort_index()
        single = base_idx.loc[(name, base), "macro_f1_mean"]
        best_n = int(g["macro_f1_mean"].idxmax())
        odd, even = g.loc[g.index % 2 == 1, "macro_f1_mean"], g.loc[g.index % 2 == 0, "macro_f1_mean"]
        def at(n):
            return g["macro_f1_mean"].get(n, float("nan"))
        rows.append({
            "dataset": name, "base": base, "single_macro_f1": single,
            "n2": at(2), "n10": at(10), "n20": at(20),
            "best_n": best_n, "best_macro_f1": g.loc[best_n, "macro_f1_mean"],
            "gain_n20": at(20) - single,
            "gain_best": g.loc[best_n, "macro_f1_mean"] - single,
            "n_sizes": len(g),
            "sizes_above_single": int((g["macro_f1_mean"] > single).sum()),
            "mean_odd_minus_even": float(odd.mean() - even.mean()),
            "fit_predict_time_s_n20": g["fit_predict_time_s"].get(20, float("nan")),
        })
    return pd.DataFrame(rows)


def sweep_summary_formatted(summary: pd.DataFrame) -> pd.DataFrame:
    f4 = "{:.4f}".format
    return pd.DataFrame({
        "dataset": summary["dataset"], "base": summary["base"],
        "single (Q1)": summary["single_macro_f1"].map(f4),
        "n=2": summary["n2"].map(f4), "n=10": summary["n10"].map(f4),
        "n=20": summary["n20"].map(f4),
        "best n": summary["best_n"], "best": summary["best_macro_f1"].map(f4),
        "gain n=20": summary["gain_n20"].map("{:+.4f}".format),
        "sizes > single": [f"{a}/{b}" for a, b in zip(summary["sizes_above_single"],
                                                      summary["n_sizes"])],
        "odd − even": summary["mean_odd_minus_even"].map("{:+.4f}".format),
    })


def write_sweep_outputs(kind: str, results: dict[str, list[CVResult]],
                        q1_results: dict[str, list[CVResult]],
                        tables_dir: Path = TABLES_DIR, figures_dir: Path = FIGURES_DIR) -> dict:
    """CSV/Markdown tables and one PNG per dataset. Returns {dataset: figure}."""
    q = SWEEP_EXPERIMENTS[kind]
    tables_dir.mkdir(parents=True, exist_ok=True)
    table = sweep_table(results)
    baselines = single_baselines(q1_results)
    summary = sweep_summary(table, baselines)
    table.to_csv(tables_dir / f"{q}_{kind}_sweep.csv", index=False)
    baselines.to_csv(tables_dir / f"{q}_single_baselines.csv", index=False)
    summary.to_csv(tables_dir / f"{q}_summary.csv", index=False)
    (tables_dir / f"{q}_summary.md").write_text(to_markdown(sweep_summary_formatted(summary)))
    figs = {}
    for name in results:
        b = baselines[baselines["dataset"] == name].set_index("base")["macro_f1_mean"].to_dict()
        fig = plotting.plot_sweep(
            table[table["dataset"] == name], b, label_prefix=f"{SWEEP_LABELS[kind]} +",
            title=f"{name} — {SWEEP_LABELS[kind]}: macro-F1 vs number of base estimators")
        plotting.save(fig, figures_dir / f"{q}_{kind}_{name}.png")
        figs[name] = fig
    return figs


def sweep_comparison(bagging: dict[str, list[CVResult]],
                     subspace: dict[str, list[CVResult]]) -> pd.DataFrame:
    """Random Subspace minus Bagging macro-F1 for every (dataset, base, n)."""
    b = sweep_table(bagging).set_index(["dataset", "base", "n_estimators"])
    r = sweep_table(subspace).set_index(["dataset", "base", "n_estimators"])
    out = pd.DataFrame({"bagging_macro_f1": b["macro_f1_mean"],
                        "subspace_macro_f1": r["macro_f1_mean"]})
    out["subspace_minus_bagging"] = out["subspace_macro_f1"] - out["bagging_macro_f1"]
    out["bagging_fit_predict_s"] = b["fit_predict_time_s"]
    out["subspace_fit_predict_s"] = r["fit_predict_time_s"]
    return out.reset_index()


def sweep_comparison_summary(comparison: pd.DataFrame) -> pd.DataFrame:
    g = comparison.groupby(["dataset", "base"], sort=False)
    return pd.DataFrame({
        "mean_diff": g["subspace_minus_bagging"].mean(),
        "diff_n20": g.apply(lambda x: x.loc[x["n_estimators"] == 20,
                                            "subspace_minus_bagging"].iloc[0]),
        "sizes_subspace_better": g["subspace_minus_bagging"].apply(lambda x: int((x > 0).sum())),
        "n_sizes": g.size(),
        "time_ratio_n20": g.apply(lambda x: (x["subspace_fit_predict_s"] / x["bagging_fit_predict_s"])
                                  [x["n_estimators"] == 20].iloc[0]),
    }).reset_index()


def sweep_significance(subspace: dict[str, list[CVResult]], bagging: dict[str, list[CVResult]],
                       q1_results: dict[str, list[CVResult]], n: int = 20,
                       alpha: float = 0.05) -> pd.DataFrame:
    """Corrected repeated-CV t-tests on the 100 paired fold macro-F1 values at a fixed,
    pre-specified ensemble size ``n``: Random Subspace vs Bagging and Random Subspace vs
    the single base learner (Q1). Holm correction within each family of 9 tests."""
    rows = []
    for name in subspace:
        rs = {r.model: r for r in subspace[name]}
        bg = {r.model: r for r in bagging[name]}
        single = {r.model: r for r in q1_results[name]}
        for base in SWEEP_BASES:
            a = rs[f"{base}_n{n}"]
            ratio = fold_size_ratio(a.folds)
            for family, other in (("subspace_vs_bagging", bg[f"{base}_n{n}"]),
                                  ("subspace_vs_single", single[base])):
                if a.meta["splits_hash"] != other.meta["splits_hash"]:
                    raise RuntimeError("comparison requires identical CV splits")
                t, p = corrected_repeated_cv_ttest(a.fold_scores(), other.fold_scores(), ratio)
                rows.append({"family": family, "dataset": name, "base": base, "n": n,
                             "mean_diff": float(np.mean(a.fold_scores() - other.fold_scores())),
                             "t": t, "p": p})
    df = pd.DataFrame(rows)
    df["p_holm"] = df.groupby("family")["p"].transform(lambda p: holm(p.to_numpy()))
    df["significant"] = df["p_holm"] < alpha
    return df


def write_sweep_comparison(subspace, bagging, q1_results, tables_dir: Path = TABLES_DIR):
    tables_dir.mkdir(parents=True, exist_ok=True)
    comparison = sweep_comparison(bagging, subspace)
    summary = sweep_comparison_summary(comparison)
    sig = sweep_significance(subspace, bagging, q1_results)
    comparison.to_csv(tables_dir / "q4_vs_q3_by_size.csv", index=False)
    summary.to_csv(tables_dir / "q4_vs_q3_summary.csv", index=False)
    sig.to_csv(tables_dir / "q4_significance_n20.csv", index=False)
    (tables_dir / "q4_vs_q3_summary.md").write_text(to_markdown(summary.assign(
        mean_diff=summary["mean_diff"].map("{:+.4f}".format),
        diff_n20=summary["diff_n20"].map("{:+.4f}".format),
        time_ratio_n20=summary["time_ratio_n20"].map("{:.2f}".format))))
    (tables_dir / "q4_significance_n20.md").write_text(to_markdown(sig.assign(
        mean_diff=sig["mean_diff"].map("{:+.4f}".format), t=sig["t"].map("{:.3f}".format),
        p=sig["p"].map("{:.3g}".format), p_holm=sig["p_holm"].map("{:.3g}".format))))
    return comparison, summary, sig


# --- Q5: stacking ----------------------------------------------------------------

Q5_BASES = ("CART", "kNN", "SVM", "RandomForest")
Q5_ORDER = Q5_BASES + ("Stacking",)


def q5(config: Config | None = None, force: bool = False,
       n_jobs: int | None = None) -> dict[str, list[CVResult]]:
    """Stacking on {wine, breast_cancer, digits8} (300 outer fits). The four base learners
    are taken from Q1 (identical configurations, cached); ``force`` recomputes only the
    stacking results. Returns {dataset: [CART, kNN, SVM, RandomForest, Stacking]}."""
    cfg = _config(config, n_jobs)
    jobs = [(load_dataset(name), "Stacking", models.stacking(cfg.seed)) for name in REAL_DATASETS]
    stacked = _evaluate_all(cfg, "q5", jobs, force)
    base = q1(cfg)
    return {name: [r for r in base[name] if r.model in Q5_BASES] + [st]
            for name, st in zip(REAL_DATASETS, stacked)}


def stack_methods(seed: int) -> pd.DataFrame:
    """Prediction method that stack_method='auto' resolves to for each base learner
    (first available of predict_proba, decision_function, predict), and the number of
    meta-features it contributes per dataset. Determined without fitting; a test checks
    it against the fitted StackingClassifier.stack_method_."""
    st = models.stacking(seed)
    rows = []
    for name, est in st.estimators:
        method = next(m for m in ("predict_proba", "decision_function", "predict")
                      if hasattr(est, m))
        row = {"base": name, "method": method}
        for ds_name in REAL_DATASETS:
            k = len(np.unique(load_dataset(ds_name).y))
            row[f"meta_features_{ds_name}"] = 1 if (k == 2 or method == "predict") else k
        rows.append(row)
    return pd.DataFrame(rows)


def meta_feature_influence(seed: int) -> pd.DataFrame:
    """DIAGNOSTIC ONLY (not part of the evaluation): fit the stacking model once on each
    full dataset and report, per base learner, the meta-learner's mean |coefficient|, the
    standard deviation of that base learner's inner out-of-fold meta-features, and their
    product as a rough measure of influence. Used to interpret the Q5 results."""
    from sklearn.base import clone
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    rows = []
    for name in REAL_DATASETS:
        ds = load_dataset(name)
        st = models.stacking(seed).fit(ds.X, ds.y)
        coef = st.final_estimator_.coef_
        start = 0
        for (base, est), method in zip(st.estimators, st.stack_method_):
            z = cross_val_predict(clone(est), ds.X, ds.y, cv=StratifiedKFold(5), method=method)
            z = z[:, 1:] if (method == "predict_proba" and z.shape[1] == 2) else z.reshape(len(ds.y), -1)
            cols = slice(start, start + z.shape[1])
            start += z.shape[1]
            mean_abs = float(np.abs(coef[:, cols]).mean())
            rows.append({"dataset": name, "base": base, "method": method,
                         "n_meta_features": z.shape[1], "mean_abs_coef": mean_abs,
                         "meta_feature_sd": float(z.std()),
                         "influence": mean_abs * float(z.std())})
    return pd.DataFrame(rows)


def q5_table(results: list[CVResult]) -> pd.DataFrame:
    t = summary_table(results).drop(columns=["dataset"])
    t["rank_macro"] = t["macro_f1_mean"].rank(ascending=False, method="min").astype(int)
    return t


def q5_significance(results: list[CVResult], alpha: float = 0.05) -> pd.DataFrame:
    """Stacking vs each of the four base learners on the 100 paired fold macro-F1 values
    (corrected repeated-CV t-test, Holm over the 4 comparisons). ``is_best_base`` marks
    the base learner with the highest mean macro-F1 (chosen post hoc)."""
    by = {r.model: r for r in results}
    st = by["Stacking"]
    scores = {m: by[m].fold_scores() for m in Q5_ORDER}
    for m in Q5_BASES:
        if by[m].meta["splits_hash"] != st.meta["splits_hash"]:
            raise RuntimeError("comparison requires identical CV splits")
    df = compare_best_vs_rest(scores, "Stacking", fold_size_ratio(st.folds), alpha)
    means = {m: by[m].summary()["macro_f1_mean"] for m in Q5_BASES}
    best = max(means, key=means.get)
    df = df.rename(columns={"best": "model", "mean_diff": "mean_diff_stacking_minus_other"})
    df["model"] = "Stacking"
    df["is_best_base"] = df["other"] == best
    return df


def write_q5_outputs(results: dict[str, list[CVResult]], seed: int,
                     tables_dir: Path = TABLES_DIR, figures_dir: Path = FIGURES_DIR) -> dict:
    tables_dir.mkdir(parents=True, exist_ok=True)
    tables, sigs, figs = [], [], {}
    for name, res in results.items():
        t = q5_table(res).assign(dataset=name)
        tables.append(t)
        sigs.append(q5_significance(res).assign(dataset=name))
        fig = plotting.plot_bars(t, title=f"{name} — Stacking vs its base learners",
                                 order=list(Q5_ORDER))
        plotting.save(fig, figures_dir / f"q5_stacking_{name}.png")
        figs[name] = fig
    table = pd.concat(tables, ignore_index=True)
    table = table[["dataset"] + [c for c in table.columns if c != "dataset"]]
    sig = pd.concat(sigs, ignore_index=True)
    sig = sig[["dataset"] + [c for c in sig.columns if c != "dataset"]]
    methods = stack_methods(seed)
    table.to_csv(tables_dir / "q5_stacking_results.csv", index=False)
    sig.to_csv(tables_dir / "q5_significance.csv", index=False)
    methods.to_csv(tables_dir / "q5_stack_methods.csv", index=False)
    fmt = pd.concat([q1_formatted(t.drop(columns=["rank_macro"])).assign(
        dataset=t["dataset"].iloc[0]) for t in tables], ignore_index=True)
    (tables_dir / "q5_stacking_results.md").write_text(
        to_markdown(fmt[["dataset"] + [c for c in fmt.columns if c != "dataset"]]))
    (tables_dir / "q5_significance.md").write_text(to_markdown(sig.assign(
        mean_diff_stacking_minus_other=sig["mean_diff_stacking_minus_other"].map("{:+.4f}".format),
        t=sig["t"].map("{:.3f}".format), p=sig["p"].map("{:.3g}".format),
        p_holm=sig["p_holm"].map("{:.3g}".format))))
    (tables_dir / "q5_stack_methods.md").write_text(to_markdown(methods))
    return figs


# --- Q6: stacking on synthetic data ------------------------------------------------


def synthetic_jobs(seed: int, class_seps=CLASS_SEPS) -> list[tuple]:
    """(dataset, model_name, estimator) for the Q5 stacking model and its four base
    learners on every synthetic dataset: len(class_seps) x 5 generator seeds x 5 models."""
    jobs = []
    for sep in class_seps:
        for rs in synthetic_seeds(seed):
            ds = make_synthetic(sep, rs)
            jobs += [(ds, name, est) for name, est in models.q5_models(seed).items()]
    return jobs


def q6(config: Config | None = None, force: bool = False, n_jobs: int | None = None,
       class_seps=CLASS_SEPS) -> dict[tuple[float, int], list[CVResult]]:
    """Stacking and its base learners on 25 make_classification datasets (5 class_sep
    values x 5 generator seeds); CV and model seed = config seed. Returns
    {(class_sep, generator_seed): [CART, kNN, SVM, RandomForest, Stacking]}.
    ``class_seps`` exists for fast tests; the assignment uses the default five values."""
    cfg = _config(config, n_jobs)
    jobs = synthetic_jobs(cfg.seed, class_seps)
    flat = _evaluate_all(cfg, "q6", jobs, force)
    out: dict[tuple[float, int], list[CVResult]] = {}
    for (ds, _, _), r in zip(jobs, flat):
        out.setdefault((ds.spec["class_sep"], ds.spec["random_state"]), []).append(r)
    return out


def q6_table(results: dict[tuple[float, int], list[CVResult]]) -> pd.DataFrame:
    """Long table: one row per (class_sep, generator seed, model), with the model's
    macro-F1 rank within its dataset."""
    parts = []
    for (sep, rs), res in results.items():
        t = summary_table(res)
        t.insert(0, "class_sep", sep)
        t.insert(1, "random_state", rs)
        t["rank_macro"] = t["macro_f1_mean"].rank(ascending=False, method="min").astype(int)
        parts.append(t)
    return pd.concat(parts, ignore_index=True)


def q6_by_class_sep(table: pd.DataFrame) -> pd.DataFrame:
    """Per (class_sep, model): mean over the datasets of each dataset's mean macro-F1 (the
    plotted value), its standard deviation / range across the datasets, the mean
    within-dataset sd over repetitions, and rank statistics."""
    g = table.groupby(["class_sep", "model"], sort=False)
    return pd.DataFrame({
        "macro_f1_mean": g["macro_f1_mean"].mean(),
        "macro_f1_sd_datasets": g["macro_f1_mean"].std(ddof=1),
        "macro_f1_min": g["macro_f1_mean"].min(),
        "macro_f1_max": g["macro_f1_mean"].max(),
        "macro_f1_sd_repetitions_mean": g["macro_f1_std"].mean(),
        "micro_f1_mean": g["micro_f1_mean"].mean(),
        "mean_rank": g["rank_macro"].mean(),
        "datasets_ranked_first": g["rank_macro"].apply(lambda r: int((r == 1).sum())),
        "n_datasets": g.size(),
        "fit_predict_time_s": g["fit_predict_time_s"].sum(),
    }).reset_index()


def q6_formatted(by_sep: pd.DataFrame) -> pd.DataFrame:
    """Report-style table: one row per class_sep, 'mean ± sd across datasets' per model."""
    rows = []
    for sep, g in by_sep.groupby("class_sep", sort=False):
        g = g.set_index("model")
        row = {"class_sep": sep}
        for m in Q5_ORDER:
            row[m] = f"{g.loc[m, 'macro_f1_mean']:.4f} ± {g.loc[m, 'macro_f1_sd_datasets']:.4f}"
        best = g.loc[list(Q5_BASES), "macro_f1_mean"].idxmax()
        diff = g.loc["Stacking", "macro_f1_mean"] - g.loc[best, "macro_f1_mean"]
        row["Stacking − best base"] = f"{diff:+.4f} ({best})"
        row["Stacking ranked 1st"] = (f"{g.loc['Stacking', 'datasets_ranked_first']}"
                                      f"/{g.loc['Stacking', 'n_datasets']}")
        rows.append(row)
    return pd.DataFrame(rows)


def q6_significance(results: dict[tuple[float, int], list[CVResult]],
                    alpha: float = 0.05) -> pd.DataFrame:
    """Per dataset: Stacking vs each base learner (as in Q5: corrected repeated-CV t-test
    on the 100 paired fold macro-F1 values, Holm over the 4 comparisons of that dataset)."""
    parts = []
    for (sep, rs), res in results.items():
        s = q5_significance(res, alpha)
        s.insert(0, "class_sep", sep)
        s.insert(1, "random_state", rs)
        parts.append(s)
    return pd.concat(parts, ignore_index=True)


def q6_significance_summary(sig: pd.DataFrame) -> pd.DataFrame:
    """Per (class_sep, base learner): mean Stacking − base difference over the datasets and
    the number of datasets on which Stacking is significantly better / worse. The extra
    row 'best base (per dataset)' compares Stacking with each dataset's own best base."""
    d = "mean_diff_stacking_minus_other"
    best = sig[sig["is_best_base"]].assign(other="best base (per dataset)")
    both = pd.concat([sig, best], ignore_index=True)
    both = both.assign(better=both["significant"] & (both[d] > 0),
                       worse=both["significant"] & (both[d] < 0))
    g = both.groupby(["class_sep", "other"], sort=False)
    out = pd.DataFrame({
        "mean_diff": g[d].mean(), "min_diff": g[d].min(), "max_diff": g[d].max(),
        "stacking_sig_better": g["better"].sum(), "stacking_sig_worse": g["worse"].sum(),
        "n_datasets": g.size(),
    }).reset_index()
    return out.sort_values("class_sep", kind="stable", ignore_index=True)


def write_q6_outputs(results: dict[tuple[float, int], list[CVResult]],
                     tables_dir: Path = TABLES_DIR, figures_dir: Path = FIGURES_DIR):
    tables_dir.mkdir(parents=True, exist_ok=True)
    table = q6_table(results)
    by_sep = q6_by_class_sep(table)
    sig = q6_significance(results)
    summ = q6_significance_summary(sig)
    table.to_csv(tables_dir / "q6_results.csv", index=False)
    by_sep.to_csv(tables_dir / "q6_by_class_sep.csv", index=False)
    sig.to_csv(tables_dir / "q6_significance.csv", index=False)
    summ.to_csv(tables_dir / "q6_significance_summary.csv", index=False)
    (tables_dir / "q6_by_class_sep.md").write_text(to_markdown(q6_formatted(by_sep)))
    (tables_dir / "q6_significance_summary.md").write_text(to_markdown(summ.assign(**{
        c: summ[c].map("{:+.4f}".format) for c in ("mean_diff", "min_diff", "max_diff")})))
    n = int(by_sep["n_datasets"].iloc[0])
    fig = plotting.plot_lines(
        by_sep, order=list(Q5_ORDER),
        title=f"Synthetic data — macro-F1 vs class_sep (mean over {n} datasets per class_sep)")
    plotting.save(fig, figures_dir / "q6_synthetic_class_sep.png")
    return fig


def fingerprints(results: dict) -> dict[tuple[str, str], str]:
    """Deterministic fingerprint per (dataset, model); times excluded."""
    return {(r.dataset, r.model): r.fingerprint() for res in results.values() for r in res}


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args or args[0] not in ("q1", "q2", "q3", "q4", "q5", "q6"):
        sys.exit("usage: python -m ensemble_lab.experiments {q1,q2,q3,q4,q5,q6} [--force]")
    if args[0] == "q1":
        res = q1(force="--force" in args)
        write_q1_tables(res)
        for name, r in res.items():
            print(f"\n== {name} ==\n{q1_formatted(q1_table(r)).to_string(index=False)}")
    elif args[0] == "q6":
        import matplotlib
        matplotlib.use("Agg")
        res = q6(force="--force" in args)
        write_q6_outputs(res)
        with pd.option_context("display.width", 250):
            print(q6_formatted(q6_by_class_sep(q6_table(res))).to_string(index=False))
            print(q6_significance_summary(q6_significance(res)).to_string(index=False))
        warn = {r.dataset: r.meta["warnings"] for rs in res.values() for r in rs
                if r.meta["warnings"]}
        print("warnings:", warn or "none")
    elif args[0] == "q5":
        import matplotlib
        matplotlib.use("Agg")
        res = q5(force="--force" in args)
        write_q5_outputs(res, load_config().seed)
        for name, r in res.items():
            print(f"\n== {name} ==\n{q1_formatted(q5_table(r)).to_string(index=False)}")
            print("warnings:", r[-1].meta["warnings"] or "none")
        print(stack_methods(load_config().seed).to_string(index=False))
    elif args[0] == "q4":
        import matplotlib
        matplotlib.use("Agg")
        res = q4(force="--force" in args)
        write_sweep_outputs("random_subspace", res, q1())
        _, summ, sig = write_sweep_comparison(res, q3(), q1())
        print(sweep_summary_formatted(sweep_summary(sweep_table(res), single_baselines(q1())))
              .to_string(index=False))
        print(summ.to_string(index=False))
        print(sig.to_string(index=False))
    elif args[0] == "q3":
        import matplotlib
        matplotlib.use("Agg")
        res = q3(force="--force" in args)
        write_sweep_outputs("bagging", res, q1())
        print(sweep_summary_formatted(sweep_summary(sweep_table(res), single_baselines(q1())))
              .to_string(index=False))
    else:
        import matplotlib
        matplotlib.use("Agg")
        res = q2(force_q1="--force" in args)
        write_q2_outputs(res)
        print(q2_formatted(res.table).to_string(index=False))
        print(q2_hull_formatted(res.hull).to_string(index=False))
        print(q2_rank_agreement(res.table))
