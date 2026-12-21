"""Experiment drivers: one function per assignment question.

Each driver evaluates its models with the shared CV engine and caches every
(dataset, model) result. ``force=True`` recomputes everything from scratch.
Usage from a shell:  python -m ensemble_lab.experiments q1 [--force]
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd
from sklearn.datasets import make_classification

from . import models
from .cache import cache_key, cached
from .config import PROJECT_ROOT, Config, load_config
from .data import REAL_DATASETS, load_dataset
from .evaluation import CVResult, run_repeated_cv, summary_table
from .stats import compare_best_vs_rest, fold_size_ratio

TABLES_DIR = PROJECT_ROOT / "results" / "tables"


def _evaluate(cfg: Config, experiment: str, ds, model_name: str, est, force: bool) -> CVResult:
    key = cache_key(experiment=experiment, dataset=ds.spec, model_name=model_name, model=est,
                    seed=cfg.seed, n_splits=cfg.n_splits, n_repeats=cfg.n_repeats)
    return cached(cfg.cache_dir, key, lambda: run_repeated_cv(
        est, ds.X, ds.y, seed=cfg.seed, n_splits=cfg.n_splits, n_repeats=cfg.n_repeats,
        n_jobs=cfg.n_jobs, dataset=ds.name, model=model_name), force=force)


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
    _warm_up_workers(cfg.n_jobs)
    out = {}
    for name in REAL_DATASETS:
        ds = load_dataset(name)
        out[name] = [_evaluate(cfg, "q1", ds, m, est, force)
                     for m, est in models.q1_models(cfg.seed).items()]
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


def fingerprints(results: dict[str, list[CVResult]]) -> dict[tuple[str, str], str]:
    """Deterministic fingerprint per (dataset, model); times excluded."""
    return {(r.dataset, r.model): r.fingerprint() for res in results.values() for r in res}


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args or args[0] != "q1":
        sys.exit("usage: python -m ensemble_lab.experiments q1 [--force]")
    res = q1(force="--force" in args)
    write_q1_tables(res)
    for name, r in res.items():
        print(f"\n== {name} ==\n{q1_formatted(q1_table(r)).to_string(index=False)}")
