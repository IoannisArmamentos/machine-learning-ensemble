"""Figures. Colours are fixed per model so that all questions use the same palette."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

from .roc import RocCurve

MODEL_COLORS = {
    "CART": "tab:blue",
    "kNN": "tab:orange",
    "SVM": "tab:green",
    "Bagging": "tab:red",
    "RandomSubspace": "tab:purple",
    "RandomForest": "tab:brown",
    "AdaBoost": "tab:pink",
    "GradientBoosting": "tab:gray",
    "Stacking": "black",
}


def plot_roc(curves: list[RocCurve], default_points: dict[str, tuple[float, float]] | None = None,
             title: str = "", zoom: tuple[float, float, float, float] = (0.0, 0.15, 0.85, 1.0)):
    """All ROC curves on one set of axes, with an inset magnifying the top-left corner.
    ``default_points`` maps model -> (fpr, tpr) of its default hard predictions."""
    fig, ax = plt.subplots(figsize=(10, 6.5))
    inset = ax.inset_axes([0.42, 0.08, 0.55, 0.55])
    for c in curves:
        color = MODEL_COLORS.get(c.model)
        for a, lw in ((ax, 1.6), (inset, 1.4)):
            a.plot(c.fpr, c.tpr, color=color, lw=lw,
                   label=f"{c.model} (AUC = {c.auc:.4f})" if a is ax else None)
            if default_points and c.model in default_points:
                f, t = default_points[c.model]
                a.plot(f, t, "o", color=color, ms=5, mec="black", mew=0.5)
    for a in (ax, inset):
        a.plot([0, 1], [0, 1], ls=":", color="0.6", lw=1)
        a.grid(alpha=0.3)
    x0, x1, y0, y1 = zoom
    inset.set_xlim(x0, x1)
    inset.set_ylim(y0, y1)
    inset.tick_params(labelsize=8)
    ax.indicate_inset_zoom(inset, edgecolor="0.4")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    ax.set_xlabel("False positive rate (1 − specificity)")
    ax.set_ylabel("True positive rate (sensitivity)")
    ax.set_title(title)
    handles, labels = ax.get_legend_handles_labels()
    if default_points:
        handles.append(plt.Line2D([], [], ls="", marker="o", color="0.5", mec="black", mew=0.5))
        labels.append("default decision threshold")
    ax.legend(handles, labels, loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=9)
    fig.tight_layout()
    return fig


def plot_sweep(table, baselines: dict[str, float], title: str = "", show_std: bool = True,
               label_prefix: str = "Bagging +", xlabel: str = "Number of base estimators"):
    """macro-F1 vs ensemble size, one curve per base learner, and a dashed horizontal
    line (same colour) for each single base learner. ``table`` has columns
    base, n_estimators, macro_f1_mean, macro_f1_std (one dataset); the shaded band is
    ± one standard deviation over the repetitions."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, (base, g) in enumerate(table.groupby("base", sort=False)):
        g = g.sort_values("n_estimators")
        color = MODEL_COLORS.get(base)
        ax.plot(g["n_estimators"], g["macro_f1_mean"], "-o", ms=3.5, color=color, lw=1.6,
                label=f"{label_prefix} {base}")
        if show_std:
            ax.fill_between(g["n_estimators"], g["macro_f1_mean"] - g["macro_f1_std"],
                            g["macro_f1_mean"] + g["macro_f1_std"], color=color, alpha=0.12, lw=0)
        if base in baselines:
            # same dash pattern, shifted per base learner: coinciding baselines stay visible
            ax.axhline(baselines[base], ls=(4 * i, (4, 8)), lw=1.4, color=color,
                       label=f"single {base} (Q1)")
    ax.set_xticks(sorted(table["n_estimators"].unique()))
    ax.set_xlabel(xlabel)
    ax.set_ylabel("macro-F1 (mean over 10 repetitions)")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=9, handlelength=3.5)
    fig.tight_layout()
    return fig


def plot_bars(table, title: str = "", order=None):
    """Bar chart of mean macro-F1 with ± one standard deviation error bars, zero baseline.
    ``table`` has columns model, macro_f1_mean, macro_f1_std. Each bar is labelled with
    its value so that differences hidden by the zero-based axis can still be read."""
    t = table.set_index("model").loc[order] if order else table.set_index("model")
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    x = range(len(t))
    ax.bar(x, t["macro_f1_mean"], width=0.6, color=[MODEL_COLORS.get(m) for m in t.index],
           yerr=t["macro_f1_std"], capsize=5, error_kw={"elinewidth": 1.2, "ecolor": "0.2"},
           edgecolor="white", linewidth=2)
    for xi, (m, s) in zip(x, zip(t["macro_f1_mean"], t["macro_f1_std"])):
        ax.text(xi, m + s + 0.015, f"{m:.4f}\n± {s:.4f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(list(x), t.index)
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("macro-F1 (mean ± sd over 10 repetitions)")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return fig


def plot_lines(table, title: str = "", order=None, xlabel: str = "class_sep"):
    """Mean macro-F1 vs class_sep, one line per model. ``table`` has columns class_sep,
    model, macro_f1_mean and macro_f1_sd_datasets (one row per class_sep and model); the
    error bars are ± one standard deviation across the datasets sharing a class_sep."""
    fig, ax = plt.subplots(figsize=(8, 5))
    names = order or list(dict.fromkeys(table["model"]))
    for model in names:
        g = table[table["model"] == model].sort_values("class_sep")
        ax.errorbar(g["class_sep"], g["macro_f1_mean"], yerr=g["macro_f1_sd_datasets"],
                    fmt="-o", ms=4.5, lw=2.2 if model == "Stacking" else 1.6, capsize=3,
                    elinewidth=0.9, color=MODEL_COLORS.get(model), label=model)
    ax.set_xticks(sorted(table["class_sep"].unique()))
    ax.set_xlabel(xlabel)
    ax.set_ylabel("macro-F1 (mean over datasets; bars: ± sd across datasets)")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=9)
    fig.tight_layout()
    return fig


def save(fig, path: Path | str, dpi: int = 200) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", metadata={"Software": None})
