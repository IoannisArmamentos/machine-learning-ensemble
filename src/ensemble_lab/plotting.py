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


def save(fig, path: Path | str, dpi: int = 200) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", metadata={"Software": None})
