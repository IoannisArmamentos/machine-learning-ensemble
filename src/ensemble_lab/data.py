"""Dataset loaders.

Original label encodings are preserved. ``Dataset.positive_label`` names the class
that ROC analysis (Q2) must treat as positive; orientation is applied there, not here.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.datasets import load_breast_cancer, load_digits, load_wine, make_classification

REAL_DATASETS = ("wine", "breast_cancer", "digits8")
CLASS_SEPS = (0.1, 0.3, 0.5, 0.7, 0.9)
SYNTHETIC_SEED_OFFSETS = (0, 30, 60, 90, 120)


@dataclass
class Dataset:
    name: str
    X: np.ndarray
    y: np.ndarray
    positive_label: int | None  # None for multiclass
    spec: dict = field(default_factory=dict)  # everything that defines the data (for cache keys)

    @property
    def class_counts(self) -> dict[int, int]:
        labels, counts = np.unique(self.y, return_counts=True)
        return {int(k): int(v) for k, v in zip(labels, counts)}


def load_dataset(name: str) -> Dataset:
    if name == "wine":
        d = load_wine()
        return Dataset("wine", d.data, d.target, None, {"name": "wine"})
    if name == "breast_cancer":
        d = load_breast_cancer()
        # sklearn encoding kept: 0 = malignant, 1 = benign. Malignant is positive for ROC.
        malignant = int(np.flatnonzero(d.target_names == "malignant")[0])
        return Dataset("breast_cancer", d.data, d.target, malignant, {"name": "breast_cancer"})
    if name == "digits8":
        d = load_digits()
        y = (d.target == 8).astype(int)  # 1 = digit 8 (positive), 0 = any other digit
        return Dataset("digits8", d.data, y, 1, {"name": "digits8", "positive_digit": 8})
    raise ValueError(f"Unknown dataset {name!r}; expected one of {REAL_DATASETS}.")


def make_synthetic(class_sep: float, random_state: int) -> Dataset:
    """Q6 synthetic problem; unspecified make_classification args stay at defaults."""
    params = dict(
        n_samples=500,
        n_features=20,
        n_informative=15,
        n_redundant=5,
        n_classes=2,
        n_clusters_per_class=5,
        class_sep=class_sep,
        random_state=random_state,
    )
    X, y = make_classification(**params)
    name = f"synthetic_sep{class_sep}_rs{random_state}"
    return Dataset(name, X, y, 1, {"name": "make_classification", **params})


def synthetic_seeds(seed: int) -> list[int]:
    return [seed + off for off in SYNTHETIC_SEED_OFFSETS]
