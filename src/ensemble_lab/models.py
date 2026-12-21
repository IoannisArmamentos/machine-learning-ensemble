"""Model factories. Every returned estimator standardizes its own training data.

Hyper-parameters follow the assignment PDF; everything else is a scikit-learn default.
Parameters the PDF states explicitly are set explicitly even when they equal the
current default (e.g. Bagging ``max_samples=1.0``, Stacking ``cv=5``), so the
configuration does not silently change with scikit-learn defaults.
"""

from __future__ import annotations

from collections.abc import Callable

from sklearn.base import BaseEstimator
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

N_ENSEMBLE = 100

# --- base learners (unscaled) -------------------------------------------------


def cart(seed: int) -> DecisionTreeClassifier:
    return DecisionTreeClassifier(criterion="gini", random_state=seed)


def knn(seed: int | None = None) -> KNeighborsClassifier:  # deterministic, no random_state
    return KNeighborsClassifier(n_neighbors=1)


def svm(seed: int) -> SVC:
    # random_state only affects probability estimates (not used); set for completeness.
    return SVC(kernel="linear", C=1.0, random_state=seed)


def random_forest(seed: int) -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=N_ENSEMBLE, random_state=seed)


BASE_LEARNERS: dict[str, Callable[[int], BaseEstimator]] = {"CART": cart, "kNN": knn, "SVM": svm}

# --- ensembles (unscaled) -----------------------------------------------------


def bagging(base: BaseEstimator, n_estimators: int, seed: int) -> BaggingClassifier:
    """Footnote 1."""
    return BaggingClassifier(
        estimator=base, n_estimators=n_estimators, max_samples=1.0, max_features=1.0,
        bootstrap=True, bootstrap_features=False, random_state=seed,
    )


def random_subspace(base: BaseEstimator, n_estimators: int, seed: int) -> BaggingClassifier:
    """Footnote 2."""
    return BaggingClassifier(
        estimator=base, n_estimators=n_estimators, max_samples=1.0, max_features=0.5,
        bootstrap=False, bootstrap_features=False, random_state=seed,
    )


def adaboost(seed: int) -> AdaBoostClassifier:
    return AdaBoostClassifier(n_estimators=N_ENSEMBLE, random_state=seed)


def gradient_boosting(seed: int) -> GradientBoostingClassifier:
    return GradientBoostingClassifier(n_estimators=N_ENSEMBLE, random_state=seed)


# --- pipelines ----------------------------------------------------------------


def scaled(model: BaseEstimator) -> Pipeline:
    """StandardScaler fitted on whatever data the pipeline is fitted on."""
    return Pipeline([("scaler", StandardScaler()), ("model", model)])


def stacking(seed: int) -> StackingClassifier:
    """Q5. Each base learner carries its own scaler, so preprocessing is refitted
    inside every inner-CV training fold. The meta-learner sees only base outputs."""
    estimators = [
        ("CART", scaled(cart(seed))),
        ("kNN", scaled(knn(seed))),
        ("SVM", scaled(svm(seed))),
        ("RF", scaled(random_forest(seed))),
    ]
    return StackingClassifier(
        estimators=estimators,
        final_estimator=LogisticRegression(random_state=seed),
        cv=5, stack_method="auto", passthrough=False,
    )


def q1_models(seed: int) -> dict[str, BaseEstimator]:
    """The eight Q1 models, each a full estimator ready for the CV engine."""
    return {
        "CART": scaled(cart(seed)),
        "kNN": scaled(knn(seed)),
        "SVM": scaled(svm(seed)),
        "Bagging": scaled(bagging(cart(seed), N_ENSEMBLE, seed)),
        "RandomSubspace": scaled(random_subspace(cart(seed), N_ENSEMBLE, seed)),
        "RandomForest": scaled(random_forest(seed)),
        "AdaBoost": scaled(adaboost(seed)),
        "GradientBoosting": scaled(gradient_boosting(seed)),
    }


def sweep_model(kind: str, base_name: str, n_estimators: int, seed: int) -> Pipeline:
    """Q3 (kind='bagging') / Q4 (kind='random_subspace') model."""
    wrapper = {"bagging": bagging, "random_subspace": random_subspace}[kind]
    return scaled(wrapper(BASE_LEARNERS[base_name](seed), n_estimators, seed))


def q5_models(seed: int) -> dict[str, BaseEstimator]:
    """Stacking and its four base learners (same configurations as in Q1)."""
    return {
        "CART": scaled(cart(seed)),
        "kNN": scaled(knn(seed)),
        "SVM": scaled(svm(seed)),
        "RandomForest": scaled(random_forest(seed)),
        "Stacking": stacking(seed),
    }
