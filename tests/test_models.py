import numpy as np
import pytest
from sklearn.datasets import make_classification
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

from ensemble_lab import models

SEED = 13


def _non_default(est):
    """Parameters (shallow) that differ from the class defaults."""
    default = type(est)().get_params(deep=False)
    out = {}
    for k, v in est.get_params(deep=False).items():
        d = default[k]
        same = (v is d) or (type(v) is type(d) and repr(v) == repr(d))
        if not same:
            out[k] = v
    return out


def _model(pipe):
    assert isinstance(pipe, Pipeline)
    assert [n for n, _ in pipe.steps] == ["scaler", "model"]
    assert type(pipe.named_steps["scaler"]) is StandardScaler
    assert _non_default(pipe.named_steps["scaler"]) == {}
    return pipe.named_steps["model"]


def test_q1_model_set():
    assert list(models.q1_models(SEED)) == [
        "CART", "kNN", "SVM", "Bagging", "RandomSubspace", "RandomForest", "AdaBoost",
        "GradientBoosting"]


def test_base_learners():
    m = models.q1_models(SEED)
    cart = _model(m["CART"])
    assert type(cart) is DecisionTreeClassifier
    assert _non_default(cart) == {"random_state": SEED}  # criterion='gini' is the default
    assert cart.criterion == "gini"

    knn = _model(m["kNN"])
    assert type(knn) is KNeighborsClassifier and _non_default(knn) == {"n_neighbors": 1}

    svm = _model(m["SVM"])
    assert type(svm) is SVC
    assert _non_default(svm) == {"kernel": "linear", "random_state": SEED}
    assert svm.C == 1.0


def test_bagging_footnote1():
    b = _model(models.q1_models(SEED)["Bagging"])
    assert type(b) is BaggingClassifier
    assert _non_default(b) == {"estimator": b.estimator, "n_estimators": 100,
                               "max_samples": 1.0, "random_state": SEED}
    assert (b.max_features, b.bootstrap, b.bootstrap_features) == (1.0, True, False)
    assert type(b.estimator) is DecisionTreeClassifier and b.estimator.criterion == "gini"


def test_random_subspace_footnote2():
    rs = _model(models.q1_models(SEED)["RandomSubspace"])
    assert type(rs) is BaggingClassifier
    assert (rs.n_estimators, rs.max_samples, rs.max_features, rs.bootstrap,
            rs.bootstrap_features) == (100, 1.0, 0.5, False, False)
    assert type(rs.estimator) is DecisionTreeClassifier


def test_other_ensembles():
    m = models.q1_models(SEED)
    rf, ada, gb = (_model(m[k]) for k in ("RandomForest", "AdaBoost", "GradientBoosting"))
    assert type(rf) is RandomForestClassifier
    assert _non_default(rf) == {"random_state": SEED}  # n_estimators default is 100
    assert rf.n_estimators == 100
    assert type(ada) is AdaBoostClassifier
    assert _non_default(ada) == {"n_estimators": 100, "random_state": SEED}  # default is 50
    assert ada.estimator is None  # default base: depth-1 decision tree
    assert type(gb) is GradientBoostingClassifier
    assert _non_default(gb) == {"random_state": SEED} and gb.n_estimators == 100


@pytest.mark.parametrize("kind,rs", [("bagging", False), ("random_subspace", True)])
@pytest.mark.parametrize("base,cls", [("CART", DecisionTreeClassifier),
                                      ("kNN", KNeighborsClassifier), ("SVM", SVC)])
def test_sweep_models(kind, rs, base, cls):
    for n in (2, 20):
        b = _model(models.sweep_model(kind, base, n, SEED))
        assert b.n_estimators == n and type(b.estimator) is cls
        assert b.max_features == (0.5 if rs else 1.0)
        assert b.bootstrap is (not rs)


def test_stacking_configuration():
    st = models.stacking(SEED)
    assert type(st) is StackingClassifier
    assert (st.cv, st.stack_method, st.passthrough) == (5, "auto", False)
    assert [n for n, _ in st.estimators] == ["CART", "kNN", "SVM", "RF"]
    expected = {"CART": DecisionTreeClassifier, "kNN": KNeighborsClassifier, "SVM": SVC,
                "RF": RandomForestClassifier}
    for name, pipe in st.estimators:  # every base carries its own scaler
        assert type(_model(pipe)) is expected[name]
    assert _model(dict(st.estimators)["RF"]).n_estimators == 100
    fe = st.final_estimator
    assert type(fe) is LogisticRegression and _non_default(fe) == {"random_state": SEED}


def test_stacking_cv5_equals_default_cv():
    X, y = make_classification(n_samples=120, n_features=6, random_state=0)
    a = models.stacking(SEED).fit(X, y)
    b = models.stacking(SEED).set_params(cv=None).fit(X, y)
    np.testing.assert_allclose(a.predict_proba(X), b.predict_proba(X))


def test_q5_models_reuse_q1_configs():
    q1, q5 = models.q1_models(SEED), models.q5_models(SEED)
    for name in ("CART", "kNN", "SVM", "RandomForest"):
        assert repr(q1[name].get_params(deep=True)) == repr(q5[name].get_params(deep=True))
    assert list(q5) == ["CART", "kNN", "SVM", "RandomForest", "Stacking"]
