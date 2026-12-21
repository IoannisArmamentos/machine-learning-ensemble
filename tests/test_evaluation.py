import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ensemble_lab import models
from ensemble_lab.evaluation import CVResult, run_repeated_cv

SEED = 13


class SpyScaler(StandardScaler):
    """Records the row ids (column 0) of every dataset it is fitted on."""

    fitted: list = []

    def fit(self, X, y=None, sample_weight=None):
        SpyScaler.fitted.append(frozenset(np.asarray(X)[:, 0].round().astype(int)))
        return super().fit(X, y, sample_weight)


def _with_ids(X):
    return np.column_stack([np.arange(len(X)), X])


@pytest.fixture
def binary_data():
    return make_classification(n_samples=120, n_features=5, random_state=0)


@pytest.fixture
def multiclass_data():
    return make_classification(n_samples=150, n_features=6, n_informative=4, n_classes=3,
                               random_state=1)


# --- leakage ------------------------------------------------------------------


def test_scaler_fitted_on_training_rows_only(binary_data):
    X, y = binary_data
    Xid = _with_ids(X)
    SpyScaler.fitted = []
    est = Pipeline([("scaler", SpyScaler()), ("model", KNeighborsClassifier(n_neighbors=1))])
    run_repeated_cv(est, Xid, y, seed=SEED, n_splits=5, n_repeats=2, n_jobs=1)
    splits = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=SEED).split(X, y))
    assert len(SpyScaler.fitted) == len(splits) == 10
    for rows, (train, test) in zip(SpyScaler.fitted, splits):
        assert rows == frozenset(train)
        assert rows.isdisjoint(test)


def test_stacking_inner_cv_scalers(binary_data, monkeypatch):
    """Each base scaler is fitted on the outer training set (final refit) and on the
    5 inner training folds, never on outer test rows."""
    X, y = binary_data
    Xid = _with_ids(X)
    monkeypatch.setattr(models, "StandardScaler", SpyScaler)
    SpyScaler.fitted = []
    st = models.stacking(SEED)
    train, test = next(RepeatedStratifiedKFold(n_splits=10, n_repeats=1,
                                               random_state=SEED).split(X, y))
    st.fit(Xid[train], y[train])
    train_set = frozenset(train)
    assert len(SpyScaler.fitted) == 4 * (1 + 5)
    assert sum(rows == train_set for rows in SpyScaler.fitted) == 4
    inner = [rows for rows in SpyScaler.fitted if rows != train_set]
    assert len(inner) == 20 and len(set(inner)) == 5  # same 5 inner folds for all 4 bases
    for rows in SpyScaler.fitted:
        assert rows <= train_set and rows.isdisjoint(test)


# --- CV protocol --------------------------------------------------------------


def test_fold_structure_and_partition(binary_data):
    X, y = binary_data
    res = run_repeated_cv(models.q1_models(SEED)["CART"], X, y, seed=SEED)
    assert len(res.folds) == 100
    assert res.y_pred.shape == res.scores.shape == (10, len(y))
    assert res.fold_scores("macro_f1").shape == (100,)
    assert (res.folds.groupby("repeat")["n_test"].sum() == len(y)).all()
    assert np.isfinite(res.scores).all()
    assert set(res.folds["fold"]) == set(range(10)) and set(res.folds["repeat"]) == set(range(10))


def test_same_splits_across_models(binary_data):
    X, y = binary_data
    m = models.q1_models(SEED)
    a = run_repeated_cv(m["CART"], X, y, seed=SEED, n_repeats=2)
    b = run_repeated_cv(m["kNN"], X, y, seed=SEED, n_repeats=2)
    c = run_repeated_cv(m["kNN"], X, y, seed=SEED + 1, n_repeats=2)
    assert a.meta["splits_hash"] == b.meta["splits_hash"] != c.meta["splits_hash"]


def test_deterministic_and_parallel_invariant(binary_data):
    X, y = binary_data
    est = models.scaled(RandomForestClassifier(n_estimators=10, random_state=SEED))
    r1 = run_repeated_cv(est, X, y, seed=SEED, n_repeats=2, n_jobs=1)
    r2 = run_repeated_cv(est, X, y, seed=SEED, n_repeats=2, n_jobs=1)
    r3 = run_repeated_cv(est, X, y, seed=SEED, n_repeats=2, n_jobs=2)
    assert r1.fingerprint() == r2.fingerprint() == r3.fingerprint()
    # times are recorded but excluded from the fingerprint
    assert (r1.folds["fit_time"] > 0).all() and r1.wall_time > 0


def test_multiclass_has_no_scores(multiclass_data):
    X, y = multiclass_data
    res = run_repeated_cv(models.q1_models(SEED)["kNN"], X, y, seed=SEED, n_repeats=1)
    assert res.scores is None


def test_svm_scores_are_decision_function(binary_data):
    X, y = binary_data
    res = run_repeated_cv(models.q1_models(SEED)["SVM"], X, y, seed=SEED, n_repeats=1)
    # decision_function > 0  <=>  predicted classes_[1]
    np.testing.assert_array_equal(res.y_pred[0] == 1, res.scores[0] > 0)
    assert ((res.scores < 0) | (res.scores > 1)).any()  # not probabilities


def test_proba_scores_refer_to_class_1(binary_data):
    X, y = binary_data
    res = run_repeated_cv(models.q1_models(SEED)["RandomForest"], X, y, seed=SEED, n_repeats=1)
    s = res.scores[0]
    assert ((s >= 0) & (s <= 1)).all()
    clear = np.abs(s - 0.5) > 1e-9
    np.testing.assert_array_equal((res.y_pred[0] == 1)[clear], (s > 0.5)[clear])


# --- aggregation --------------------------------------------------------------


def _manual_result():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([[0, 1, 1, 1],   # rep 0: macro = (2/3 + 0.8) / 2, micro = 0.75
                       [0, 0, 1, 1]])  # rep 1: perfect
    folds = pd.DataFrame({"repeat": [0, 1], "fold": [0, 0], "n_train": [2, 2],
                          "n_test": [4, 4], "macro_f1": [0.0, 0.0], "micro_f1": [0.0, 0.0],
                          "fit_time": [1.0, 2.0], "predict_time": [0.5, 0.25]})
    return CVResult("toy", "m", y_true, y_pred, None, folds, wall_time=3.0)


def test_repetition_scores_from_pooled_predictions():
    rep = _manual_result().repetition_scores()
    np.testing.assert_allclose(rep["macro_f1"], [(2 / 3 + 0.8) / 2, 1.0])
    np.testing.assert_allclose(rep["micro_f1"], [0.75, 1.0])


def test_summary_mean_std_ddof1_and_times():
    s = _manual_result().summary()
    m0 = (2 / 3 + 0.8) / 2
    assert s["macro_f1_mean"] == pytest.approx((m0 + 1) / 2)
    assert s["macro_f1_std"] == pytest.approx(abs(1 - m0) / np.sqrt(2))  # sample std
    assert s["micro_f1_std"] == pytest.approx(0.25 / np.sqrt(2))
    assert (s["fit_time_s"], s["predict_time_s"], s["fit_predict_time_s"],
            s["wall_time_s"]) == (3.0, 0.75, 3.75, 3.0)


def test_micro_f1_equals_accuracy(multiclass_data):
    X, y = multiclass_data
    res = run_repeated_cv(models.q1_models(SEED)["CART"], X, y, seed=SEED, n_repeats=2)
    rep = res.repetition_scores()
    acc = [accuracy_score(y, res.y_pred[r]) for r in range(2)]
    np.testing.assert_allclose(rep["micro_f1"], acc)
