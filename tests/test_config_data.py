import warnings

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_digits, load_wine

from ensemble_lab.config import DEFAULT_CONFIG_PATH, load_config
from ensemble_lab.data import CLASS_SEPS, load_dataset, make_synthetic, synthetic_seeds

# --- config -------------------------------------------------------------------


def test_missing_seed_raises(tmp_path):
    cfg = tmp_path / "config.toml"
    cfg.write_text("n_splits = 10\n")
    with pytest.raises(ValueError, match="seed"):
        load_config(cfg)


def test_invalid_seed_raises(tmp_path):
    cfg = tmp_path / "config.toml"
    cfg.write_text("seed = 130\n")
    with pytest.raises(ValueError):
        load_config(cfg)


def test_unconfirmed_seed_warns(tmp_path):
    cfg = tmp_path / "config.toml"
    cfg.write_text("seed = 7\nseed_confirmed = false\n")
    with pytest.warns(UserWarning, match="not yet confirmed"):
        c = load_config(cfg)
    assert c.seed == 7 and c.n_splits == 10 and c.n_repeats == 10
    assert c.cache_dir == tmp_path / "results" / "cache"


def test_project_config():
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # confirmed seed -> no warning
        c = load_config(DEFAULT_CONFIG_PATH)
    assert (c.seed, c.seed_confirmed) == (13, True)
    assert (c.n_splits, c.n_repeats) == (10, 10)


# --- datasets -----------------------------------------------------------------


def test_wine():
    d = load_dataset("wine")
    ref = load_wine()
    assert d.X.shape == (178, 13) and d.positive_label is None
    np.testing.assert_array_equal(d.y, ref.target)
    assert d.class_counts == {k: int(v) for k, v in enumerate(np.bincount(ref.target))}


def test_breast_cancer_encoding_preserved():
    d = load_dataset("breast_cancer")
    ref = load_breast_cancer()
    np.testing.assert_array_equal(d.y, ref.target)  # original encoding kept for Q1
    assert ref.target_names[d.positive_label] == "malignant"
    assert d.class_counts[d.positive_label] == int((ref.target == d.positive_label).sum())


def test_digits8_counts_from_data():
    d = load_dataset("digits8")
    ref = load_digits()
    assert d.X.shape == (1797, 64)
    np.testing.assert_array_equal(d.y, (ref.target == 8).astype(int))
    assert d.class_counts == {0: int((ref.target != 8).sum()), 1: int((ref.target == 8).sum())}
    assert d.positive_label == 1


def test_unknown_dataset():
    with pytest.raises(ValueError):
        load_dataset("iris")


def test_synthetic_spec_and_determinism():
    d = make_synthetic(0.5, 13)
    assert d.X.shape == (500, 20)
    assert set(np.unique(d.y)) == {0, 1}
    for k, v in dict(n_samples=500, n_features=20, n_informative=15, n_redundant=5,
                     n_classes=2, n_clusters_per_class=5, class_sep=0.5, random_state=13).items():
        assert d.spec[k] == v
    np.testing.assert_array_equal(d.X, make_synthetic(0.5, 13).X)
    assert not np.array_equal(d.X, make_synthetic(0.5, 43).X)


def test_synthetic_grid():
    assert CLASS_SEPS == (0.1, 0.3, 0.5, 0.7, 0.9)
    assert synthetic_seeds(13) == [13, 43, 73, 103, 133]
