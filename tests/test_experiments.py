"""Experiment drivers on reduced CV settings (3 folds, 1 repetition)."""

import json
from dataclasses import replace

import pytest

from ensemble_lab import experiments
from ensemble_lab.config import PROJECT_ROOT, load_config

NOTEBOOKS = PROJECT_ROOT / "notebooks"


@pytest.fixture(scope="module")
def small_cfg(tmp_path_factory):
    cfg = load_config()
    return replace(cfg, n_splits=3, n_repeats=2, n_jobs=2,
                   cache_dir=tmp_path_factory.mktemp("cache"))


@pytest.fixture(scope="module")
def q1_small(small_cfg):
    return experiments.q1(small_cfg)


def test_q1_structure(q1_small):
    assert list(q1_small) == ["wine", "breast_cancer", "digits8"]
    for name, res in q1_small.items():
        assert [r.model for r in res] == list(experiments.models.q1_models(13))
        assert all(len(r.folds) == 6 and r.dataset == name for r in res)


def test_q1_cache_hit_and_forced_recompute_identical(small_cfg, q1_small):
    cached = experiments.q1(small_cfg)
    forced = experiments.q1(replace(small_cfg, n_jobs=1), force=True)
    fp = experiments.fingerprints(q1_small)
    assert fp == experiments.fingerprints(cached) == experiments.fingerprints(forced)


def test_q1_tables_and_significance(q1_small):
    res = q1_small["digits8"]
    t = experiments.q1_table(res)
    assert len(t) == 8 and t["rank_macro"].min() == 1 and t["rank_micro"].min() == 1
    f = experiments.q1_formatted(t)
    assert all(" ± " in c for c in f["macro-F1"])
    sig = experiments.q1_significance(res)
    best = t.loc[t["macro_f1_mean"].idxmax(), "model"]
    assert len(sig) == 7 and (sig["best"] == best).all() and best not in set(sig["other"])
    assert (sig["p_holm"] >= sig["p"] - 1e-15).all()


def test_markdown():
    import pandas as pd
    md = experiments.to_markdown(pd.DataFrame({"a": [1], "b": ["x"]}))
    assert md.splitlines() == ["| a | b |", "|---|---|", "| 1 | x |"]


@pytest.mark.parametrize("nb", sorted(NOTEBOOKS.glob("*.ipynb")), ids=lambda p: p.name)
def test_notebooks_use_package_code(nb):
    """Notebooks call ensemble_lab; they do not re-implement models or CV."""
    cells = json.loads(nb.read_text())["cells"]
    code = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
    assert "from ensemble_lab" in code
    for forbidden in ("RepeatedStratifiedKFold", "StandardScaler", "Classifier(", ".fit(",
                      "f1_score", "ttest", "SVC(", "roc_curve", "roc_auc_score", "mannwhitneyu"):
        assert forbidden not in code, forbidden
