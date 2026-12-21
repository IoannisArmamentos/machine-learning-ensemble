"""On-disk cache of CV results.

The key covers everything that can change a result: experiment and dataset
specification, the estimator's full parameter set, CV settings and seed,
Python/library versions, and the source code of the modules that produce results.
"""

from __future__ import annotations

import hashlib
import json
import platform
from collections.abc import Callable
from importlib.metadata import version
from pathlib import Path

import joblib
from sklearn.base import BaseEstimator

_PACKAGE_DIR = Path(__file__).resolve().parent
_SOURCE_FILES = ("data.py", "models.py", "evaluation.py")
_VERSIONED = ("numpy", "scipy", "scikit-learn", "pandas", "joblib")


def _source_hash() -> str:
    h = hashlib.sha256()
    for name in _SOURCE_FILES:
        h.update((_PACKAGE_DIR / name).read_bytes())
    return h.hexdigest()


def environment() -> dict:
    return {"python": platform.python_version(), **{p: version(p) for p in _VERSIONED}}


def estimator_spec(est: BaseEstimator) -> str:
    """Stable text form of all (nested) parameters of an estimator."""
    params = est.get_params(deep=True)
    return type(est).__name__ + json.dumps({k: repr(v) for k, v in sorted(params.items())})


def cache_key(**spec) -> str:
    """Hash of the given spec plus environment and source-code hash."""
    payload = {
        "spec": {k: (estimator_spec(v) if isinstance(v, BaseEstimator) else v)
                 for k, v in sorted(spec.items())},
        "env": environment(),
        "source": _source_hash(),
    }
    blob = json.dumps(payload, sort_keys=True, default=repr).encode()
    return hashlib.sha256(blob).hexdigest()[:20]


def is_cached(cache_dir: Path | str, key: str) -> bool:
    return (Path(cache_dir) / f"{key}.joblib").exists()


def cached(cache_dir: Path | str, key: str, compute: Callable[[], object], force: bool = False):
    """Return the cached object for ``key`` or compute, store and return it.
    ``force=True`` recomputes from scratch and overwrites the cache entry."""
    path = Path(cache_dir) / f"{key}.joblib"
    if path.exists() and not force:
        return joblib.load(path)
    obj = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    joblib.dump(obj, tmp)
    tmp.replace(path)
    return obj
