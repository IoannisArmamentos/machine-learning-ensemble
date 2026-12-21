"""Experiment configuration loaded from ``config.toml`` at the project root."""

from __future__ import annotations

import tomllib
import warnings
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.toml"


@dataclass(frozen=True)
class Config:
    seed: int
    seed_confirmed: bool
    n_splits: int
    n_repeats: int
    n_jobs: int
    cache_dir: Path


def load_config(path: Path | str = DEFAULT_CONFIG_PATH) -> Config:
    """Read the configuration; raise if the seed is missing."""
    path = Path(path)
    with path.open("rb") as fh:
        raw = tomllib.load(fh)

    seed = raw.get("seed")
    if seed is None:
        raise ValueError(f"'seed' is not set in {path} (last 2 digits of the registration number).")
    if not isinstance(seed, int) or not 0 <= seed <= 99:
        raise ValueError(f"'seed' must be an integer in [0, 99], got {seed!r}.")

    confirmed = bool(raw.get("seed_confirmed", False))
    if not confirmed:
        warnings.warn(f"Seed {seed} is not yet confirmed (seed_confirmed = false in {path.name}).",
                      UserWarning, stacklevel=2)

    cache_dir = Path(raw.get("cache_dir", "results/cache"))
    if not cache_dir.is_absolute():
        cache_dir = path.parent / cache_dir

    return Config(
        seed=seed,
        seed_confirmed=confirmed,
        n_splits=int(raw.get("n_splits", 10)),
        n_repeats=int(raw.get("n_repeats", 10)),
        n_jobs=int(raw.get("n_jobs", 1)),
        cache_dir=cache_dir,
    )
