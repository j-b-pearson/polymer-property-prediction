"""Shared pytest fixtures.

Provides a composed Hydra config for the data layer so tests exercise the same config the CLI
uses. A ``fast_cfg`` fixture shrinks the generator to a handful of formulations to keep the
suite fast (ENGINEERING_STANDARDS.md §7).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

from polymer_pipeline.data.generate import generate_dataset
from polymer_pipeline.utils.io import project_root


@pytest.fixture(scope="session")
def config_dir() -> str:
    """Absolute path to the repository's ``configs/`` directory."""
    return str((project_root() / "configs").resolve())


@pytest.fixture()
def base_cfg(config_dir: str) -> DictConfig:
    """The fully composed top-level config (as the CLI would compose it)."""
    with initialize_config_dir(version_base=None, config_dir=config_dir):
        return compose(config_name="config")


@pytest.fixture()
def fast_cfg(base_cfg: DictConfig) -> DictConfig:
    """A small, fast generator config: few formulations, injection paths still exercised."""
    cfg = base_cfg.copy()
    cfg.data.n_formulations = 40
    cfg.data.replicates_per_formulation = 3
    return cfg


@pytest.fixture()
def clean_cfg(base_cfg: DictConfig) -> DictConfig:
    """A small generator config with NO injected faults (clean data for strict-validation tests)."""
    cfg = base_cfg.copy()
    cfg.data.n_formulations = 40
    cfg.data.replicates_per_formulation = 3
    cfg.data.missing_fraction = 0.0
    cfg.data.outlier_fraction = 0.0
    return cfg


@pytest.fixture()
def sample_df(fast_cfg: DictConfig) -> pd.DataFrame:
    """A small generated dataset (with injected missing/outliers) for pipeline tests."""
    return generate_dataset(fast_cfg.data)


@pytest.fixture()
def clean_df(clean_cfg: DictConfig) -> pd.DataFrame:
    """A small generated dataset with no injected faults."""
    return generate_dataset(clean_cfg.data)


@pytest.fixture()
def tmp_repo_path(tmp_path: Path) -> Path:
    """A temporary directory for I/O round-trip tests."""
    return tmp_path
