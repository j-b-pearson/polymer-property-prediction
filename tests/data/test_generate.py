"""Tests for the synthetic data generator (DATA_SPEC.md §6; ENGINEERING_STANDARDS.md §7).

These guard the properties most likely to silently corrupt downstream results: the
compositional closure invariant, determinism under a fixed seed, provenance tagging, replicate
grouping, physical ranges, and the presence of learnable structure-property signal.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from omegaconf import DictConfig

from polymer_pipeline.data.generate import (
    COMPOSITION_COLUMNS,
    NON_COMPOSITIONAL_NUMERIC,
    TARGET_BOUNDS,
    attach_replicates,
    generate_dataset,
    sample_formulations,
)

CLOSURE_TOL = 1e-9


def test_shape_and_columns(fast_cfg: DictConfig) -> None:
    """Row count == n_formulations * replicates and all expected columns are present."""
    df = generate_dataset(fast_cfg.data)
    n = int(fast_cfg.data.n_formulations)
    k = int(fast_cfg.data.replicates_per_formulation)
    assert len(df) == n * k

    expected = {
        "sample_id",
        "formulation_id",
        "data_source",
        *COMPOSITION_COLUMNS,
        *NON_COMPOSITIONAL_NUMERIC.keys(),
        "catalyst_type",
        "reactor_type",
        "polymer_class",
        *list(fast_cfg.data.targets),
    }
    assert expected.issubset(set(df.columns))


def test_compositional_closure_holds_for_every_row(fast_cfg: DictConfig) -> None:
    """The five fractions sum to 1.0 (within tol) on EVERY row, incl. after fault injection."""
    df = generate_dataset(fast_cfg.data)
    sums = df[list(COMPOSITION_COLUMNS)].sum(axis=1)
    assert np.abs(sums - 1.0).max() < CLOSURE_TOL
    # And no compositional cell was set missing or pushed out of [0, 1] by injection.
    assert not df[list(COMPOSITION_COLUMNS)].isna().any().any()
    assert (df[list(COMPOSITION_COLUMNS)] >= 0.0).all().all()
    assert (df[list(COMPOSITION_COLUMNS)] <= 1.0).all().all()


def test_per_component_caps_respected(fast_cfg: DictConfig) -> None:
    """Bounded minor components stay within their DATA_SPEC §1.1 caps."""
    df = generate_dataset(fast_cfg.data)
    assert df["crosslinker_frac"].max() <= 0.15 + CLOSURE_TOL
    assert df["plasticizer_frac"].max() <= 0.30 + CLOSURE_TOL
    assert df["filler_frac"].max() <= 0.40 + CLOSURE_TOL


def test_determinism_same_seed(fast_cfg: DictConfig) -> None:
    """Two generate calls with the same config produce identical frames."""
    df1 = generate_dataset(fast_cfg.data)
    df2 = generate_dataset(fast_cfg.data)
    pd.testing.assert_frame_equal(df1, df2)


def test_different_seed_changes_data(fast_cfg: DictConfig) -> None:
    """Changing the seed changes the generated data."""
    df1 = generate_dataset(fast_cfg.data)
    cfg2 = fast_cfg.copy()
    cfg2.data.seed = int(fast_cfg.data.seed) + 1
    df2 = generate_dataset(cfg2.data)
    assert not df1.equals(df2)


def test_provenance_all_synthetic(fast_cfg: DictConfig) -> None:
    """Every row is tagged data_source == 'synthetic' (Golden Rule 5)."""
    df = generate_dataset(fast_cfg.data)
    assert (df["data_source"] == "synthetic").all()


def test_replicates_share_formulation_inputs(fast_cfg: DictConfig) -> None:
    """Each formulation appears exactly `replicates` times with identical inputs, unique ids."""
    df = generate_dataset(fast_cfg.data)
    k = int(fast_cfg.data.replicates_per_formulation)
    counts = df["formulation_id"].value_counts()
    assert (counts == k).all()
    assert df["sample_id"].is_unique

    # Inputs identical within a formulation; targets generally differ (independent noise).
    group = df[df["formulation_id"] == df["formulation_id"].iloc[0]]
    for col in COMPOSITION_COLUMNS:
        assert group[col].nunique() == 1
    assert group["glass_transition_c"].nunique() > 1


def test_targets_within_physical_bounds(fast_cfg: DictConfig) -> None:
    """Emitted targets are clipped to their physical ranges (schema targets.bounds)."""
    df = generate_dataset(fast_cfg.data)
    for target in fast_cfg.data.targets:
        low, high = TARGET_BOUNDS[target]
        assert df[target].min() >= low - 1e-6
        assert df[target].max() <= high + 1e-6


def test_missing_only_in_noncompositional_numeric(fast_cfg: DictConfig) -> None:
    """Injected NaNs land only in non-compositional numeric columns."""
    cfg = fast_cfg.copy()
    cfg.data.missing_fraction = 0.1  # bump so at least some cells are hit
    cfg.data.outlier_fraction = 0.0
    df = generate_dataset(cfg.data)
    na_cols = {c for c in df.columns if df[c].isna().any()}
    assert na_cols.issubset(set(NON_COMPOSITIONAL_NUMERIC.keys()))
    assert na_cols  # something was actually injected


def test_signal_present_direction(base_cfg: DictConfig) -> None:
    """With high SNR, Tg rises with crosslinker and falls with plasticizer (domain intuition)."""
    cfg = base_cfg.copy()
    cfg.data.n_formulations = 400
    cfg.data.noise_snr = 1000.0  # nearly noiseless => structure dominates
    cfg.data.missing_fraction = 0.0
    cfg.data.outlier_fraction = 0.0
    df = generate_dataset(cfg.data)
    assert df["glass_transition_c"].corr(df["crosslinker_frac"]) > 0.1
    assert df["glass_transition_c"].corr(df["plasticizer_frac"]) < -0.1


def test_unknown_target_raises(fast_cfg: DictConfig) -> None:
    """Requesting a target with no structure-property function fails loudly."""
    cfg = fast_cfg.copy()
    cfg.data.targets = ["glass_transition_c", "not_a_real_target"]
    with pytest.raises(ValueError, match="Unknown target"):
        generate_dataset(cfg.data)


def test_sample_formulations_is_pure_under_rng(base_cfg: DictConfig) -> None:
    """sample_formulations is reproducible given the same seeded generator."""
    rng_a = np.random.default_rng(123)
    rng_b = np.random.default_rng(123)
    a = sample_formulations(rng_a, 10, base_cfg.data)
    b = sample_formulations(rng_b, 10, base_cfg.data)
    pd.testing.assert_frame_equal(a, b)


def test_attach_replicates_rejects_zero(base_cfg: DictConfig) -> None:
    """A replicate count below 1 is a loud error."""
    rng = np.random.default_rng(0)
    formulations = sample_formulations(rng, 5, base_cfg.data)
    with pytest.raises(ValueError, match="replicates_per_formulation"):
        attach_replicates(formulations, 0)
