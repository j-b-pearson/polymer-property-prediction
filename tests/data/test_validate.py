"""Tests for data-contract validation (DATA_SPEC.md §2; ENGINEERING_STANDARDS.md §7)."""

from __future__ import annotations

import pytest
from omegaconf import DictConfig

from polymer_pipeline.data.validate import DataValidationError, validate_dataframe


def test_accepts_clean_data(clean_cfg: DictConfig, clean_df) -> None:
    """A known-good frame (no injected faults) passes strict validation and is unchanged."""
    out, report = validate_dataframe(clean_df, clean_cfg, on_out_of_bounds="error")
    assert report.ok
    assert len(out) == len(clean_df)


def test_clip_policy_passes_injected_outliers(fast_cfg: DictConfig, sample_df) -> None:
    """With clip policy, injected out-of-range outliers are clamped and validation passes."""
    out, _ = validate_dataframe(sample_df, fast_cfg, on_out_of_bounds="clip")
    # Every numeric column now lies within its schema bounds.
    for col, pair in fast_cfg.schema.process.bounds.items():
        low, high = float(pair[0]), float(pair[1])
        assert out[col].min() >= low
        assert out[col].max() <= high


def test_error_policy_rejects_injected_outliers(fast_cfg: DictConfig, sample_df) -> None:
    """With error policy, the generator's injected outliers are a hard failure."""
    with pytest.raises(DataValidationError, match="out of bounds"):
        validate_dataframe(sample_df, fast_cfg, on_out_of_bounds="error")


def test_rejects_missing_column(clean_cfg: DictConfig, clean_df) -> None:
    df = clean_df.drop(columns=["reaction_temp_c"])
    with pytest.raises(DataValidationError, match="Missing required columns"):
        validate_dataframe(df, clean_cfg)


def test_rejects_closure_violation(clean_cfg: DictConfig, clean_df) -> None:
    df = clean_df.copy()
    df.loc[df.index[0], "monomer_a_frac"] += 0.3  # break the sum-to-1 constraint
    with pytest.raises(DataValidationError, match="closure"):
        validate_dataframe(df, clean_cfg, on_out_of_bounds="clip")


def test_rejects_unknown_category(clean_cfg: DictConfig, clean_df) -> None:
    df = clean_df.copy()
    df.loc[df.index[0], "catalyst_type"] = "unobtanium"
    with pytest.raises(DataValidationError, match="domain"):
        validate_dataframe(df, clean_cfg)


def test_rejects_duplicate_sample_id(clean_cfg: DictConfig, clean_df) -> None:
    df = clean_df.copy()
    df.loc[df.index[1], "sample_id"] = df.loc[df.index[0], "sample_id"]
    with pytest.raises(DataValidationError, match="Duplicate"):
        validate_dataframe(df, clean_cfg)


def test_rejects_out_of_range_target(clean_cfg: DictConfig, clean_df) -> None:
    df = clean_df.copy()
    df.loc[df.index[0], "glass_transition_c"] = 9999.0  # far outside physical bounds
    with pytest.raises(DataValidationError, match="physical bounds"):
        validate_dataframe(df, clean_cfg, on_out_of_bounds="error")


def test_missing_target_flagged(clean_cfg: DictConfig, clean_df) -> None:
    df = clean_df.copy()
    df.loc[df.index[0], "glass_transition_c"] = float("nan")
    with pytest.raises(DataValidationError, match="missing value"):
        validate_dataframe(df, clean_cfg)


def test_aggregates_multiple_failures(clean_cfg: DictConfig, clean_df) -> None:
    """Several independent problems are reported together, not one-at-a-time."""
    df = clean_df.copy()
    df.loc[df.index[0], "catalyst_type"] = "unobtanium"
    df.loc[df.index[1], "monomer_a_frac"] += 0.3
    with pytest.raises(DataValidationError) as exc:
        validate_dataframe(df, clean_cfg)
    message = str(exc.value)
    assert "domain" in message and "closure" in message
