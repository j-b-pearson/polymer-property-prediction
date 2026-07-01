"""Tests for the feature manifest round-trip and model-linkage assertion (DATA_SPEC.md §4.6)."""

from __future__ import annotations

import pytest
from omegaconf import DictConfig

from polymer_pipeline.data.splits import make_splits
from polymer_pipeline.features.manifest import (
    assert_manifest_matches_model,
    build_manifest,
    read_manifest,
    write_manifest,
)
from polymer_pipeline.features.pipeline import FeaturePipeline


def _fit_pipeline(cfg: DictConfig, df):
    idx = make_splits(df, cfg)
    train = df[df["sample_id"].isin(set(idx.train))]
    return FeaturePipeline(cfg).fit(train)


def test_manifest_roundtrip(clean_cfg: DictConfig, clean_df, tmp_path) -> None:
    fp = _fit_pipeline(clean_cfg, clean_df)
    manifest = build_manifest(fp, config_hash="deadbeef")
    write_manifest(manifest, tmp_path)
    loaded = read_manifest(tmp_path)

    assert loaded.feature_names == manifest.feature_names
    assert loaded.input_dim == manifest.input_dim == len(fp.feature_names_)
    assert loaded.config_hash == "deadbeef"
    assert loaded.composition_transform == "clr"
    assert loaded.active_targets == list(clean_cfg.data.targets)


def test_manifest_records_standardize_state(clean_cfg: DictConfig, clean_df, tmp_path) -> None:
    cfg = clean_cfg.copy()
    cfg.features.target_transform = "standardize"
    fp = _fit_pipeline(cfg, clean_df)
    manifest = build_manifest(fp, config_hash="abc")
    write_manifest(manifest, tmp_path)
    loaded = read_manifest(tmp_path)
    assert loaded.target_transform == "standardize"
    assert "mean" in loaded.target_transform_state
    assert set(loaded.target_transform_state["mean"].keys()) == set(cfg.data.targets)


def test_input_dim_assertion(clean_cfg: DictConfig, clean_df) -> None:
    fp = _fit_pipeline(clean_cfg, clean_df)
    manifest = build_manifest(fp, config_hash="x")
    assert_manifest_matches_model(manifest, manifest.input_dim)  # matches -> no error
    with pytest.raises(ValueError, match="mismatch"):
        assert_manifest_matches_model(manifest, manifest.input_dim + 1)


def test_build_manifest_requires_fitted_pipeline(clean_cfg: DictConfig) -> None:
    with pytest.raises(RuntimeError, match="unfitted"):
        build_manifest(FeaturePipeline(clean_cfg), config_hash="x")
