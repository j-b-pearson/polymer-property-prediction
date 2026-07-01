"""Tests for the build_features orchestrator (DATA_SPEC.md §4; ARCHITECTURE.md phases [1]-[3]).

Verifies the Phase-1 acceptance criteria end to end: artifacts are produced, the persisted bundle
reloads and reproduces identical transforms, the manifest is hash-linked, and the test split is
isolated. Everything is written under a temp directory so the repo is untouched.
"""

from __future__ import annotations

import numpy as np
from omegaconf import DictConfig

from polymer_pipeline.data.build_features import build_features, load_split_frame
from polymer_pipeline.features.manifest import read_manifest
from polymer_pipeline.utils.io import load_json, load_pickle, write_dataframe


def _prepare_cfg(clean_cfg: DictConfig, clean_df, tmp_path) -> DictConfig:
    """Write the sample data to a temp Parquet and redirect all outputs under tmp_path."""
    raw_path = tmp_path / "raw" / "data.parquet"
    write_dataframe(clean_df, raw_path)

    cfg = clean_cfg.copy()
    cfg.build.raw_path = str(raw_path)
    cfg.split.output_dir = str(tmp_path / "splits")
    cfg.paths.preprocess_dir = str(tmp_path / "preprocess")
    return cfg


def test_build_produces_artifacts(clean_cfg: DictConfig, clean_df, tmp_path) -> None:
    cfg = _prepare_cfg(clean_cfg, clean_df, tmp_path)
    art = build_features(cfg)
    assert art.pipeline_path.exists()
    assert art.manifest_path.exists()
    assert art.splits_path.exists()
    assert sum(art.split_sizes.values()) == len(clean_df)


def test_reloaded_pipeline_reproduces_transforms(clean_cfg: DictConfig, clean_df, tmp_path) -> None:
    """Acceptance: artifacts reload and reproduce identical transforms."""
    cfg = _prepare_cfg(clean_cfg, clean_df, tmp_path)
    art = build_features(cfg)

    reloaded = load_pickle(art.pipeline_path)
    val_df = load_split_frame(cfg, "val")
    x_first = reloaded.transform_features(val_df)

    # A second independent build with the same config must yield identical features + hash.
    art2 = build_features(cfg)
    reloaded2 = load_pickle(art2.pipeline_path)
    x_second = reloaded2.transform_features(val_df)

    assert art.config_hash == art2.config_hash
    assert np.allclose(x_first.to_numpy(), x_second.to_numpy())


def test_manifest_hash_matches_build(clean_cfg: DictConfig, clean_df, tmp_path) -> None:
    cfg = _prepare_cfg(clean_cfg, clean_df, tmp_path)
    art = build_features(cfg)
    manifest = read_manifest(art.preprocess_dir)
    assert manifest.config_hash == art.config_hash


def test_test_split_isolated(clean_cfg: DictConfig, clean_df, tmp_path) -> None:
    """The persisted test indices are disjoint from train/val (Golden Rule 1)."""
    cfg = _prepare_cfg(clean_cfg, clean_df, tmp_path)
    art = build_features(cfg)
    payload = load_json(art.splits_path)
    train, val, test = set(payload["train"]), set(payload["val"]), set(payload["test"])
    assert not (test & train) and not (test & val)


def test_no_leakage_scaler_matches_train(clean_cfg: DictConfig, clean_df, tmp_path) -> None:
    """The fitted-and-persisted scaler used train statistics only."""
    cfg = _prepare_cfg(clean_cfg, clean_df, tmp_path)
    art = build_features(cfg)
    reloaded = load_pickle(art.pipeline_path)
    train_df = load_split_frame(cfg, "train")

    cont_pipe = reloaded.feature_transformer.named_transformers_["continuous"]
    scaler = cont_pipe.named_steps["scale"]
    imputer = cont_pipe.named_steps["impute"]
    cont_cols = list(cfg.schema.formulation_numeric.bounds.keys()) + list(
        cfg.schema.process.bounds.keys()
    )
    train_mean = imputer.transform(train_df[cont_cols]).mean(axis=0)
    full_mean = imputer.transform(clean_df[cont_cols]).mean(axis=0)
    assert np.allclose(scaler.mean_, train_mean)
    assert not np.allclose(scaler.mean_, full_mean)
