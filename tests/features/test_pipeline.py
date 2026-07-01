"""Tests for the preprocessing pipeline — leakage safety is the headline (DATA_SPEC.md §4).

The most important guarantee here (Golden Rule 2) is that transformers are fit on the training
split only: a test asserts the fitted scaler's mean equals the *train* mean and differs from the
full-data mean, which would only be possible if test statistics had leaked in.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from omegaconf import DictConfig

from polymer_pipeline.data.splits import make_splits
from polymer_pipeline.features.pipeline import FeaturePipeline, TargetTransform


def _split_frames(cfg: DictConfig, df: pd.DataFrame):
    idx = make_splits(df, cfg)
    train = df[df["sample_id"].isin(set(idx.train))]
    test = df[df["sample_id"].isin(set(idx.test))]
    return train, test


def test_scaler_uses_train_statistics_only(clean_cfg: DictConfig, clean_df) -> None:
    """No leakage: the scaler's learned mean is the TRAIN mean, not the full-data mean."""
    train, _ = _split_frames(clean_cfg, clean_df)
    fp = FeaturePipeline(clean_cfg).fit(train)

    cont_pipe = fp.feature_transformer.named_transformers_["continuous"]
    scaler = cont_pipe.named_steps["scale"]
    imputer = cont_pipe.named_steps["impute"]
    cont_cols = list(clean_cfg.schema.formulation_numeric.bounds.keys()) + list(
        clean_cfg.schema.process.bounds.keys()
    )

    train_mean = imputer.transform(train[cont_cols]).mean(axis=0)
    full_mean = imputer.transform(clean_df[cont_cols]).mean(axis=0)
    assert np.allclose(scaler.mean_, train_mean)
    assert not np.allclose(scaler.mean_, full_mean)


def test_feature_matrix_shape_and_order(clean_cfg: DictConfig, clean_df) -> None:
    train, test = _split_frames(clean_cfg, clean_df)
    fp = FeaturePipeline(clean_cfg).fit(train)
    x_test = fp.transform_features(test)
    # Columns match the fitted names, in order; continuous group leads.
    assert list(x_test.columns) == fp.feature_names_
    assert fp.feature_names_[0] == "molecular_weight_kda"


def test_unknown_category_maps_to_zero_block(clean_cfg: DictConfig, clean_df) -> None:
    """An unseen category at transform time yields an all-zero one-hot block (no crash)."""
    train, test = _split_frames(clean_cfg, clean_df)
    fp = FeaturePipeline(clean_cfg).fit(train)
    row = test.iloc[[0]].copy()
    row.loc[row.index[0], "catalyst_type"] = "BRAND_NEW_CATALYST"
    out = fp.transform_features(row)
    catalyst_cols = [c for c in fp.feature_names_ if c.startswith("catalyst_type")]
    assert float(out[catalyst_cols].abs().sum(axis=1).iloc[0]) == 0.0


def test_clr_columns_present_by_default(clean_cfg: DictConfig, clean_df) -> None:
    train, _ = _split_frames(clean_cfg, clean_df)
    fp = FeaturePipeline(clean_cfg).fit(train)
    assert any(name.startswith("clr_") for name in fp.feature_names_)


def test_transform_before_fit_raises(clean_cfg: DictConfig, clean_df) -> None:
    with pytest.raises(RuntimeError, match="must be fit"):
        FeaturePipeline(clean_cfg).transform_features(clean_df)


@pytest.mark.parametrize("method", ["none", "log1p", "standardize"])
def test_target_transform_roundtrip(method: str) -> None:
    y = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [10.0, 20.0, 30.0, 40.0]})
    tt = TargetTransform.fit(y, method)
    z = tt.transform(y)
    back = tt.inverse_transform(z)
    assert np.allclose(back, y.to_numpy())


def test_standardize_targets_zero_mean_unit_std() -> None:
    y = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, 5.0]})
    z = TargetTransform.fit(y, "standardize").transform(y)
    assert np.allclose(z.mean(axis=0), 0.0, atol=1e-9)
    assert np.allclose(z.std(axis=0), 1.0, atol=1e-9)


def test_composition_transform_configurable(clean_cfg: DictConfig, clean_df) -> None:
    """Switching the composition transform changes the produced feature columns."""
    cfg = clean_cfg.copy()
    cfg.features.composition_transform = "ilr"
    train, _ = _split_frames(cfg, clean_df)
    fp = FeaturePipeline(cfg).fit(train)
    assert any(name.startswith("ilr_") for name in fp.feature_names_)
    assert not any(name.startswith("clr_") for name in fp.feature_names_)
