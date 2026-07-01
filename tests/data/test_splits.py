"""Tests for grouped + stratified splitting (DATA_SPEC.md §5; ENGINEERING_STANDARDS.md §7)."""

from __future__ import annotations

import pytest
from omegaconf import DictConfig

from polymer_pipeline.data.splits import grouped_stratified_folds, make_splits


def test_partitions_all_rows(clean_cfg: DictConfig, clean_df) -> None:
    """Splits are disjoint and together cover every row exactly once."""
    idx = make_splits(clean_df, clean_cfg)
    train, val, test = set(idx.train), set(idx.val), set(idx.test)
    assert not (train & val) and not (train & test) and not (val & test)
    assert len(train) + len(val) + len(test) == len(clean_df)


def test_ratios_are_approximately_configured(clean_cfg: DictConfig, clean_df) -> None:
    idx = make_splits(clean_df, clean_cfg)
    n = len(clean_df)
    sizes = idx.sizes()
    assert sizes["train"] / n == pytest.approx(clean_cfg.split.train_frac, abs=0.08)
    assert sizes["val"] / n == pytest.approx(clean_cfg.split.val_frac, abs=0.08)
    assert sizes["test"] / n == pytest.approx(clean_cfg.split.test_frac, abs=0.08)


def test_formulation_never_spans_splits(clean_cfg: DictConfig, clean_df) -> None:
    """The grouping guarantee: all replicates of a formulation share one split."""
    idx = make_splits(clean_df, clean_cfg)
    id_to_split = {}
    for name, ids in idx.as_dict().items():
        for sid in ids:
            id_to_split[sid] = name
    df = clean_df.assign(_split=clean_df["sample_id"].map(id_to_split))
    per_group = df.groupby("formulation_id")["_split"].nunique()
    assert per_group.max() == 1


def test_deterministic_under_seed(clean_cfg: DictConfig, clean_df) -> None:
    assert make_splits(clean_df, clean_cfg).as_dict() == make_splits(clean_df, clean_cfg).as_dict()


def test_seed_change_changes_split(clean_cfg: DictConfig, clean_df) -> None:
    a = make_splits(clean_df, clean_cfg)
    cfg2 = clean_cfg.copy()
    cfg2.split.seed = int(clean_cfg.split.seed) + 1
    b = make_splits(clean_df, cfg2)
    assert a.as_dict() != b.as_dict()


def test_bad_fractions_raise(clean_cfg: DictConfig, clean_df) -> None:
    cfg = clean_cfg.copy()
    cfg.split.train_frac = 0.8  # now sums to 1.1
    with pytest.raises(ValueError, match="sum to 1.0"):
        make_splits(clean_df, cfg)


def test_cv_folds_stay_within_subset_and_group(clean_cfg: DictConfig, clean_df) -> None:
    """CV folds partition only the given subset and never split a formulation across a fold."""
    idx = make_splits(clean_df, clean_cfg)
    folds = grouped_stratified_folds(clean_df, clean_cfg, idx.train, n_splits=3)
    assert len(folds) == 3
    train_set = set(idx.train)
    group_of = dict(zip(clean_df["sample_id"], clean_df["formulation_id"], strict=True))
    for fold_train, fold_val in folds:
        assert set(fold_train) <= train_set and set(fold_val) <= train_set
        assert not (set(fold_train) & set(fold_val))
        train_groups = {group_of[s] for s in fold_train}
        val_groups = {group_of[s] for s in fold_val}
        assert not (train_groups & val_groups)  # grouping preserved within CV
