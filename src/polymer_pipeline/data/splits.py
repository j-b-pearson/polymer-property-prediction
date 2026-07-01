"""Train/validation/test splitting (DATA_SPEC.md §5).

Two leakage-safe guarantees drive this module:

1. **Grouping.** Every replicate row of a ``formulation_id`` lands in the same split. Splitting
   rows independently would leak near-duplicate information across the wall and inflate metrics
   (Golden Rule 1). Splits are therefore computed at the *formulation* level and expanded back to
   ``sample_id`` lists.
2. **Stratification.** When the primary target is skewed, each split should see a comparable
   target distribution. We bin the per-formulation primary-target value into quantiles and
   stratify the group-level split on that bin label.

Splitting is seeded and the resulting ``sample_id`` lists are persisted, so every downstream
stage and re-run uses the exact same partition. The **test** indices are written once and treated
as read-only by everything except ``evaluate.py`` (Golden Rule 1).

Development-time cross-validation (grouped, and stratified where applicable) runs **within the
train split** for baseline/model comparison; :func:`grouped_stratified_folds` provides those fold
indices. The test split is never part of any fold.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from omegaconf import DictConfig
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from polymer_pipeline.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class SplitIndices:
    """Row-level ``sample_id`` lists for each split. Disjoint and exhaustive over the frame."""

    train: list[str]
    val: list[str]
    test: list[str]

    def as_dict(self) -> dict[str, list[str]]:
        return {"train": self.train, "val": self.val, "test": self.test}

    def sizes(self) -> dict[str, int]:
        return {k: len(v) for k, v in self.as_dict().items()}


def _bin_labels(values: np.ndarray, n_bins: int) -> np.ndarray:
    """Assign each value a quantile-bin label in ``[0, n_bins)`` for stratification.

    Uses quantile edges so bins are roughly balanced. Degenerate distributions (many ties, or
    fewer distinct values than bins) collapse to fewer effective bins, which is fine — the label
    only needs to be a stable, stratifiable category.
    """
    if n_bins <= 1:
        return np.zeros(len(values), dtype=int)
    ranks = pd.Series(values).rank(method="average", pct=True).to_numpy()
    # Map percentile ranks into n_bins buckets; clip guards the pct==1.0 edge.
    labels = np.clip((ranks * n_bins).astype(int), 0, n_bins - 1)
    return labels


def _formulation_frame(df: pd.DataFrame, group_key: str, primary_target: str) -> pd.DataFrame:
    """Collapse to one row per formulation with its mean primary-target value.

    Working at the formulation level makes grouping exact: a formulation is the atomic unit that
    a split assigns as a whole. The mean target over replicates is a stable stratification signal.
    """
    grouped = (
        df.groupby(group_key, sort=True)[primary_target]
        .mean()
        .reset_index()
        .rename(columns={primary_target: "_strat_value"})
    )
    return grouped


def make_splits(df: pd.DataFrame, cfg: DictConfig) -> SplitIndices:
    """Compute grouped, (optionally) stratified train/val/test ``sample_id`` lists.

    Args:
        df: The validated canonical table (must contain the group key, ``sample_id``, and the
            primary target).
        cfg: The **top-level** config; ``cfg.split`` holds fractions/seed/stratification and
            ``cfg.schema`` names the key columns and primary target.

    Returns:
        A :class:`SplitIndices` with disjoint ``sample_id`` lists. Group integrity is guaranteed:
        no ``formulation_id`` spans two splits.

    Raises:
        ValueError: If the fractions do not sum to 1.0 (within tolerance).
    """
    split_cfg = cfg.split
    schema = cfg.schema
    group_key = str(split_cfg.group_key)
    sample_id_col = str(schema.key_columns.sample_id)
    primary_target = str(schema.targets.primary)

    train_frac = float(split_cfg.train_frac)
    val_frac = float(split_cfg.val_frac)
    test_frac = float(split_cfg.test_frac)
    if abs((train_frac + val_frac + test_frac) - 1.0) > 1e-6:
        raise ValueError(
            f"Split fractions must sum to 1.0; got train={train_frac}, val={val_frac}, "
            f"test={test_frac} (sum={train_frac + val_frac + test_frac})."
        )

    seed = int(split_cfg.seed)
    stratify = bool(split_cfg.stratify)
    requested_bins = int(split_cfg.stratify_bins)

    # One row per formulation, with a stratification bin label.
    formulations = _formulation_frame(df, group_key, primary_target)
    groups = formulations[group_key].to_numpy()
    n_groups = len(formulations)

    # Cap the number of strata so stratified splitting is feasible: sklearn requires the number
    # of classes to not exceed the number of samples on the smaller side of each split. The
    # smallest side across the two-stage split is min(test, val) at the formulation level.
    smallest_frac = min(f for f in (train_frac, val_frac, test_frac) if f > 0)
    max_feasible_bins = max(1, int(np.floor(n_groups * smallest_frac)))
    n_bins = min(requested_bins, max_feasible_bins) if stratify else 1
    if stratify and n_bins < requested_bins:
        logger.info(
            "Reduced stratification bins %d -> %d so splits remain feasible for %d formulations.",
            requested_bins,
            n_bins,
            n_groups,
        )

    strat_label = (
        _bin_labels(formulations["_strat_value"].to_numpy(), n_bins)
        if stratify
        else np.zeros(n_groups, dtype=int)
    )

    # Stage 1: carve out the test set of formulations.
    train_val_groups, test_groups = _stratified_group_holdout(
        groups, strat_label, holdout_frac=test_frac, seed=seed
    )
    # Stage 2: from the remainder, carve out validation. Its fraction is relative to what remains.
    remaining_frac = 1.0 - test_frac
    val_relative = val_frac / remaining_frac if remaining_frac > 0 else 0.0
    tv_mask = np.isin(groups, train_val_groups)
    train_groups, val_groups = _stratified_group_holdout(
        groups[tv_mask], strat_label[tv_mask], holdout_frac=val_relative, seed=seed
    )

    indices = _expand_groups_to_samples(
        df, group_key, sample_id_col, train_groups, val_groups, test_groups
    )

    _assert_disjoint_and_grouped(df, group_key, sample_id_col, indices)
    logger.info(
        "Split (grouped by %r, stratified=%s): %s formulations -> rows train/val/test = %s",
        group_key,
        stratify,
        len(formulations),
        indices.sizes(),
    )
    return indices


def _stratified_group_holdout(
    groups: np.ndarray,
    strat_label: np.ndarray,
    *,
    holdout_frac: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Split unique groups into (keep, holdout), stratified by each group's label.

    ``groups`` and ``strat_label`` are aligned arrays at the formulation level (one entry per
    formulation). Returns arrays of unique group ids. Falls back to an unstratified split if a
    stratum is too small for the requested fraction.
    """
    unique_groups = np.array(sorted(set(groups.tolist())))
    if holdout_frac <= 0.0:
        return unique_groups, np.array([], dtype=unique_groups.dtype)
    if holdout_frac >= 1.0:
        return np.array([], dtype=unique_groups.dtype), unique_groups

    # Label per unique group (groups/labels are already one-per-formulation and aligned).
    label_by_group = dict(zip(groups.tolist(), strat_label.tolist(), strict=True))
    labels = np.array([label_by_group[g] for g in unique_groups])

    stratify_arg: np.ndarray | None = labels
    # train_test_split needs >= 2 members per class AND each side of the split to hold at least
    # one member of every class (n_keep, n_holdout >= n_classes). If either condition fails,
    # degrade gracefully to a plain (still seeded, still grouped) split rather than erroring.
    unique_labels, counts = np.unique(labels, return_counts=True)
    n_classes = len(unique_labels)
    n_total = len(unique_groups)
    n_holdout = int(round(n_total * holdout_frac))
    n_keep = n_total - n_holdout
    if n_classes < 2 or counts.min() < 2 or n_holdout < n_classes or n_keep < n_classes:
        stratify_arg = None

    keep, holdout = train_test_split(
        unique_groups,
        test_size=holdout_frac,
        random_state=seed,
        stratify=stratify_arg,
        shuffle=True,
    )
    return keep, holdout


def _expand_groups_to_samples(
    df: pd.DataFrame,
    group_key: str,
    sample_id_col: str,
    train_groups: np.ndarray,
    val_groups: np.ndarray,
    test_groups: np.ndarray,
) -> SplitIndices:
    """Map group-id partitions back to sorted ``sample_id`` lists for each split."""

    def sample_ids_for(group_ids: np.ndarray) -> list[str]:
        mask = df[group_key].isin(set(group_ids.tolist()))
        return sorted(df.loc[mask, sample_id_col].astype(str).tolist())

    return SplitIndices(
        train=sample_ids_for(train_groups),
        val=sample_ids_for(val_groups),
        test=sample_ids_for(test_groups),
    )


def _assert_disjoint_and_grouped(
    df: pd.DataFrame,
    group_key: str,
    sample_id_col: str,
    indices: SplitIndices,
) -> None:
    """Fail loudly if splits overlap, miss rows, or a formulation spans splits."""
    train, val, test = set(indices.train), set(indices.val), set(indices.test)
    if train & val or train & test or val & test:
        raise ValueError("Split leakage: sample_id appears in more than one split.")
    total = len(train) + len(val) + len(test)
    if total != len(df):
        raise ValueError(
            f"Split does not partition the frame: {total} split rows vs {len(df)} total rows."
        )

    # No formulation may straddle splits.
    id_to_split: dict[str, str] = {}
    for name, ids in indices.as_dict().items():
        for sid in ids:
            id_to_split[sid] = name
    split_of = df[sample_id_col].astype(str).map(id_to_split)
    per_group_splits = df.assign(_split=split_of.to_numpy()).groupby(group_key)["_split"].nunique()
    straddling = per_group_splits[per_group_splits > 1]
    if not straddling.empty:
        raise ValueError(
            f"{len(straddling)} formulation_id(s) span multiple splits, e.g. "
            f"{straddling.index[:5].tolist()}"
        )


def grouped_stratified_folds(
    df: pd.DataFrame,
    cfg: DictConfig,
    sample_ids: list[str],
    *,
    n_splits: int,
) -> list[tuple[list[str], list[str]]]:
    """Yield grouped+stratified CV folds **within** a given set of sample_ids (the train split).

    Used for development-time model comparison (EVALUATION.md §3); the test split is never passed
    here. Each fold respects formulation grouping and stratifies on the binned primary target.

    Args:
        df: The validated canonical table.
        cfg: Top-level config (``cfg.schema`` for keys/target, ``cfg.split.stratify_bins``).
        sample_ids: The subset (typically the train split) to fold over.
        n_splits: Number of CV folds.

    Returns:
        A list of ``(train_ids, val_ids)`` tuples, one per fold, as ``sample_id`` lists.
    """
    schema = cfg.schema
    group_key = str(cfg.split.group_key)
    sample_id_col = str(schema.key_columns.sample_id)
    primary_target = str(schema.targets.primary)
    n_bins = int(cfg.split.stratify_bins)

    subset = df[df[sample_id_col].astype(str).isin(set(sample_ids))].reset_index(drop=True)
    y_bins = _bin_labels(subset[primary_target].to_numpy(), n_bins)
    groups = subset[group_key].to_numpy()

    skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=int(cfg.split.seed))
    folds: list[tuple[list[str], list[str]]] = []
    for train_idx, val_idx in skf.split(subset, y_bins, groups):
        train_ids = subset.loc[train_idx, sample_id_col].astype(str).tolist()
        val_ids = subset.loc[val_idx, sample_id_col].astype(str).tolist()
        folds.append((train_ids, val_ids))
    return folds
