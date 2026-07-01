"""Leakage-safe preprocessing pipeline assembly (DATA_SPEC.md §4).

Builds a scikit-learn ``ColumnTransformer`` over the four feature groups and pairs it with an
optional, invertible target transform. **Everything is fit on the training split only** (Golden
Rule 2) and every fitted object is persisted as a bundle (Golden Rule 3, ARCHITECTURE.md §3).

Feature-group handling (DATA_SPEC.md §4):
    * Continuous (groups B, C): median imputation → scaling (``standard``|``minmax``). §4.1, §4.2.
    * Compositional (group A): the configured composition transform (``none``/``drop_one``/``clr``/
      ``ilr``). Not additionally scaled — the log-ratio already conditions it. §4.3.
    * Categorical (group D): a dedicated ``"missing"`` category then one-hot with
      ``handle_unknown="ignore"`` so an unseen category at inference maps to all-zeros rather than
      crashing. §4.4.

Target transforms (§4.5): ``none`` | ``log1p`` | ``standardize`` per target, stored so predictions
can be inverted to physical units before metrics are computed. For multi-target, ``standardize``
puts targets on a common scale so none dominates the loss; metrics are still reported in original
units.

The public surface is :class:`FeaturePipeline`, which owns both the fitted feature transformer and
the fitted target transformer and exposes the final ordered feature-column names for the manifest.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from omegaconf import DictConfig
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

from polymer_pipeline.features.composition import CompositionTransformer
from polymer_pipeline.utils.logging import get_logger

logger = get_logger(__name__)


def _continuous_columns(schema: DictConfig) -> list[str]:
    """Non-compositional numeric feature columns (groups B and C), in a stable order."""
    return list(schema.formulation_numeric.bounds.keys()) + list(schema.process.bounds.keys())


def _make_scaler(kind: str):
    if kind == "standard":
        return StandardScaler()
    if kind == "minmax":
        return MinMaxScaler()
    raise ValueError(f"Unknown scaler {kind!r}; use 'standard' or 'minmax'.")


def build_feature_transformer(cfg: DictConfig) -> ColumnTransformer:
    """Construct the (unfitted) ``ColumnTransformer`` for the feature groups.

    Column ordering in the output follows the transformer order below (continuous, composition,
    categorical); the manifest records the exact realized names after fitting.

    Args:
        cfg: Top-level config (``cfg.schema`` for column groups, ``cfg.features`` for options).

    Returns:
        An unfitted ``ColumnTransformer``. Fit it on the **training** rows only.
    """
    schema = cfg.schema
    feats = cfg.features
    continuous = _continuous_columns(schema)
    composition = list(schema.composition.columns)
    categorical = list(schema.categorical.keys())

    continuous_pipe = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy=str(feats.imputation.numeric))),
            ("scale", _make_scaler(str(feats.scaler))),
        ]
    )
    composition_pipe = Pipeline(
        steps=[
            (
                "composition",
                CompositionTransformer(
                    method=str(feats.composition_transform),
                    delta=float(feats.zero_replacement),
                ),
            )
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("continuous", continuous_pipe, continuous),
            ("composition", composition_pipe, composition),
            ("categorical", categorical_pipe, categorical),
        ],
        remainder="drop",  # keys/targets/other columns are not model features
        verbose_feature_names_out=False,
    )


@dataclass
class TargetTransform:
    """An invertible per-target transform (DATA_SPEC.md §4.5), fit on training targets only.

    ``method`` is one of ``none``|``log1p``|``standardize``. For ``standardize`` the per-target
    mean/std are stored; for ``log1p`` nothing data-dependent is stored. Always invert before
    computing metrics so numbers are reported in original physical units.
    """

    method: str
    targets: list[str]
    mean_: dict[str, float]
    std_: dict[str, float]

    @classmethod
    def fit(cls, y: pd.DataFrame, method: str) -> TargetTransform:
        if method not in {"none", "log1p", "standardize"}:
            raise ValueError(f"Unknown target_transform {method!r}.")
        targets = list(y.columns)
        mean_: dict[str, float] = {}
        std_: dict[str, float] = {}
        if method == "standardize":
            for col in targets:
                mean_[col] = float(y[col].mean())
                # Guard against a zero-variance target producing div-by-zero.
                std = float(y[col].std(ddof=0))
                std_[col] = std if std > 0 else 1.0
        return cls(method=method, targets=targets, mean_=mean_, std_=std_)

    def transform(self, y: pd.DataFrame) -> np.ndarray:
        out = y[self.targets].to_numpy(dtype=float).copy()
        if self.method == "log1p":
            return np.log1p(out)
        if self.method == "standardize":
            for j, col in enumerate(self.targets):
                out[:, j] = (out[:, j] - self.mean_[col]) / self.std_[col]
        return out

    def inverse_transform(self, y: np.ndarray) -> np.ndarray:
        out = np.asarray(y, dtype=float).copy()
        if out.ndim == 1:
            out = out.reshape(-1, 1)
        if self.method == "log1p":
            return np.expm1(out)
        if self.method == "standardize":
            for j, col in enumerate(self.targets):
                out[:, j] = out[:, j] * self.std_[col] + self.mean_[col]
        return out


class FeaturePipeline:
    """Owns the fitted feature ``ColumnTransformer`` + target transform as one bundle.

    Fit once on the training split; ``transform_features`` / ``transform_targets`` then apply the
    identical (persisted) transforms to val/test and at inference time, guaranteeing train/serving
    parity (MODEL_SPEC.md §7).
    """

    def __init__(self, cfg: DictConfig) -> None:
        self.cfg = cfg
        self.feature_transformer: ColumnTransformer = build_feature_transformer(cfg)
        self.target_transform: TargetTransform | None = None
        self.feature_names_: list[str] = []
        self.active_targets_: list[str] = list(cfg.data.targets)

    def fit(self, train_df: pd.DataFrame) -> FeaturePipeline:
        """Fit feature + target transforms on the **training** rows only (Golden Rule 2)."""
        self.feature_transformer.fit(train_df)
        self.feature_names_ = list(self.feature_transformer.get_feature_names_out())
        y_train = train_df[self.active_targets_]
        self.target_transform = TargetTransform.fit(
            y_train, method=str(self.cfg.features.target_transform)
        )
        logger.info(
            "Fitted feature pipeline on %d train rows -> %d feature columns; target_transform=%s",
            len(train_df),
            len(self.feature_names_),
            self.target_transform.method,
        )
        return self

    def transform_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform any split's features with the fitted transformer (never re-fit)."""
        self._check_fitted()
        matrix = self.feature_transformer.transform(df)
        return pd.DataFrame(matrix, columns=self.feature_names_, index=df.index)

    def transform_targets(self, df: pd.DataFrame) -> np.ndarray:
        """Apply the fitted target transform (returns an array shaped (n, n_targets))."""
        self._check_fitted()
        assert self.target_transform is not None
        return self.target_transform.transform(df)

    def inverse_transform_targets(self, y: np.ndarray) -> np.ndarray:
        """Invert target predictions back to physical units (for metrics/reporting)."""
        self._check_fitted()
        assert self.target_transform is not None
        return self.target_transform.inverse_transform(y)

    def _check_fitted(self) -> None:
        if not self.feature_names_ or self.target_transform is None:
            raise RuntimeError("FeaturePipeline must be fit before transform.")
