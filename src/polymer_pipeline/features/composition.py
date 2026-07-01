r"""Compositional-data transforms for the formulation fraction group (DATA_SPEC.md §3).

Compositional features carry a **closure constraint** (they sum to a constant), so they are
linearly dependent and live on a simplex, not in ordinary Euclidean space. Feeding them raw
creates perfect multicollinearity that distorts linear models and gradient behavior. This module
provides a configurable transform, implemented as a scikit-learn transformer so fit/transform
semantics and persistence are clean and it drops straight into a ``ColumnTransformer``.

Transforms (select via ``method``):
    * ``none``     — pass the raw fractions through (acceptable for tree baselines, which tolerate
                     collinearity).
    * ``drop_one`` — drop one component to remove the exact linear dependence (simplest fix for
                     linear models).
    * ``clr``      — centered log-ratio: ``clr(x)_i = ln(x_i) − mean_j ln(x_j)``. Maps the simplex
                     to a space where linear methods behave; output has one column per input.
    * ``ilr``      — isometric log-ratio: coordinates in an orthonormal (Helmert) basis on the
                     simplex; removes the singular covariance. Output has ``D − 1`` columns.

Zero handling: ``clr``/``ilr`` require strictly positive parts because ``ln(0)`` is undefined, so
a **multiplicative replacement** of zeros by a small ``delta`` is applied and the composition is
renormalized. ``delta`` is recorded in the feature manifest (DATA_SPEC.md §3, §4.6).

Statelessness note: every transform here is a deterministic function of a single row's parts (no
statistics learned from the data), so ``fit`` only records column structure. Fitting on train and
transforming val/test is therefore trivially leakage-free — but the class still honors the
fit/transform contract so it composes with the rest of the pipeline and asserts input shape.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

VALID_METHODS = ("none", "drop_one", "clr", "ilr")


def _multiplicative_replacement(parts: np.ndarray, delta: float) -> np.ndarray:
    """Replace zeros with ``delta`` and renormalize rows to preserve the constant sum.

    Classic multiplicative (a.k.a. simple) replacement for compositional zeros: zeros become
    ``delta``, non-zeros are scaled by ``(1 − delta * n_zeros)`` per row so the row still sums to
    its original total. Input rows are assumed already closed (sum ~1); output rows sum to 1.
    """
    parts = np.asarray(parts, dtype=float)
    out = parts.copy()
    zero_mask = out <= 0.0
    n_zeros = zero_mask.sum(axis=1, keepdims=True)
    # Scale the non-zero mass down to make room for the delta placed in each zero cell.
    scale = 1.0 - delta * n_zeros
    out = np.where(zero_mask, delta, out * scale)
    # Renormalize defensively so each row sums to exactly 1 despite floating point.
    row_sums = out.sum(axis=1, keepdims=True)
    return out / row_sums


def _helmert_basis(d: int) -> np.ndarray:
    """Return the (D-1, D) orthonormal Helmert contrast basis used for the ilr transform.

    Row ``i`` (0-indexed) contrasts the first ``i+1`` parts against part ``i+2``. Rows are
    orthonormal, so the resulting coordinates have identity covariance structure on the simplex.
    """
    rows = []
    for i in range(1, d):
        row = np.zeros(d)
        row[:i] = 1.0 / i
        row[i] = -1.0
        # Normalize to unit length with the standard ilr scaling factor sqrt(i / (i + 1)).
        row *= np.sqrt(i / (i + 1.0))
        rows.append(row)
    return np.asarray(rows)


class CompositionTransformer(BaseEstimator, TransformerMixin):
    """Sklearn transformer applying a compositional transform to the fraction columns.

    Parameters
    ----------
    method:
        One of :data:`VALID_METHODS`.
    delta:
        Multiplicative zero-replacement value for log-ratio transforms (ignored for
        ``none``/``drop_one``). Recorded in the manifest.
    drop_index:
        Which component to drop for ``drop_one`` (default the last).

    The transformer is fit on the **training** fractions only (per Golden Rule 2), though it learns
    no data-dependent statistics; ``fit`` records the input dimension for shape assertions and
    computes the ilr basis. ``get_feature_names_out`` reports the output column names so the
    manifest and the ``ColumnTransformer`` stay consistent.
    """

    def __init__(self, method: str = "clr", *, delta: float = 1e-6, drop_index: int = -1) -> None:
        self.method = method
        self.delta = delta
        self.drop_index = drop_index

    def fit(self, X: np.ndarray, y: object = None) -> CompositionTransformer:
        if self.method not in VALID_METHODS:
            raise ValueError(f"Unknown composition method {self.method!r}; valid: {VALID_METHODS}")
        X = np.asarray(X, dtype=float)
        self.n_features_in_ = X.shape[1]
        if self.method == "ilr":
            if self.n_features_in_ < 2:
                raise ValueError("ilr requires at least 2 composition components.")
            self.basis_ = _helmert_basis(self.n_features_in_)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        self._check_fitted()
        X = np.asarray(X, dtype=float)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"CompositionTransformer expected {self.n_features_in_} columns, got {X.shape[1]}."
            )
        if self.method == "none":
            return X
        if self.method == "drop_one":
            return np.delete(X, self.drop_index, axis=1)
        # Log-ratio transforms: replace zeros, take logs.
        repl = _multiplicative_replacement(X, self.delta)
        log_parts = np.log(repl)
        if self.method == "clr":
            return log_parts - log_parts.mean(axis=1, keepdims=True)
        # ilr: project centered log-ratios onto the orthonormal basis.
        return log_parts @ self.basis_.T

    def get_feature_names_out(self, input_features: list[str] | None = None) -> np.ndarray:
        """Return output column names for the manifest (DATA_SPEC.md §4.6)."""
        self._check_fitted()
        names = (
            list(input_features)
            if input_features is not None
            else [f"comp{i}" for i in range(self.n_features_in_)]
        )
        if self.method == "none":
            return np.asarray(names)
        if self.method == "drop_one":
            return np.asarray([n for i, n in enumerate(names) if i != self.drop_index % len(names)])
        if self.method == "clr":
            return np.asarray([f"clr_{n}" for n in names])
        return np.asarray([f"ilr_{i}" for i in range(self.n_features_in_ - 1)])

    def _check_fitted(self) -> None:
        if not hasattr(self, "n_features_in_"):
            raise RuntimeError("CompositionTransformer must be fit before transform.")
