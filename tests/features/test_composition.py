"""Tests for compositional transforms (DATA_SPEC.md §3)."""

from __future__ import annotations

import numpy as np
import pytest

from polymer_pipeline.features.composition import CompositionTransformer


@pytest.fixture()
def compositions() -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.dirichlet(np.ones(5), size=20)


def test_none_is_identity(compositions) -> None:
    t = CompositionTransformer(method="none").fit(compositions)
    assert np.allclose(t.transform(compositions), compositions)


def test_drop_one_removes_a_column(compositions) -> None:
    t = CompositionTransformer(method="drop_one").fit(compositions)
    out = t.transform(compositions)
    assert out.shape[1] == compositions.shape[1] - 1


def test_clr_rows_sum_to_zero(compositions) -> None:
    """The defining property of the centered log-ratio: coordinates sum to zero per row."""
    t = CompositionTransformer(method="clr").fit(compositions)
    out = t.transform(compositions)
    assert out.shape == compositions.shape
    assert np.allclose(out.sum(axis=1), 0.0, atol=1e-9)


def test_ilr_has_d_minus_one_columns(compositions) -> None:
    t = CompositionTransformer(method="ilr").fit(compositions)
    out = t.transform(compositions)
    assert out.shape[1] == compositions.shape[1] - 1


def test_log_ratio_handles_zeros(compositions) -> None:
    """Multiplicative zero replacement keeps clr/ilr finite on compositions containing a zero."""
    X = compositions.copy()
    X[0, 0] = 0.0
    X[0] = X[0] / X[0].sum()  # renormalize
    for method in ("clr", "ilr"):
        out = CompositionTransformer(method=method).fit(compositions).transform(X)
        assert np.isfinite(out).all()


def test_transform_is_stateless_across_fit_subset(compositions) -> None:
    """clr/ilr are per-row functions: the result does not depend on which rows were fit."""
    for method in ("clr", "ilr"):
        full = CompositionTransformer(method=method).fit(compositions)
        subset = CompositionTransformer(method=method).fit(compositions[:5])
        assert np.allclose(full.transform(compositions[10:]), subset.transform(compositions[10:]))


def test_feature_names_match_output_width(compositions) -> None:
    names_in = ["a", "b", "c", "d", "e"]
    for method in ("none", "drop_one", "clr", "ilr"):
        t = CompositionTransformer(method=method).fit(compositions)
        out = t.transform(compositions)
        names = t.get_feature_names_out(names_in)
        assert len(names) == out.shape[1]


def test_unknown_method_raises(compositions) -> None:
    with pytest.raises(ValueError, match="Unknown composition method"):
        CompositionTransformer(method="nonsense").fit(compositions)


def test_transform_before_fit_raises(compositions) -> None:
    with pytest.raises(RuntimeError, match="must be fit"):
        CompositionTransformer(method="clr").transform(compositions)


def test_wrong_width_raises(compositions) -> None:
    t = CompositionTransformer(method="clr").fit(compositions)
    with pytest.raises(ValueError, match="expected 5 columns"):
        t.transform(compositions[:, :4])
