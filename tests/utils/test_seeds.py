"""Tests for utils.seeds.seed_everything determinism."""

from __future__ import annotations

import random

import numpy as np

from polymer_pipeline.utils.seeds import seed_everything


def test_seed_everything_makes_numpy_reproducible() -> None:
    """Seeding then drawing produces the same NumPy sequence twice."""
    seed_everything(123)
    first = np.random.rand(5)
    seed_everything(123)
    second = np.random.rand(5)
    np.testing.assert_array_equal(first, second)


def test_seed_everything_makes_random_reproducible() -> None:
    """Seeding then drawing produces the same Python-random sequence twice."""
    seed_everything(7)
    first = [random.random() for _ in range(5)]
    seed_everything(7)
    second = [random.random() for _ in range(5)]
    assert first == second


def test_seed_everything_returns_seed() -> None:
    assert seed_everything(99) == 99


def test_seed_everything_torch_reproducible() -> None:
    """If torch is present, seeding makes its RNG reproducible too."""
    import torch

    seed_everything(2024)
    a = torch.rand(4)
    seed_everything(2024)
    b = torch.rand(4)
    assert torch.equal(a, b)
