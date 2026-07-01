"""Centralized seeding for reproducibility (Golden Rule 4; ENGINEERING_STANDARDS.md §4).

One seed flows from config through :func:`seed_everything` to Python ``random``, NumPy's
legacy global RNG, and ``torch`` (CPU + CUDA). Two runs with the same config + seed must
match within the documented tolerance.

Note on the synthetic generator: :mod:`polymer_pipeline.data.generate` deliberately uses a
*local* ``numpy.random.Generator`` (``default_rng(seed)``) rather than the global RNG, so
its data stream is isolated and independent of any global state. :func:`seed_everything`
governs the training/inference paths where library internals read the global RNGs.
"""

from __future__ import annotations

import os
import random

import numpy as np

from polymer_pipeline.utils.logging import get_logger

logger = get_logger(__name__)


def seed_everything(seed: int, *, deterministic_torch: bool = True) -> int:
    """Seed all global RNGs the pipeline relies on.

    Seeds ``PYTHONHASHSEED``, Python ``random``, NumPy's legacy global RNG, and (if
    installed) ``torch`` on CPU and CUDA. Optionally requests deterministic torch
    algorithms; where an op has no deterministic implementation this is downgraded to a
    warning rather than failing the run (the residual nondeterminism is the "tolerance"
    referenced in the specs).

    Args:
        seed: The global seed (typically ``cfg.seed``).
        deterministic_torch: If True, enable cuDNN-deterministic and
            ``torch.use_deterministic_algorithms`` where available.

    Returns:
        The seed, for convenient chaining/logging.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic_torch:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            try:
                torch.use_deterministic_algorithms(True)
            except Exception as exc:  # pragma: no cover - depends on op/backend availability
                logger.warning(
                    "Could not enable fully deterministic torch algorithms: %s. "
                    "Results remain reproducible within documented tolerance.",
                    exc,
                )
    except ImportError:  # pragma: no cover - torch is a core dep but keep seeding usable without it
        logger.debug("torch not installed; seeded random + numpy only.")

    logger.debug("Seeded all RNGs with seed=%d", seed)
    return seed
