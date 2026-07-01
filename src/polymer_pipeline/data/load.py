"""Real-data loader mapping a source CSV/Parquet to the canonical schema (DATA_SPEC.md §7).

This is the seam for decision D2 (synthetic → real). The generator and the real path share the
same downstream contract, so swapping in a real dataset is a config change plus this small loader.
To onboard a real file the owner provides (DATA_SPEC.md §7): the file, a column dictionary, the
target column(s), the grouping key, and physical bounds for ``schema.yaml``.

The default build path uses the synthetic generator's output directly and does not call this
module; it exists so that pointing ``cfg.build.raw_path`` at a real file — with an optional
``cfg.build.column_map`` and ``cfg.build.data_source`` — flips D2 cleanly. Kept intentionally
small (a "stub" per ROADMAP Phase 1) while preserving the canonical-schema contract.
"""

from __future__ import annotations

import pandas as pd
from omegaconf import DictConfig

from polymer_pipeline.utils.io import read_dataframe
from polymer_pipeline.utils.logging import get_logger

logger = get_logger(__name__)


def load_canonical(cfg: DictConfig) -> pd.DataFrame:
    """Load the raw table named by ``cfg.build.raw_path`` and map it to the canonical schema.

    Steps:
        1. Read the file (Parquet/CSV inferred from the suffix).
        2. Apply ``cfg.build.column_map`` (source→canonical renames) if present.
        3. Ensure a ``data_source`` column exists, defaulting to ``cfg.build.data_source`` (or
           ``"real"``) so provenance is always recorded (never overwrites an existing value).

    Args:
        cfg: Top-level config; reads ``cfg.build`` and ``cfg.schema.key_columns.data_source``.

    Returns:
        A DataFrame in canonical column names. Validation is performed separately by
        ``data/validate.py`` (kept as distinct stages so each is independently testable).
    """
    build = cfg.build
    df = read_dataframe(build.raw_path)
    logger.info("Loaded raw table from %s: shape=%s", build.raw_path, df.shape)

    column_map = build.get("column_map", None) if hasattr(build, "get") else None
    if column_map:
        df = df.rename(columns={str(k): str(v) for k, v in column_map.items()})
        logger.info("Applied column_map rename for %d columns.", len(column_map))

    data_source_col = str(cfg.schema.key_columns.data_source)
    if data_source_col not in df.columns:
        default_source = str(build.get("data_source", "real")) if hasattr(build, "get") else "real"
        df[data_source_col] = default_source
        logger.info(
            "No %r column present; defaulting provenance to %r.", data_source_col, default_source
        )

    return df
