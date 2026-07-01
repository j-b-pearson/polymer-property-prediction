"""Feature-building orchestrator (DATA_SPEC.md §4; ARCHITECTURE.md phases [1]–[3]).

Ties the data stages together into the Phase-1 deliverable:

    load → validate → split → fit-transform (TRAIN only) → persist bundle + manifest + splits

The fitted preprocessing bundle (feature pipeline) and the feature manifest are written to
``artifacts/preprocess/<config_hash>/``; split indices go to ``data/interim/splits/``. Fitting
happens on the **training split only** (Golden Rule 2); the test split is used solely to *apply*
the persisted transform (never to fit), and its indices are written once and treated as read-only
outside ``evaluate.py`` (Golden Rule 1).

Runnable as ``python -m polymer_pipeline.data.build_features`` with Hydra overrides.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from omegaconf import DictConfig, OmegaConf

from polymer_pipeline.data.load import load_canonical
from polymer_pipeline.data.splits import SplitIndices, make_splits
from polymer_pipeline.data.validate import validate_dataframe
from polymer_pipeline.features.manifest import build_manifest, write_manifest
from polymer_pipeline.features.pipeline import FeaturePipeline
from polymer_pipeline.utils.io import config_hash, ensure_dir, resolve_path, save_json, save_pickle
from polymer_pipeline.utils.logging import configure_logging, get_logger

logger = get_logger(__name__)

PIPELINE_FILENAME = "feature_pipeline.joblib"
SPLITS_FILENAME = "splits.json"


@dataclass
class BuildArtifacts:
    """Paths produced by a build, returned for programmatic use and testing."""

    preprocess_dir: Path
    pipeline_path: Path
    manifest_path: Path
    splits_path: Path
    config_hash: str
    split_sizes: dict[str, int]


def _persist_splits(indices: SplitIndices, output_dir: str | Path, config_hash_value: str) -> Path:
    """Write split ``sample_id`` lists to JSON (test indices isolated but recorded once)."""
    directory = ensure_dir(output_dir)
    path = directory / SPLITS_FILENAME
    payload = {"config_hash": config_hash_value, **indices.as_dict()}
    save_json(payload, path)
    return path


def build_features(cfg: DictConfig) -> BuildArtifacts:
    """Run the full validate→split→fit-transform→persist flow and return artifact paths.

    Args:
        cfg: The **top-level** config (data/schema/validation/features/split/build/paths).

    Returns:
        A :class:`BuildArtifacts` describing everything written.
    """
    cfg_hash = config_hash(cfg)

    # 1) Load the canonical raw table (synthetic output by default; real via load.py/config).
    raw = load_canonical(cfg)

    # 2) Validate the data contract (clip policy handles the synthetic outliers; §2).
    validated, report = validate_dataframe(cfg=cfg, df=raw)

    # 3) Grouped + stratified split; persist indices (test isolated). (§5)
    indices = make_splits(validated, cfg)
    splits_path = _persist_splits(indices, cfg.split.output_dir, cfg_hash)

    # 4) Fit preprocessing on the TRAIN split ONLY, then transform each split. (§4, Golden Rule 2)
    train_df = validated[validated[str(cfg.schema.key_columns.sample_id)].isin(set(indices.train))]
    pipeline = FeaturePipeline(cfg).fit(train_df)

    # 5) Persist the fitted bundle + manifest to artifacts/preprocess/<hash>/. (Golden Rule 3)
    preprocess_dir = ensure_dir(Path(resolve_path(cfg.paths.preprocess_dir)) / cfg_hash)
    pipeline_path = save_pickle(pipeline, preprocess_dir / PIPELINE_FILENAME)
    manifest = build_manifest(pipeline, cfg_hash)
    manifest_path = write_manifest(manifest, preprocess_dir)

    logger.info(
        "Build complete: hash=%s, %d feature columns, splits=%s -> %s",
        cfg_hash,
        manifest.input_dim,
        indices.sizes(),
        preprocess_dir,
    )
    # Missingness summary is useful downstream (dataset summary in the eval report).
    logger.debug("Per-column missing fraction: %s", report.missing_fraction)

    return BuildArtifacts(
        preprocess_dir=preprocess_dir,
        pipeline_path=pipeline_path,
        manifest_path=manifest_path,
        splits_path=splits_path,
        config_hash=cfg_hash,
        split_sizes=indices.sizes(),
    )


def load_split_frame(cfg: DictConfig, split: str) -> pd.DataFrame:
    """Load one split's rows from the validated raw table using persisted indices.

    ``split`` is one of ``"train"|"val"|"test"``. **Loading ``"test"`` is reserved for
    ``evaluate.py``** (Golden Rule 1); this helper exists mainly for train/val consumers and tests.
    """
    from polymer_pipeline.utils.io import load_json

    splits_payload = load_json(Path(resolve_path(cfg.split.output_dir)) / SPLITS_FILENAME)
    if split not in {"train", "val", "test"}:
        raise ValueError(f"Unknown split {split!r}; expected train|val|test.")
    ids = set(splits_payload[split])
    raw = load_canonical(cfg)
    validated, _ = validate_dataframe(cfg=cfg, df=raw)
    sample_id_col = str(cfg.schema.key_columns.sample_id)
    return validated[validated[sample_id_col].isin(ids)].reset_index(drop=True)


def _main(cfg: DictConfig) -> None:
    """Hydra entry-point body."""
    configure_logging()
    logger.debug("Resolved config:\n%s", OmegaConf.to_yaml(cfg, resolve=True))
    build_features(cfg)


def main() -> None:
    """Console/`python -m` entry point wrapping :func:`_main` with Hydra config composition."""
    import hydra

    hydra.main(version_base=None, config_path="../../../configs", config_name="config")(_main)()


if __name__ == "__main__":
    main()
