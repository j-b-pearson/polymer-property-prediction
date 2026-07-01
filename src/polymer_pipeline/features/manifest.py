"""Feature manifest read/write (DATA_SPEC.md §4.6, MODEL_SPEC.md §7).

The ``feature_manifest.json`` is the contract that binds a trained model to the exact
preprocessing that produced its inputs. It records the ordered final feature columns, which
transform produced each group, the composition transform's basis/δ, the target transform, and a
**config hash** tying the manifest to the training config. At model load time the code asserts the
manifest's ``input_dim`` and feature order match the checkpoint's expectations; a mismatch is a
hard error, never a silent reshape (MODEL_SPEC.md §7). Serving reuses this to build inputs in the
identical column order (ARCHITECTURE.md §3, DEPLOYMENT.md §1).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from polymer_pipeline.features.pipeline import FeaturePipeline
from polymer_pipeline.utils.io import load_json, save_json

MANIFEST_FILENAME = "feature_manifest.json"
MANIFEST_VERSION = 1


@dataclass
class FeatureManifest:
    """Serializable description of a fitted preprocessing pipeline.

    Attributes:
        feature_names: Final ordered feature-column names (defines ``input_dim`` = ``len``).
        input_dim: Number of feature columns (asserted against the model at load time).
        continuous_columns / composition_columns / categorical_columns: Source column groups.
        composition_transform / composition_delta: Which log-ratio (if any) and its zero-δ.
        scaler / numeric_imputation / categorical_encoding: Preprocessing choices (provenance).
        target_transform / active_targets: Target handling and the predicted target order.
        target_transform_state: Fitted per-target params (e.g. standardize mean/std) for inversion.
        config_hash: Hash of the resolved training config (the model↔preprocess linkage).
        manifest_version: Schema version for forward-compatible reads.
    """

    feature_names: list[str]
    input_dim: int
    continuous_columns: list[str]
    composition_columns: list[str]
    categorical_columns: list[str]
    composition_transform: str
    composition_delta: float
    scaler: str
    numeric_imputation: str
    categorical_encoding: str
    target_transform: str
    active_targets: list[str]
    target_transform_state: dict[str, Any] = field(default_factory=dict)
    config_hash: str = ""
    manifest_version: int = MANIFEST_VERSION


def build_manifest(pipeline: FeaturePipeline, config_hash: str) -> FeatureManifest:
    """Assemble a :class:`FeatureManifest` from a fitted :class:`FeaturePipeline`.

    Args:
        pipeline: A **fitted** feature pipeline (its transforms define the manifest).
        config_hash: Hash of the resolved training config (see ``utils.io.config_hash``).

    Returns:
        A fully-populated manifest ready to persist.

    Raises:
        RuntimeError: If ``pipeline`` is not fitted.
    """
    if not pipeline.feature_names_ or pipeline.target_transform is None:
        raise RuntimeError("Cannot build a manifest from an unfitted FeaturePipeline.")

    cfg = pipeline.cfg
    schema = cfg.schema
    feats = cfg.features
    tt = pipeline.target_transform

    target_state: dict[str, Any] = {"method": tt.method}
    if tt.method == "standardize":
        target_state["mean"] = tt.mean_
        target_state["std"] = tt.std_

    return FeatureManifest(
        feature_names=list(pipeline.feature_names_),
        input_dim=len(pipeline.feature_names_),
        continuous_columns=(
            list(schema.formulation_numeric.bounds.keys()) + list(schema.process.bounds.keys())
        ),
        composition_columns=list(schema.composition.columns),
        categorical_columns=list(schema.categorical.keys()),
        composition_transform=str(feats.composition_transform),
        composition_delta=float(feats.zero_replacement),
        scaler=str(feats.scaler),
        numeric_imputation=str(feats.imputation.numeric),
        categorical_encoding=str(feats.categorical_encoding),
        target_transform=str(feats.target_transform),
        active_targets=list(pipeline.active_targets_),
        target_transform_state=target_state,
        config_hash=config_hash,
    )


def write_manifest(manifest: FeatureManifest, directory: str | Path) -> Path:
    """Write the manifest as JSON into ``directory``; return the file path."""
    path = Path(directory) / MANIFEST_FILENAME
    save_json(asdict(manifest), path)
    return path


def read_manifest(directory: str | Path) -> FeatureManifest:
    """Load a manifest from ``directory`` (expects :data:`MANIFEST_FILENAME`).

    Raises:
        FileNotFoundError: If the manifest file is absent.
    """
    path = Path(directory) / MANIFEST_FILENAME
    payload = load_json(path)
    return FeatureManifest(**payload)


def assert_manifest_matches_model(manifest: FeatureManifest, model_input_dim: int) -> None:
    """Assert a model's expected input dimension matches the manifest (MODEL_SPEC.md §7).

    Raises:
        ValueError: If dimensions disagree — a hard error, never a silent reshape.
    """
    if manifest.input_dim != model_input_dim:
        raise ValueError(
            f"Manifest/model mismatch: manifest input_dim={manifest.input_dim} but model expects "
            f"{model_input_dim}. The checkpoint and preprocessing bundle are incompatible."
        )
