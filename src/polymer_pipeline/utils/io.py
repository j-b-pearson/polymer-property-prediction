"""Artifact and configuration I/O helpers (ENGINEERING_STANDARDS.md §5, §6).

This module isolates filesystem access from the pure transformation logic elsewhere in the
package. Phase 0 uses a small surface (project-root resolution, stable config hashing,
DataFrame read/write, JSON read/write); later phases extend it for the preprocessing bundle
and run directories.

The config hash is the linkage that ties a model to the exact preprocessing artifacts it was
trained with (ARCHITECTURE.md §3): it is a stable digest of the fully-resolved config.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

# Package file lives at src/polymer_pipeline/utils/io.py; the repository root is four
# parents up (io.py -> utils -> polymer_pipeline -> src -> repo root).
_REPO_ROOT = Path(__file__).resolve().parents[3]


def project_root() -> Path:
    """Return the repository root as an absolute path.

    Resolved from this file's location (not the process cwd), so paths stay correct even
    when Hydra changes the working directory for a run (ARCHITECTURE.md §4).
    """
    return _REPO_ROOT


def resolve_path(path: str | Path) -> Path:
    """Resolve ``path`` to an absolute path, anchoring relative paths at the repo root.

    Lets configs express locations like ``data/raw`` and have them land deterministically
    under the project, independent of the current working directory.
    """
    p = Path(path)
    return p if p.is_absolute() else (_REPO_ROOT / p)


def ensure_dir(path: str | Path) -> Path:
    """Create ``path`` (and parents) as a directory if missing; return it resolved."""
    resolved = resolve_path(path)
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def config_hash(cfg: Any, *, length: int = 8) -> str:
    """Return a short, stable hash of a fully-resolved config.

    Accepts an OmegaConf ``DictConfig`` (resolved to a container), a plain mapping, or any
    JSON-serializable object. The digest is deterministic across runs and processes for
    equal configs, and is order-insensitive for mappings, so it is safe as an artifact key.

    Args:
        cfg: The configuration to hash (typically the resolved run config).
        length: Number of leading hex characters to keep.

    Returns:
        The first ``length`` characters of the SHA-1 hex digest.
    """
    payload = _to_plain_container(cfg)
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    digest = hashlib.sha1(canonical.encode("utf-8")).hexdigest()
    return digest[:length]


def make_run_id(cfg: Any, *, timestamp: str) -> str:
    """Compose a stable ``run_id`` from a timestamp and the config hash.

    The timestamp is supplied by the caller (e.g. from Hydra's run metadata) rather than
    read from the clock here, so run identity is reproducible in tests.

    Args:
        cfg: The resolved run config (hashed for the suffix).
        timestamp: A caller-provided timestamp string, e.g. ``"2026-07-01_14-15-00"``.

    Returns:
        ``"<timestamp>_<config_hash>"``.
    """
    return f"{timestamp}_{config_hash(cfg)}"


def write_dataframe(df: pd.DataFrame, path: str | Path) -> Path:
    """Write ``df`` to ``path``; format inferred from the suffix (``.parquet`` or ``.csv``).

    Parents are created as needed. Parquet uses the pyarrow engine (a core dependency) and
    does not write the index; CSV likewise omits the index.

    Returns:
        The resolved path written.
    """
    resolved = resolve_path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    suffix = resolved.suffix.lower()
    if suffix == ".parquet":
        df.to_parquet(resolved, engine="pyarrow", index=False)
    elif suffix == ".csv":
        df.to_csv(resolved, index=False)
    else:
        raise ValueError(
            f"Unsupported dataframe suffix {suffix!r} for {resolved}; use .parquet or .csv."
        )
    return resolved


def read_dataframe(path: str | Path) -> pd.DataFrame:
    """Read a DataFrame from ``path``; format inferred from the suffix.

    Raises:
        FileNotFoundError: If the file does not exist (with the offending path in the message).
        ValueError: If the suffix is not ``.parquet`` or ``.csv``.
    """
    resolved = resolve_path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"No such data file: {resolved}")
    suffix = resolved.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(resolved, engine="pyarrow")
    if suffix == ".csv":
        return pd.read_csv(resolved)
    raise ValueError(
        f"Unsupported dataframe suffix {suffix!r} for {resolved}; use .parquet or .csv."
    )


def save_pickle(obj: Any, path: str | Path) -> Path:
    """Persist a fitted object (e.g. an sklearn pipeline) via joblib; return the resolved path.

    Used for the preprocessing bundle so training and inference apply identical transforms
    (ARCHITECTURE.md §3, MODEL_SPEC.md §7).
    """
    import joblib

    resolved = resolve_path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, resolved)
    return resolved


def load_pickle(path: str | Path) -> Any:
    """Load a joblib-persisted object.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    import joblib

    resolved = resolve_path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"No such artifact file: {resolved}")
    return joblib.load(resolved)


def save_json(obj: Any, path: str | Path, *, indent: int = 2) -> Path:
    """Serialize ``obj`` to JSON at ``path`` (parents created); return the resolved path."""
    resolved = resolve_path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    with resolved.open("w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=indent, sort_keys=True, default=str)
    return resolved


def load_json(path: str | Path) -> Any:
    """Load JSON from ``path``.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    resolved = resolve_path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"No such JSON file: {resolved}")
    with resolved.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _to_plain_container(cfg: Any) -> Any:
    """Convert an OmegaConf config (or mapping) to a plain, JSON-serializable container.

    Falls back to returning the object unchanged if it is not an OmegaConf type, so the
    helper works for dicts/lists in tests without importing OmegaConf eagerly at call sites.
    """
    try:
        from omegaconf import DictConfig, ListConfig, OmegaConf

        if isinstance(cfg, DictConfig | ListConfig):
            return OmegaConf.to_container(cfg, resolve=True)
    except ImportError:  # pragma: no cover - omegaconf is a core dep
        pass
    return cfg
