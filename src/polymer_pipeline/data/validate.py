"""Data-contract validation (DATA_SPEC.md §2).

Validation is a **hard gate**: malformed data fails loudly with an actionable message (the
offending column / ``sample_id`` / value), never silently passes. All checks are driven by the
schema config (``configs/data/schema.yaml``) so bounds and domains are not hardcoded
(Golden Rule 6).

Checks (DATA_SPEC.md §2):
    1. Required columns present with the expected dtype family.
    2. Compositional closure: group-A columns sum to ``closure_total`` within ``closure_tol``.
    3. Physical bounds: every numeric column within its configured ``[min, max]``.
    4. Categorical domains: values within the known allowed set.
    5. Target sanity: configured targets present, finite, within physical bounds.
    6. Missingness: per-column missing fraction below a configured threshold.
    7. Duplicates: exact-duplicate rows and duplicate ``sample_id`` flagged.

The public entry point is :func:`validate_dataframe`, which aggregates all failures and raises a
single :class:`DataValidationError` listing them, so a user sees every problem at once rather
than fixing them one run at a time.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from omegaconf import DictConfig

from polymer_pipeline.utils.logging import get_logger

logger = get_logger(__name__)

# How many offending ids/values to include in an error message before truncating.
_MAX_REPORTED = 10


class DataValidationError(ValueError):
    """Raised when a DataFrame violates the data contract. Message lists every failure."""


@dataclass
class ValidationReport:
    """Structured result of validation: the failures found and a per-column missingness map.

    An empty ``errors`` list means the frame satisfies the contract. ``missing_fraction`` is
    reported for every checked numeric/categorical column (useful for the dataset summary in the
    evaluation report), independent of whether it exceeded the threshold.
    """

    errors: list[str] = field(default_factory=list)
    missing_fraction: dict[str, float] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors


def _numeric_bounds(schema: DictConfig) -> dict[str, tuple[float, float]]:
    """Collect every numeric column's ``[min, max]`` from the schema (groups A/B/C)."""
    bounds: dict[str, tuple[float, float]] = {}
    for col, pair in schema.composition.bounds.items():
        bounds[col] = (float(pair[0]), float(pair[1]))
    for col, pair in schema.formulation_numeric.bounds.items():
        bounds[col] = (float(pair[0]), float(pair[1]))
    for col, pair in schema.process.bounds.items():
        bounds[col] = (float(pair[0]), float(pair[1]))
    return bounds


def _truncate(items: list) -> str:
    """Render a list of offending items for an error message, truncating if long."""
    shown = [str(x) for x in items[:_MAX_REPORTED]]
    suffix = "" if len(items) <= _MAX_REPORTED else f" … (+{len(items) - _MAX_REPORTED} more)"
    return ", ".join(shown) + suffix


def _sample_ids_for_mask(df: pd.DataFrame, mask: pd.Series, id_col: str) -> list:
    """Return the ``sample_id`` values where ``mask`` is True (or the positional index)."""
    if id_col in df.columns:
        return df.loc[mask, id_col].tolist()
    return df.index[mask].tolist()


def validate_dataframe(
    df: pd.DataFrame,
    cfg: DictConfig,
    *,
    require_targets: bool = True,
    on_out_of_bounds: str | None = None,
) -> tuple[pd.DataFrame, ValidationReport]:
    """Validate ``df`` against the schema; raise :class:`DataValidationError` if it fails.

    Physical-bounds violations (DATA_SPEC.md §2 check 3) are handled per ``on_out_of_bounds``:
    ``"error"`` fails loudly; ``"clip"`` clamps the offending numeric values to their bounds,
    logs a warning, and returns the corrected frame. The synthetic path uses ``"clip"`` because
    the generator deliberately injects out-of-range outliers (DATA_SPEC.md §6). All other checks
    are always hard failures. Failures are aggregated so the caller sees every problem at once.

    Args:
        df: The raw canonical table to check. Not mutated; a copy is returned.
        cfg: The **top-level** config; ``cfg.schema`` holds the data contract, ``cfg.data`` the
            active target list, and ``cfg.validation`` the policy (bounds handling + missingness
            threshold).
        require_targets: If True (training), configured targets must be present and sane. Set
            False for an inference payload that carries no labels.
        on_out_of_bounds: Override for the bounds policy (``"error"`` | ``"clip"``); defaults to
            ``cfg.validation.on_out_of_bounds`` or ``"error"`` if unset.

    Returns:
        ``(validated_df, report)`` — the frame (clipped in-bounds if that policy is active) and a
        :class:`ValidationReport`. Only returned when the frame passes; otherwise this raises.

    Raises:
        DataValidationError: If any contract check fails; the message enumerates all failures.
    """
    schema = cfg.schema
    report = ValidationReport()
    out_df = df.copy()

    validation_cfg = cfg.validation if "validation" in cfg and cfg.validation is not None else None
    # Threshold for the missingness gate (configurable; default 20%).
    max_missing = 0.20
    bounds_policy = "error"
    if validation_cfg is not None:
        max_missing = float(validation_cfg.get("max_missing_fraction", max_missing))
        bounds_policy = str(validation_cfg.get("on_out_of_bounds", bounds_policy))
    if on_out_of_bounds is not None:
        bounds_policy = on_out_of_bounds
    if bounds_policy not in {"error", "clip"}:
        raise ValueError(f"on_out_of_bounds must be 'error' or 'clip', got {bounds_policy!r}")

    id_col = str(schema.key_columns.formulation_id)
    sample_id_col = str(schema.key_columns.sample_id)
    numeric_bounds = _numeric_bounds(schema)
    categorical_domains = {k: list(v) for k, v in schema.categorical.items()}
    target_bounds = {k: (float(v[0]), float(v[1])) for k, v in schema.targets.bounds.items()}
    active_targets = list(cfg.data.targets) if "data" in cfg and "targets" in cfg.data else []

    # --- Check 1: required columns present with expected dtype family ---
    required_numeric = list(numeric_bounds.keys())
    required_categorical = list(categorical_domains.keys())
    required_keys = [sample_id_col, id_col, str(schema.key_columns.data_source)]
    required_columns = required_keys + required_numeric + required_categorical
    if require_targets:
        required_columns += active_targets

    missing_cols = [c for c in required_columns if c not in df.columns]
    if missing_cols:
        report.errors.append(f"Missing required columns: {_truncate(missing_cols)}")
        # Without the columns, further checks would raise KeyError; fail early and clearly.
        raise DataValidationError(_format_errors(report.errors))

    for col in required_numeric + (active_targets if require_targets else []):
        if not pd.api.types.is_numeric_dtype(df[col]):
            report.errors.append(f"Column {col!r} must be numeric, got dtype {df[col].dtype}.")

    # --- Check 6 (compute early; used for reporting and the gate) ---
    for col in required_numeric + required_categorical:
        report.missing_fraction[col] = float(df[col].isna().mean())
    for col, frac in report.missing_fraction.items():
        if frac > max_missing:
            report.errors.append(
                f"Column {col!r} missing fraction {frac:.3f} exceeds threshold {max_missing:.3f}."
            )

    # --- Check 2: compositional closure ---
    comp_cols = list(schema.composition.columns)
    if all(c in df.columns for c in comp_cols):
        total = float(schema.composition.closure_total)
        tol = float(schema.composition.closure_tol)
        sums = df[comp_cols].sum(axis=1, skipna=False)
        bad = (sums - total).abs() > tol
        if bad.any():
            ids = _sample_ids_for_mask(df, bad, sample_id_col)
            report.errors.append(
                f"Compositional closure violated (must sum to {total} ± {tol}) for "
                f"{int(bad.sum())} row(s); sample_ids: {_truncate(ids)}"
            )

    # --- Check 3: physical bounds (numeric groups A/B/C) ---
    for col, (low, high) in numeric_bounds.items():
        values = df[col]
        out = (values < low) | (values > high)
        out = out & values.notna()  # NaN handled by the missingness gate, not bounds
        if not out.any():
            continue
        if bounds_policy == "clip":
            out_df[col] = out_df[col].clip(lower=low, upper=high)
            ids = _sample_ids_for_mask(df, out, sample_id_col)
            logger.warning(
                "Column %r had %d value(s) outside [%s, %s]; clipped to bounds. sample_ids: %s",
                col,
                int(out.sum()),
                low,
                high,
                _truncate(ids),
            )
        else:  # "error"
            ids = _sample_ids_for_mask(df, out, sample_id_col)
            report.errors.append(
                f"Column {col!r} out of bounds [{low}, {high}] for {int(out.sum())} row(s); "
                f"sample_ids: {_truncate(ids)}"
            )

    # --- Check 4: categorical domains ---
    for col, allowed in categorical_domains.items():
        allowed_set = set(allowed)
        present = df[col].dropna()
        unknown_mask = ~present.isin(allowed_set)
        if unknown_mask.any():
            unknown_values = sorted(present[unknown_mask].unique().tolist())
            report.errors.append(
                f"Column {col!r} has values outside its domain {allowed}: "
                f"{_truncate(unknown_values)}"
            )

    # --- Check 5: target sanity ---
    if require_targets:
        for target in active_targets:
            if target not in target_bounds:
                report.errors.append(f"Active target {target!r} has no bounds in schema.targets.")
                continue
            values = df[target]
            n_missing = int(values.isna().sum())
            n_inf = int(np.isinf(values.to_numpy(dtype=float, na_value=np.nan)).sum())
            if n_missing:
                report.errors.append(f"Target {target!r} has {n_missing} missing value(s).")
            if n_inf:
                report.errors.append(f"Target {target!r} has {n_inf} non-finite value(s).")
            low, high = target_bounds[target]
            out = ((values < low) | (values > high)) & values.notna()
            if out.any():
                ids = _sample_ids_for_mask(df, out, sample_id_col)
                report.errors.append(
                    f"Target {target!r} out of physical bounds [{low}, {high}] for "
                    f"{int(out.sum())} row(s); sample_ids: {_truncate(ids)}"
                )

    # --- Check 7: duplicates ---
    if sample_id_col in df.columns:
        dup_ids = df[sample_id_col][df[sample_id_col].duplicated(keep=False)]
        if not dup_ids.empty:
            report.errors.append(
                f"Duplicate {sample_id_col} values: {_truncate(sorted(dup_ids.unique().tolist()))}"
            )
    exact_dupes = df.duplicated(keep=False)
    if exact_dupes.any():
        ids = _sample_ids_for_mask(df, exact_dupes, sample_id_col)
        report.errors.append(
            f"Exact-duplicate rows found ({int(exact_dupes.sum())}); sample_ids: {_truncate(ids)}"
        )

    if not report.ok:
        raise DataValidationError(_format_errors(report.errors))

    logger.info(
        "Validation passed: %d rows, %d columns, %d active target(s).",
        len(out_df),
        out_df.shape[1],
        len(active_targets) if require_targets else 0,
    )
    return out_df, report


def _format_errors(errors: list[str]) -> str:
    """Render aggregated failures as a single multi-line, actionable message."""
    header = f"Data validation failed with {len(errors)} issue(s):"
    bullets = "\n".join(f"  - {e}" for e in errors)
    return f"{header}\n{bullets}"
