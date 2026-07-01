r"""Synthetic polymer dataset generator (DATA_SPEC.md §6, Phase 0 bootstrap).

Purpose
-------
Make the whole pipeline runnable and testable with **zero external data**, while giving the
models genuine, learnable signal. Every row is tagged ``data_source="synthetic"`` and must
never be presented as a real measurement (Golden Rule 5).

What this module guarantees
---------------------------
* **Compositional closure.** The five formulation fractions sum to exactly 1.0 (to floating
  point) while honoring the per-component caps in DATA_SPEC.md §1.1. We sample the three
  bounded *minor* components uniformly within their caps (crosslinker ≤ 0.15, plasticizer ≤
  0.30, filler ≤ 0.40; caps sum to 0.85 so the remainder is always in [0.15, 1.0]), then split
  the remainder between the two monomers. Plain Dirichlet cannot honor per-component caps, so
  this bounded-minors + monomer-remainder scheme is used instead.
* **Documented structure-property relationships** with at least one interaction and mild
  nonlinearity (so trees/MLP can beat a purely linear fit) plus **heteroscedastic** Gaussian
  noise. See the target functions below.
* **Replicates per ``formulation_id``** (independent noise draws) so grouped-split logic is
  genuinely exercised.
* **Injected missingness and out-of-range outliers** — but only into *non-compositional*
  numeric columns, so the closure invariant is preserved and Phase-1 validation/imputation
  code paths still have something to catch.
* **Full determinism.** One ``numpy.random.Generator`` seeded from config is spawned into
  independent child streams per stage, so the same seed + config reproduces the dataset
  exactly, and adding a column does not shift earlier draws.

Structure-property "ground truth" (coefficients live in ``configs/data/synthetic.yaml``;
they are transparent but HIDDEN from the model — the model only sees inputs + noisy targets):

* ``glass_transition_c`` (default primary), °C::

      base
      + k_crosslinker * crosslinker_frac
      + k_logmw       * ln(molecular_weight_kda)                       # nonlinearity (log)
      - k_plasticizer * plasticizer_frac
      + class_offset[polymer_class]                                    # categorical offset
      + k_interaction * crosslinker_frac * (reaction_temp_c - temp_ref)  # crosslinker × temp

  ↑ crosslinker, ↑ MW, ↓ plasticizer, offset by polymer_class — matching DATA_SPEC intuition.

* ``tensile_strength_mpa``, MPa — non-monotone in filler (optimum then decline)::

      base + k_filler*filler_frac - k_filler_sq*filler_frac**2
           + k_temp*(reaction_temp_c - temp_ref) + k_logmw*ln(MW)

* ``melt_flow_index``, g/10min — decreases with MW (inverse/log), increases with temp,
  strictly positive::

      exp( c0 - a_logmw*ln(MW) + a_temp*(reaction_temp_c - temp_ref)/100 )

* ``elongation_break_pct``, % — ↑ plasticizer, ↓ crosslinker, strictly positive::

      base + k_plasticizer*plasticizer_frac - k_crosslinker*crosslinker_frac

Each target is clipped to its physical range (schema ``targets.bounds``) *after* noise, except
for the deliberately-injected outlier cells.

Entry point
-----------
Runnable as ``python -m polymer_pipeline.data.generate`` with Hydra overrides, e.g.
``python -m polymer_pipeline.data.generate n_formulations=50 seed=7``. The table is written to
``data/raw/`` under the repository root (resolved via :mod:`polymer_pipeline.utils.io`), not to
Hydra's per-run working directory, so it lands deterministically.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf

from polymer_pipeline.utils.io import write_dataframe
from polymer_pipeline.utils.logging import get_logger

logger = get_logger(__name__)

# Column groups (kept consistent with configs/data/schema.yaml).
COMPOSITION_COLUMNS: tuple[str, ...] = (
    "monomer_a_frac",
    "monomer_b_frac",
    "crosslinker_frac",
    "plasticizer_frac",
    "filler_frac",
)
# Per-component caps for the bounded minor components (monomers take the remainder).
_MINOR_CAPS: dict[str, float] = {
    "crosslinker_frac": 0.15,
    "plasticizer_frac": 0.30,
    "filler_frac": 0.40,
}
# Non-compositional numeric columns eligible for missing/outlier injection. Compositional
# columns are deliberately excluded so closure is never broken; keys/targets are excluded so
# grouping and label integrity are preserved.
FORMULATION_NUMERIC_BOUNDS: dict[str, tuple[float, float]] = {
    "molecular_weight_kda": (10.0, 500.0),
    "additive_ppm": (0.0, 5000.0),
}
PROCESS_BOUNDS: dict[str, tuple[float, float]] = {
    "reaction_temp_c": (60.0, 300.0),
    "reaction_time_min": (5.0, 600.0),
    "pressure_bar": (1.0, 50.0),
    "mixing_rpm": (50.0, 2000.0),
    "cooling_rate_c_min": (1.0, 100.0),
}
NON_COMPOSITIONAL_NUMERIC: dict[str, tuple[float, float]] = {
    **FORMULATION_NUMERIC_BOUNDS,
    **PROCESS_BOUNDS,
}
CATEGORICAL_COLUMNS: tuple[str, ...] = ("catalyst_type", "reactor_type", "polymer_class")

# Physical bounds for targets (schema.targets.bounds); used to clip after noise.
TARGET_BOUNDS: dict[str, tuple[float, float]] = {
    "glass_transition_c": (-50.0, 250.0),
    "tensile_strength_mpa": (5.0, 120.0),
    "melt_flow_index": (0.1, 60.0),
    "elongation_break_pct": (2.0, 800.0),
}


def _uniform(rng: np.random.Generator, n: int, bounds: tuple[float, float]) -> np.ndarray:
    """Draw ``n`` samples uniformly within ``bounds`` = (low, high)."""
    low, high = bounds
    return rng.uniform(low, high, size=n)


def sample_formulations(
    rng: np.random.Generator, n_formulations: int, cfg: DictConfig
) -> pd.DataFrame:
    """Sample one row per distinct formulation (recipe): composition, numerics, categoricals.

    The compositional columns satisfy the closure constraint exactly (sum == 1.0) and respect
    the per-component caps (see module docstring). All draws come from ``rng`` so the result is
    reproducible.

    Args:
        rng: Seeded NumPy generator (a dedicated child stream).
        n_formulations: Number of distinct recipes to generate.
        cfg: The ``data`` config node (for categorical domains).

    Returns:
        A DataFrame with ``formulation_id`` and all input feature columns (no targets, no
        replicates yet). One row per formulation.
    """
    n = n_formulations

    # --- Group A: compositional (bounded minors + monomer remainder => exact closure) ---
    crosslinker = _uniform(rng, n, (0.0, _MINOR_CAPS["crosslinker_frac"]))
    plasticizer = _uniform(rng, n, (0.0, _MINOR_CAPS["plasticizer_frac"]))
    filler = _uniform(rng, n, (0.0, _MINOR_CAPS["filler_frac"]))
    remainder = 1.0 - (crosslinker + plasticizer + filler)  # always in [0.15, 1.0]
    monomer_a_share = rng.uniform(0.0, 1.0, size=n)
    monomer_a = remainder * monomer_a_share
    monomer_b = remainder * (1.0 - monomer_a_share)

    data: dict[str, np.ndarray] = {
        "monomer_a_frac": monomer_a,
        "monomer_b_frac": monomer_b,
        "crosslinker_frac": crosslinker,
        "plasticizer_frac": plasticizer,
        "filler_frac": filler,
    }

    # --- Groups B & C: non-compositional numerics (uniform within physical ranges) ---
    for col, bounds in NON_COMPOSITIONAL_NUMERIC.items():
        data[col] = _uniform(rng, n, bounds)

    # --- Group D: categoricals (uniform over configured domains) ---
    categories = cfg.categories
    for col in CATEGORICAL_COLUMNS:
        choices = list(categories[col])
        data[col] = rng.choice(choices, size=n)

    frame = pd.DataFrame(data)
    frame.insert(0, "formulation_id", [f"F{idx:06d}" for idx in range(n)])
    return frame


def attach_replicates(formulations: pd.DataFrame, replicates: int) -> pd.DataFrame:
    """Repeat each formulation ``replicates`` times, assigning a unique ``sample_id`` per row.

    Replicate rows share every formulation/process/categorical input (and their
    ``formulation_id``); only the target noise (added later, per row) differs across replicates.
    This is what makes the grouped-split logic testable (DATA_SPEC.md §5, §6).

    Args:
        formulations: One-row-per-formulation frame from :func:`sample_formulations`.
        replicates: Number of replicate rows per formulation (>= 1).

    Returns:
        A frame with ``replicates`` rows per formulation and a unique ``sample_id`` column.
    """
    if replicates < 1:
        raise ValueError(f"replicates_per_formulation must be >= 1, got {replicates}")
    repeated = formulations.loc[formulations.index.repeat(replicates)].reset_index(drop=True)
    repeated.insert(0, "sample_id", [f"S{idx:07d}" for idx in range(len(repeated))])
    return repeated


def compute_targets(df: pd.DataFrame, cfg: DictConfig, rng: np.random.Generator) -> pd.DataFrame:
    """Compute the requested targets from the structure-property functions plus noise.

    Ground-truth values are deterministic functions of the inputs (coefficients from
    ``cfg.coeffs``); heteroscedastic Gaussian noise is then added per row so replicates of one
    formulation differ. Noise standard deviation scales with signal magnitude:
    ``sd = |mu| / noise_snr`` (with a small floor), giving larger predictions proportionally
    larger noise. Values are clipped to physical bounds after noise.

    Args:
        df: Rows with all input columns (post-replication).
        cfg: The ``data`` config node (coefficients, target list, SNR).
        rng: Seeded generator (a dedicated child stream) for the noise draws.

    Returns:
        ``df`` with one column added per requested target (original units).
    """
    out = df.copy()
    snr = float(cfg.noise_snr)
    requested = list(cfg.targets)

    mu_by_target: dict[str, np.ndarray] = {}
    for target in requested:
        if target not in TARGET_BOUNDS:
            raise ValueError(
                f"Unknown target requested: {target!r}. Known: {sorted(TARGET_BOUNDS)}"
            )
        mu_by_target[target] = _ground_truth(target, out, cfg.coeffs[target])

    for target, mu in mu_by_target.items():
        low, high = TARGET_BOUNDS[target]
        # Heteroscedastic noise: sd proportional to |signal|, floored to a small fraction of
        # the target's physical span so near-zero signals still carry a little noise.
        floor = 0.01 * (high - low)
        sd = np.maximum(np.abs(mu) / snr, floor)
        noisy = mu + rng.normal(0.0, sd)
        out[target] = np.clip(noisy, low, high)

    return out


def _ground_truth(target: str, df: pd.DataFrame, c: DictConfig) -> np.ndarray:
    """Return the noiseless ground-truth signal for ``target`` (see module docstring)."""
    if target == "glass_transition_c":
        class_offset = np.array(
            [float(c.class_offset[str(v)]) for v in df["polymer_class"]], dtype=float
        )
        return (
            float(c.base)
            + float(c.k_crosslinker) * df["crosslinker_frac"].to_numpy()
            + float(c.k_logmw) * np.log(df["molecular_weight_kda"].to_numpy())
            - float(c.k_plasticizer) * df["plasticizer_frac"].to_numpy()
            + class_offset
            + float(c.k_interaction)
            * df["crosslinker_frac"].to_numpy()
            * (df["reaction_temp_c"].to_numpy() - float(c.temp_ref))
        )
    if target == "tensile_strength_mpa":
        filler = df["filler_frac"].to_numpy()
        return (
            float(c.base)
            + float(c.k_filler) * filler
            - float(c.k_filler_sq) * filler**2
            + float(c.k_temp) * (df["reaction_temp_c"].to_numpy() - float(c.temp_ref))
            + float(c.k_logmw) * np.log(df["molecular_weight_kda"].to_numpy())
        )
    if target == "melt_flow_index":
        return np.exp(
            float(c.c0)
            - float(c.a_logmw) * np.log(df["molecular_weight_kda"].to_numpy())
            + float(c.a_temp) * (df["reaction_temp_c"].to_numpy() - float(c.temp_ref)) / 100.0
        )
    if target == "elongation_break_pct":
        return (
            float(c.base)
            + float(c.k_plasticizer) * df["plasticizer_frac"].to_numpy()
            - float(c.k_crosslinker) * df["crosslinker_frac"].to_numpy()
        )
    raise ValueError(f"No ground-truth function defined for target {target!r}")


def inject_missing(df: pd.DataFrame, rng: np.random.Generator, fraction: float) -> pd.DataFrame:
    """Set a random ``fraction`` of *non-compositional numeric* cells to NaN.

    Compositional columns, keys, categoricals, and targets are never touched, so the closure
    invariant and label integrity are preserved (DATA_SPEC.md §6). Exercises Phase-1 imputation.
    """
    if fraction <= 0.0:
        return df
    out = df.copy()
    columns = [col for col in NON_COMPOSITIONAL_NUMERIC if col in out.columns]
    n_rows = len(out)
    for col in columns:
        mask = rng.random(n_rows) < fraction
        out.loc[mask, col] = np.nan
    return out


def inject_outliers(df: pd.DataFrame, rng: np.random.Generator, fraction: float) -> pd.DataFrame:
    """Push a random ``fraction`` of *non-compositional numeric* cells outside their bounds.

    Produces a few physically implausible values (above max or below min) so Phase-1 range
    validation has something to reject. Only non-compositional numeric columns are affected, so
    closure holds (DATA_SPEC.md §6).
    """
    if fraction <= 0.0:
        return df
    out = df.copy()
    n_rows = len(out)
    for col, (low, high) in NON_COMPOSITIONAL_NUMERIC.items():
        if col not in out.columns:
            continue
        mask = rng.random(n_rows) < fraction
        if not mask.any():
            continue
        span = high - low
        # Half pushed above the max, half below the min, by 10-60% of the span.
        magnitude = rng.uniform(0.1, 0.6, size=int(mask.sum())) * span
        sign = rng.choice([-1.0, 1.0], size=int(mask.sum()))
        base = np.where(sign > 0, high, low)
        out.loc[mask, col] = base + sign * magnitude
    return out


def generate_dataset(cfg: DictConfig) -> pd.DataFrame:
    """Generate the full synthetic dataset as a DataFrame (pure; no file I/O).

    Orchestrates: sample formulations -> attach replicates -> compute noisy targets -> inject
    missing/outliers -> tag provenance. Uses one generator seeded from ``cfg.seed``, spawned
    into independent child streams per stage for reproducible, non-interfering randomness.

    Args:
        cfg: The ``data`` config node (``configs/data/synthetic.yaml`` merged under the global
            config), including ``seed``, ``n_formulations``, ``replicates_per_formulation``,
            ``noise_snr``, ``missing_fraction``, ``outlier_fraction``, ``targets``, ``coeffs``,
            and ``categories``.

    Returns:
        The synthetic dataset. Every row has ``data_source == "synthetic"``, a unique
        ``sample_id``, and a ``formulation_id`` shared across its replicates.
    """
    seed = int(cfg.seed)
    # Independent child streams: formulation sampling, target noise, missing, outliers.
    root = np.random.default_rng(seed)
    rng_form, rng_noise, rng_missing, rng_outlier = root.spawn(4)

    formulations = sample_formulations(rng_form, int(cfg.n_formulations), cfg)
    rows = attach_replicates(formulations, int(cfg.replicates_per_formulation))
    rows = compute_targets(rows, cfg, rng_noise)
    rows = inject_missing(rows, rng_missing, float(cfg.missing_fraction))
    rows = inject_outliers(rows, rng_outlier, float(cfg.outlier_fraction))

    # Provenance — always synthetic (Golden Rule 5).
    rows["data_source"] = "synthetic"

    logger.info(
        "Generated synthetic dataset: %d formulations x %d replicates = %d rows, "
        "targets=%s, seed=%d",
        int(cfg.n_formulations),
        int(cfg.replicates_per_formulation),
        len(rows),
        list(cfg.targets),
        seed,
    )
    return rows


def _write_outputs(df: pd.DataFrame, cfg: DictConfig) -> None:
    """Write the dataset to the configured path (Parquet), optionally with a CSV sibling."""
    output_path = cfg.data.output.path
    written = write_dataframe(df, output_path)
    logger.info("Wrote synthetic table to %s (%d rows)", written, len(df))
    if bool(cfg.data.output.get("write_csv_sibling", False)):
        csv_path = written.with_suffix(".csv")
        write_dataframe(df, csv_path)
        logger.info("Wrote CSV sibling to %s", csv_path)


def _main(cfg: DictConfig) -> None:
    """Hydra entry-point body: seed, generate, and persist the synthetic table."""
    from polymer_pipeline.utils.logging import configure_logging

    configure_logging()
    logger.debug("Resolved config:\n%s", OmegaConf.to_yaml(cfg, resolve=True))
    df = generate_dataset(cfg.data)
    _write_outputs(df, cfg)


def main() -> None:
    """Console/`python -m` entry point wrapping :func:`_main` with Hydra config composition."""
    import hydra

    hydra.main(version_base=None, config_path="../../../configs", config_name="config")(_main)()


if __name__ == "__main__":
    main()
