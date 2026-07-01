# Data Specification

Everything about the data contract, feature engineering, preprocessing, splitting, and the
synthetic bootstrap generator. This is the most domain-heavy spec; read it before building
anything under `src/polymer_pipeline/data/` or `.../features/`.

Default assumptions (see `PROJECT_BRIEF.md` open decisions): **tabular-only inputs**,
**synthetic data** as the bootstrap, **single primary target** with multi-target supported.

---

## 1. Input schema (the data contract)

A canonical raw row describes one polymer sample: what it's made of, how it was processed,
and the measured property/properties. Feature **groups** matter because they are treated
differently downstream.

### 1.1 Feature groups

**A. Formulation — compositional (parts of a whole; a group sums to a constant).**
These are the recipe proportions. Within a defined group they sum to 100% (or 1.0).

| Column | Type | Unit | Example range | Notes |
|---|---|---|---|---|
| `monomer_a_frac` | float | fraction | 0.0–1.0 | Primary monomer |
| `monomer_b_frac` | float | fraction | 0.0–1.0 | Comonomer |
| `crosslinker_frac` | float | fraction | 0.0–0.15 | Higher ⇒ stiffer, higher Tg |
| `plasticizer_frac` | float | fraction | 0.0–0.30 | Higher ⇒ lower Tg, more flexible |
| `filler_frac` | float | fraction | 0.0–0.40 | e.g. carbon/silica; affects strength |

> **Closure constraint:** `monomer_a_frac + monomer_b_frac + crosslinker_frac +
> plasticizer_frac + filler_frac == 1.0` (within tolerance). Validation must enforce this.

**B. Formulation — non-compositional numeric.**
| Column | Type | Unit | Example range | Notes |
|---|---|---|---|---|
| `molecular_weight_kda` | float | kDa | 10–500 | Target/average MW of base polymer |
| `additive_ppm` | float | ppm | 0–5000 | Stabilizer/antioxidant loading |

**C. Process parameters — continuous.**
| Column | Type | Unit | Example range | Notes |
|---|---|---|---|---|
| `reaction_temp_c` | float | °C | 60–300 | Cure/processing temperature |
| `reaction_time_min` | float | min | 5–600 | Residence/cure time |
| `pressure_bar` | float | bar | 1–50 | Processing pressure |
| `mixing_rpm` | float | rpm | 50–2000 | Shear during compounding |
| `cooling_rate_c_min` | float | °C/min | 1–100 | Affects crystallinity |

**D. Categorical.**
| Column | Type | Cardinality (example) | Notes |
|---|---|---|---|
| `catalyst_type` | category | ~5 | e.g. Ziegler-Natta, metallocene, peroxide, none |
| `reactor_type` | category | ~4 | e.g. batch, CSTR, tubular, extruder |
| `polymer_class` | category | ~4 | e.g. thermoplastic, thermoset, elastomer |

**E. Metadata / keys (not model features).**
| Column | Type | Purpose |
|---|---|---|
| `sample_id` | str | Unique row id |
| `formulation_id` | str | **Grouping key** — replicate measurements of one recipe share this. Critical for leakage-safe splits. |
| `data_source` | str | `synthetic` or a real-source tag — provenance, always recorded |

### 1.2 Target variables

Continuous properties. Default primary target is configurable; multi-target supported.

| Column | Type | Unit | Example range | Typical drivers |
|---|---|---|---|---|
| `glass_transition_c` (**default primary**) | float | °C | −50–250 | crosslinker↑, plasticizer↓, MW↑ |
| `tensile_strength_mpa` | float | MPa | 5–120 | filler, temp, MW |
| `melt_flow_index` | float | g/10min | 0.1–60 | MW↓, temp↑ (often log-scaled) |
| `elongation_break_pct` | float | % | 2–800 | plasticizer↑, crosslinker↓ |

The active target(s) are set in `configs/data/`. Multi-target regression predicts several
of these jointly (see `MODEL_SPEC.md`).

## 2. Validation (Phase [1])

Implement in `data/validate.py`. Validation is a hard gate — malformed data must fail with
an actionable message, not silently pass.

Checks:
1. **Required columns present** with expected dtypes.
2. **Compositional closure:** group-A columns sum to 1.0 ± `tol` (e.g. 1e-6). Report offending
   `sample_id`s.
3. **Physical bounds:** every numeric column within a configured `[min, max]` (from §1); values
   outside are errors (or, if configured, clipped with a logged warning).
4. **Categorical domains:** categorical values are within the known allowed set; unseen categories
   at inference are handled explicitly (see §4.4).
5. **Target sanity:** targets present (for training), finite, within physical bounds.
6. **Missingness report:** per-column missing fraction; fail if above a configured threshold.
7. **Duplicate detection:** exact-duplicate rows and duplicate `sample_id`s flagged.

Bounds and tolerances live in a `configs/data/schema.yaml` so they're not hardcoded.

## 3. Compositional data handling (do not skip)

Compositional features (group A) carry a **closure constraint**: they sum to a constant, so
they are linearly dependent and live on a simplex, not in ordinary Euclidean space. Feeding
them raw creates perfect multicollinearity and can distort both linear models and distance/
gradient behavior.

Provide a configurable `composition_transform` with these options:

- `none` — pass raw fractions (baseline; acceptable for tree models which tolerate collinearity).
- `drop_one` — drop one redundant component to remove the exact linear dependence (simplest fix
  for linear models).
- `clr` — **centered log-ratio**: `clr(x)_i = ln(x_i) − mean_j ln(x_j)`. Maps the simplex to a
  space where linear methods behave. Requires a small `zero_replacement` (multiplicative
  replacement) because `ln(0)` is undefined.
- `ilr` — **isometric log-ratio** (orthonormal basis on the simplex; removes the singular
  covariance). More rigorous; slightly harder to interpret.

Default: `clr` for linear/MLP paths, `none` acceptable for tree baselines (document the choice
per experiment). Zero handling: apply multiplicative replacement of zeros with a small δ before
log-ratio transforms, and record δ in the feature manifest.

## 4. Preprocessing pipeline (Phase [3])

All fitting happens on the **training split only**, then transforms apply to val/test. Every
fitted object is persisted (see `ARCHITECTURE.md` artifact lifecycle). Prefer implementing as a
scikit-learn `Pipeline` / `ColumnTransformer` so fit/transform semantics and serialization are
clean.

### 4.1 Missing-value imputation
- Numeric: median imputation by default (robust to skew); configurable to mean/KNN.
- Categorical: a dedicated `"missing"` category (do not silently drop).
- Imputers are fit on train; the fitted imputer is persisted.

### 4.2 Scaling (continuous: groups B, C)
- Default `StandardScaler`; `MinMaxScaler` optional (e.g. if bounded features are preferred).
- Fit on train; **persist the scaler** — inference must apply the identical transform.
- Do **not** scale one-hot columns; do not scale compositional columns that a log-ratio transform
  already handled (order the ColumnTransformer accordingly).

### 4.3 Compositional transform (group A)
- Apply the configured `composition_transform` from §3. If `clr`/`ilr`, this replaces raw fractions
  with the transformed coordinates; record the basis/δ in the manifest.

### 4.4 Categorical encoding (group D)
- Default **one-hot** with an explicit `handle_unknown="ignore"` policy so unseen categories at
  inference map to all-zeros rather than crashing.
- Alternative: learned **embeddings** inside the MLP for higher-cardinality categoricals (see
  `MODEL_SPEC.md`); baselines still use one-hot / ordinal as appropriate.
- Persist the fitted encoder and the category vocabulary.

### 4.5 Target transforms
- Some targets are skewed/positive (e.g. `melt_flow_index`) — support an optional
  `target_transform` (`none` | `log1p` | `standardize`). If used, **store the transform** and invert
  predictions before computing/reporting metrics in original units.
- For multi-target with differing scales, standardize each target (store per-target mean/std) so no
  single target dominates the loss; report metrics back in original units.

### 4.6 Feature manifest
Write `feature_manifest.json` capturing: ordered final feature column names, dtypes, which
transform produced each, the composition-transform basis/δ, target transform(s), and a hash tying
it to the training config. Serving loads this to guarantee identical input construction.

## 5. Splitting strategy (Phase [2])

Implement in `data/splits.py`. Default ratios: **70% train / 15% validation / 15% test**
(configurable). Requirements:

1. **Grouped splits by `formulation_id`.** All replicate rows of a formulation go to the same
   split. Splitting rows independently leaks near-duplicate information across the wall and
   inflates metrics. Use `GroupShuffleSplit` / `GroupKFold` semantics.
2. **Stratification for skewed targets.** Bin the primary target into quantiles and stratify so
   each split has a comparable target distribution. (Combine with grouping via a stratified-group
   split.)
3. **Determinism.** Splitting is seeded; persist the resulting `sample_id`/index lists so every
   downstream stage and re-run uses the exact same partition.
4. **Isolation.** The test indices are written once and treated as read-only by all code except
   `evaluate.py`. (Golden Rule in `CLAUDE.md`.)
5. **Cross-validation.** During development, k-fold (grouped, and stratified where applicable) CV is
   run **within the train split** for baseline/model comparison. The test split is never part of CV.

## 6. Synthetic data generator (Phase [0], bootstrap)

Purpose: make the entire pipeline runnable and testable with **zero external data**, and give the
models genuine learnable signal. Implemented in `data/generate.py`, driven by
`configs/data/synthetic.yaml`. **Output is always tagged `data_source = "synthetic"`** and must
never be presented as real measurements.

Design goals:
- Sample formulation and process parameters from the ranges in §1 (respecting the closure
  constraint for compositional columns — e.g. draw from a Dirichlet distribution, then scale
  auxiliary components).
- Sample categoricals from configured category sets.
- Compute targets from **plausible, documented structure–property functions** plus noise, so the
  learning task is real but not trivial. Encode monotonic domain intuitions, e.g.:
  - `glass_transition_c` increases with `crosslinker_frac` and `molecular_weight_kda`, decreases
    with `plasticizer_frac`, with a categorical offset by `polymer_class`.
  - `tensile_strength_mpa` increases with `filler_frac` up to an optimum then declines
    (non-monotone), and depends on `reaction_temp_c`.
  - `melt_flow_index` decreases with `molecular_weight_kda` (roughly inverse/log relationship) and
    increases with `reaction_temp_c`.
  - Include at least one **interaction** (e.g. crosslinker × temperature) and mild nonlinearity so
    tree/MLP models can outperform a purely linear fit — this makes the baseline-vs-MLP comparison
    meaningful.
- Add **heteroscedastic Gaussian noise** (configurable SNR) and optionally inject a small fraction
  of missing values and a few out-of-range outliers so validation and imputation code paths are
  exercised.
- Generate **replicate rows per `formulation_id`** (configurable replicate count) so the grouped-
  split logic is genuinely tested.
- Fully seeded; the same seed + config reproduces the dataset exactly.

Config knobs (minimum): `n_formulations`, `replicates_per_formulation`, `noise_snr`,
`missing_fraction`, `outlier_fraction`, `targets` (which to emit), `seed`.

> The exact coefficients of the structure–property functions are an implementation detail chosen by
> the builder; they must be recorded (in code/docstring) so the generated "ground truth" is
> transparent. They should be **hidden from the model** (the model only sees inputs + noisy targets).

## 7. Swapping in real data (flip of decision D2)

The generator and the real path share the same downstream contract, so switching is a config
change plus a small loader. To onboard a real dataset, the owner provides:
1. A `CSV`/`Parquet` file mapped to (or renamed to) the canonical schema in §1.
2. A **column dictionary**: each column's unit and meaning, and which column(s) are targets.
3. The **grouping key** (formulation/batch id) for leakage-safe splits — or confirmation that each
   row is an independent sample.
4. Known physical bounds per column (to populate `schema.yaml`).

`data/load.py` maps the source to the canonical schema; the rest of the pipeline is unchanged. Keep
`data_source` populated so provenance is always visible in reports and the model card.

## 8. SMILES / molecular-structure extension (stretch, decision D1)

If structure inputs are later in scope, add — without disturbing the tabular core:
- A `structure` feature group holding a SMILES string per base monomer/polymer.
- An RDKit-based featurizer producing either (a) **molecular descriptors / fingerprints** (e.g.
  Morgan fingerprints, physicochemical descriptors) as additional tabular columns, or (b) a **graph**
  representation for a downstream GNN.
- Config to concatenate descriptor features with the existing tabular features for the MLP/baselines,
  or to branch into a small graph encoder whose embedding is concatenated with tabular features.
- Its own validation (valid, canonicalizable SMILES) and its own persisted featurizer artifact.

This is deliberately isolated so the core tabular pipeline is never blocked on it.

## 9. Data directory conventions

```
data/
├── raw/         # canonical raw table(s); DVC-tracked, git-ignored
├── interim/     # splits/, validated tables, intermediate parquet
└── processed/   # model-ready feature matrices (optional cache)
artifacts/
└── preprocess/<config_hash>/   # scaler, encoder, imputer, feature_manifest.json
```

All of `data/` and `artifacts/` are git-ignored and versioned via DVC (see
`ENGINEERING_STANDARDS.md`). Never commit raw data or fitted artifacts to git.
