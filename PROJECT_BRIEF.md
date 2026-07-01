# Project Brief — Polymer Property-Prediction Pipeline

## 1. Problem statement

Polymer properties are governed by a formulation (which monomers, cross-linkers,
plasticizers, fillers, and their proportions) and a process (temperature, pressure,
time, shear, etc.). Measuring properties experimentally is slow and expensive. The goal
of this project is to learn the mapping

```
f: (formulation parameters, process parameters) → material property value(s)
```

so that a candidate formulation/process can be screened computationally before anyone
runs a physical experiment. This is a classic **materials-informatics regression**
problem: tabular, small-to-medium data, physically meaningful features, and a strong
premium on trustworthy evaluation and interpretability.

## 2. Objectives

1. Build a **reproducible, config-driven pipeline** from raw data to a held-out test
   report, with all preprocessing artifacts persisted for inference parity.
2. Establish **strong classical baselines** (linear models + gradient-boosted trees)
   that any deep model must beat or match.
3. Train a **PyTorch neural network** (MLP) that predicts one or more polymer properties
   and quantify its performance against the baselines with honest, leakage-free metrics.
4. Produce **interpretable diagnostics** — parity plots, residual analysis, learning
   curves, and feature-importance — so results are explainable to a materials scientist.
5. Ship the work as a **portfolio-grade repository**: clean structure, tests, CI, and
   documentation an external reviewer can follow end to end.

## 3. Success criteria

The project is successful when all of the following are demonstrably true and recorded
in the final evaluation report (`docs/EVALUATION.md` defines how each is measured):

- **Reproducibility:** a fresh clone can regenerate data, train a model, and produce the
  same held-out metrics (within tolerance) from a single documented command sequence.
- **No leakage:** the held-out test set is scored exactly once; all transformers are fit
  on train only. This is auditable from the code.
- **Baseline benchmark exists:** at least one linear and one tree-ensemble baseline are
  reported on the same splits and metrics as the neural network.
- **Model justification:** the MLP's held-out R² and RMSE are reported alongside the best
  baseline. If the MLP does not beat the baseline, that finding is reported honestly (a
  valid and common outcome for tabular data) rather than hidden.
- **Interpretability:** the report includes a parity plot, residual diagnostics, and a
  feature-importance ranking tying predictions back to physically meaningful inputs.
- **Quality gates:** lint + tests pass in CI; the repo installs cleanly.

### Quantitative targets (tune once real data or the synthetic generator is fixed)

These are placeholder targets to give the build direction; ratify them after Phase 1
produces baseline numbers. For the synthetic dataset, aim for held-out **R² ≥ 0.85** and
**MAPE ≤ 10%** on the primary target, with the MLP within noise of, or better than, the
best tree baseline.

## 4. Scope

### In scope (core deliverable)
- Data ingestion, validation, and a synthetic data generator (bootstrap for zero-data runs).
- Feature engineering for compositional, continuous, and categorical inputs.
- A leakage-safe preprocessing pipeline with persisted artifacts.
- Train/validation/held-out-test splitting (with grouping to avoid replicate leakage).
- Classical baselines and a PyTorch MLP, both config-driven.
- Cross-validation during development; a single held-out evaluation at the end.
- Diagnostics, interpretability, and a written model card / report.
- Tests, linting, pre-commit, and CI.

### Out of scope for the core (documented as stretch)
- Model **serving** via FastAPI and a **Streamlit** UI (`docs/DEPLOYMENT.md`).
- **Containerization** and cloud deployment (Render).
- **Molecular-structure features** from SMILES / RDKit descriptors or graph neural nets
  (`docs/DATA_SPEC.md` §"SMILES extension").
- **Uncertainty quantification** (MC-Dropout / deep ensembles) beyond a basic option.
- Active learning, Bayesian optimization over formulations, or a physics-informed loss.

### Explicit non-goals
- Not a general-purpose AutoML system.
- Not a chemistry simulator; it learns statistical structure–property correlations from
  data, and does not claim mechanistic causality.
- Not a hosted product with authentication, multi-tenancy, or SLAs.

## 5. Intended users & use case

- **Primary user:** a materials/formulation scientist who wants a fast property estimate
  for a proposed recipe, plus a sense of which knobs matter most.
- **Secondary user:** an ML/hiring reviewer evaluating the author's applied-ML and MLOps
  craftsmanship. The repo should read as production-minded, not a one-off notebook.

## 6. Assumptions

- Inputs are predominantly **tabular numeric** (proportions, temperatures, times) plus a
  few **categorical** fields (catalyst/reactor type). This is the default modeling path.
- Data volume is modest (hundreds to low tens of thousands of rows). Techniques are chosen
  accordingly (regularization, cross-validation, tree ensembles as a serious contender).
- Targets are **continuous** and roughly on physical scales; skew is handled explicitly.
- Free-tier / local compute is sufficient; no large-scale distributed training is needed.

## 7. Open decisions

Defaults are chosen so the build can start immediately. The project owner should confirm
these; each is cross-referenced where it affects a spec.

| # | Decision | Default (build proceeds with this) | Where it matters |
|---|---|---|---|
| D1 | Tabular-only vs. also SMILES/structure inputs | **Tabular-only** for the core; SMILES documented as an extension module | `DATA_SPEC.md`, `MODEL_SPEC.md` |
| D2 | Real dataset vs. synthetic generator | **Synthetic generator** (unblocks end-to-end runs); design to swap in a real CSV/Parquet | `DATA_SPEC.md` |
| D3 | Single-property vs. multi-target regression | **Single primary target** by default; pipeline + model support multi-target via config | `MODEL_SPEC.md`, `EVALUATION.md` |
| D4 | Experiment tracker | **W&B optional with offline fallback**; never a hard dependency | `ENGINEERING_STANDARDS.md` |
| D5 | Quantitative success thresholds | Placeholder targets above; **ratify after Phase 1** baseline numbers | this doc §3, `EVALUATION.md` |

If a real dataset exists, provide: the file, a column dictionary (units + meaning), the
target column(s), and any known grouping key (e.g. formulation/batch ID) so splits avoid
leakage. That single hand-off lets D2 flip cleanly.

## 8. Risks & mitigations

- **Data leakage** (most common failure) → strict fit-on-train discipline; grouped splits;
  test set isolated in code and CI-checkable. (Golden Rule in `CLAUDE.md`.)
- **Small-data overfitting** → regularization, dropout, early stopping, k-fold CV, and
  favoring simpler baselines when they win.
- **Compositional-feature pitfalls** (closure / collinearity from proportions summing to a
  constant) → explicit handling documented in `DATA_SPEC.md`.
- **Metric misuse** (e.g. MAPE near-zero targets) → metric guidance in `EVALUATION.md`.
- **Synthetic ≠ real** → generator is clearly labeled; real-data swap path kept first-class.

## 9. Glossary

- **Formulation parameters** — composition of the recipe: monomer ratios, cross-linker %,
  plasticizer %, filler %. Often **compositional** (a group sums to 100% or 1.0).
- **Process parameters** — how the material is made: temperature, pressure, reaction time,
  mixing speed (rpm), cooling rate, etc.
- **Compositional data / closure constraint** — features that are parts of a whole and sum
  to a constant; they live on a simplex and are collinear by construction.
- **Tg (glass-transition temperature)** — temperature at which a polymer transitions from
  glassy to rubbery; a common target.
- **Tensile strength** — maximum stress a material withstands while being stretched.
- **MFI (melt-flow index)** — a measure of melt viscosity / flowability.
- **Held-out test set** — data untouched during all development, used once for the final
  unbiased performance estimate.
- **Parity plot** — predicted vs. actual scatter; points on the diagonal are perfect.
- **Multi-task regression** — predicting several properties with one shared-trunk model.
