# Build Roadmap

The ordered plan for building the pipeline. Phases are dependency-ordered: complete them
top to bottom. Each phase lists its **goal**, a **task checklist** (the unit of work for an
agent), its **deliverables**, and **acceptance criteria** (how to know it's done).

Check items off as they land. A task is "done" only when it also meets the Definition of Done
in `CLAUDE.md` (spec-aligned, typed, linted, tested, CI-green, no data/secrets committed).

Legend: `[ ]` todo · `[x]` done · **(core)** part of the core deliverable · **(stretch)** optional.

---

## Phase 0 — Scaffolding, tooling & synthetic data **(core)**

**Goal:** a runnable skeleton with quality gates and a labeled synthetic dataset so every later
phase can execute with zero external data.

- [x] Initialize `pyproject.toml` (`src/` layout, package `polymer_pipeline`, `[dev]` extras).
- [x] Add `.gitignore` (ignore `data/`, `artifacts/`, `.env`, caches) and `.env.example`.
- [x] Configure `pre-commit` (`black`, `isort`, `ruff`) and `.pre-commit-config.yaml`.
- [x] Create Hydra config skeleton: `configs/config.yaml` + groups (`data/`, `features/`, `model/`,
      `trainer/`, `eval/`) with a global `seed`.
- [x] Implement `utils/seeds.py` (`seed_everything`), `utils/logging.py`, `utils/io.py`
      (run dirs, config hashing, artifact save/load).
- [x] Implement `data/generate.py` + `configs/data/synthetic.yaml` per `DATA_SPEC.md` §6
      (compositional sampling, structure–property functions with an interaction + nonlinearity,
      heteroscedastic noise, replicates per `formulation_id`, injected missing/outliers, fully seeded,
      tagged `data_source="synthetic"`).
- [x] Set up `.github/workflows/ci.yml` (install, pre-commit, pytest).
- [x] Add `tests/` for the generator (shapes, closure constraint holds, determinism under seed).

**Deliverables:** installable package; `python -m polymer_pipeline.data.generate` writes a synthetic
raw table to `data/raw/`; CI runs.
**Acceptance:** `pip install -e ".[dev]"` succeeds; generator is deterministic under a fixed seed;
compositional columns satisfy closure; pre-commit + pytest pass in CI.

## Phase 1 — Data pipeline: validate → split → features **(core)**

**Goal:** turn a raw table into leakage-safe, model-ready features with all preprocessing artifacts
persisted.

- [x] Implement `data/validate.py` (schema, closure, physical bounds, categorical domains, target
      sanity, missingness, duplicates) driven by `configs/data/schema.yaml`. Fail loudly.
- [x] Implement `data/splits.py`: grouped-by-`formulation_id`, stratified-by-binned-target, seeded,
      persisted split indices; test indices isolated.
- [x] Implement `features/composition.py` (`none`/`drop_one`/`clr`/`ilr` with zero replacement).
- [x] Implement `features/pipeline.py` (sklearn `ColumnTransformer`: median impute, scale continuous,
      composition transform, one-hot categoricals with `handle_unknown="ignore"`; optional target
      transform). **Fit on train only.**
- [x] Implement `features/manifest.py` (write/read `feature_manifest.json`: ordered columns, dtypes,
      transforms, composition basis/δ, target transform, config hash).
- [x] Implement `data/build_features.py` orchestrating validate→split→fit-transform→persist to
      `artifacts/preprocess/<hash>/`.
- [x] Implement `data/load.py` stub mapping a real CSV/Parquet to the canonical schema (for D2 later).
- [x] Tests: validation accept/reject cases; grouped-split integrity + determinism; no-leakage
      (scaler stats equal train stats); manifest round-trip; unknown-category → zeros.

**Deliverables:** `python -m polymer_pipeline.data.build_features` produces split indices, a fitted
preprocessing bundle, and a manifest.
**Acceptance:** all data-contract and leakage tests pass; `formulation_id` never spans splits; artifacts
reload and reproduce identical transforms.

## Phase 2 — Classical baselines **(core)**

**Goal:** establish the benchmark the neural network must beat, with proper cross-validation.

- [x] Implement `models/baselines.py`: dummy (mean/median), linear + ridge + lasso, random forest,
      XGBoost and/or LightGBM — common `fit/predict` interface.
- [x] Implement grouped/stratified CV on the **train** split; log per-model CV metrics (mean ± std)
      (done in `models/baselines.py`; results in `reports/baselines_cv.md`; no `evaluation/metrics.py` yet)
      via `evaluation/metrics.py`.
- [ ] Add a small documented hyperparameter search for the tree ensembles.
- [ ] Wire baseline runs through `train.py` (e.g. `baseline=xgboost`); persist fitted baselines to
      `artifacts/models/baselines/`.
- [x] Tests: baselines fit/predict on a tiny fixture; CV respects grouping; metrics computed in original
      units.

**Deliverables:** reproducible baseline CV results table.
**Acceptance:** at least one linear and one tree-ensemble baseline report CV metrics on the correct
splits; test set untouched.

## Phase 3 — PyTorch MLP + training **(core)**

**Goal:** a config-driven, reproducible neural network trained with validation-based early stopping.

- [ ] Implement `models/mlp.py`: `nn.Module` (configurable hidden dims, norm, activation, dropout;
      optional categorical embeddings) + `LightningModule` (Huber/MSE/MAE loss, AdamW, cosine schedule,
      grad clip, logged train/val metrics).
- [ ] Implement `train.py` (Hydra): seed, load splits + preprocessing bundle, build DataLoaders, assert
      `input_dim` matches manifest, `Trainer` with EarlyStopping + ModelCheckpoint + LR monitor +
      deterministic flags + logger (W&B optional, local fallback), fit, stamp resolved config + `env.json`.
- [ ] Persist best checkpoint to `artifacts/models/mlp/<run_id>/` **bundled** with its preprocessing
      artifacts.
- [ ] Multi-target support behind config (K output heads, standardized-target loss).
- [ ] Tests: model wiring/shapes (single + multi-target); tiny-overfit sanity (train loss decreases);
      determinism under fixed seed.

**Deliverables:** `python -m polymer_pipeline.train model=mlp` trains and checkpoints an MLP.
**Acceptance:** training is reproducible within tolerance; runs with W&B disabled and no account;
checkpoint loads with a consistent manifest.

## Phase 4 — Evaluation, diagnostics & reporting **(core)**

**Goal:** the honest, leakage-free verdict — a single held-out evaluation with full diagnostics and a
model card.

- [ ] Implement `evaluation/metrics.py` (RMSE, MAE, R², MedAE, MAPE/sMAPE with zero-safety, max error;
      per-target aggregation).
- [ ] Implement model selection (Phase [5] in `ARCHITECTURE.md`): compare CV metrics across all
      candidates, pick one champion, record the comparison table.
- [ ] Implement `evaluate.py` (Hydra): load champion bundle, score the **test** split once, invert
      target transforms, compute metrics for champion **and** best baseline.
- [ ] Implement `evaluation/plots.py` (parity, residual vs. predicted, residual histogram/QQ,
      error-vs-magnitude, learning curve, error slices).
- [ ] Implement `evaluation/importance.py` (permutation importance; SHAP if feasible) + domain-intuition
      sanity check.
- [ ] Implement `evaluation/report.py` rendering a self-contained report + model card (run identity,
      data provenance, dataset summary, comparison table, held-out metrics, diagnostics, honest
      conclusion) to `artifacts/reports/<run_id>/`.
- [ ] Tests: metric correctness on known inputs; transform inversion before metrics; report renders from
      a run directory; test set is accessed only here.

**Deliverables:** `python -m polymer_pipeline.evaluate run_id=<id>` writes a complete report.
**Acceptance:** the process gates in `EVALUATION.md` §9 all hold; report clearly states whether the MLP
beat the baseline and by how much; provenance (synthetic vs real) is explicit.

## Phase 5 — End-to-end orchestration & docs polish **(core)**

**Goal:** one-command reproducibility and a reviewer-ready repo.

- [ ] Author `dvc.yaml` stages (generate → build_features → train → evaluate); `dvc repro` reproduces the
      DAG.
- [ ] Add a CI smoke run (tiny synthetic → build → 1–2 epoch train → evaluate) to prove end-to-end.
- [ ] Finalize `README.md` quickstart to match the real CLI; ensure every command in it works from a
      clean clone.
- [ ] Write a short EDA notebook in `notebooks/` (illustrative only; not a pipeline dependency).

**Deliverables:** reproducible pipeline via documented commands and/or `dvc repro`.
**Acceptance:** a fresh clone can regenerate data, train, and reproduce held-out metrics within tolerance
from the README steps.

## Phase 6 — Serving & UI **(stretch)** — see `DEPLOYMENT.md`

**Goal:** interactive inference reusing the exact training-time preprocessing.

- [ ] `app/main.py`: FastAPI `/predict` (pydantic-validated payload → persisted pipeline → model in
      `eval()` → prediction), plus `/health`.
- [ ] `app/Dockerfile`: containerize the API for parity across environments.
- [ ] `app/frontend.py`: Streamlit UI with parameter sliders calling the API (or loading the bundle
      directly).
- [ ] Deploy notes for Render (API) and Streamlit Community Cloud (UI); document free-tier caveats.
- [ ] Tests: `/predict` input validation; inference parity with the training pipeline on fixed inputs.

**Acceptance:** identical inputs yield identical predictions through the API and the training pipeline;
input validation rejects malformed/out-of-range payloads.

## Phase 7 — Advanced extensions **(stretch)**

Pick per interest/decisions; each is isolated so it never blocks the core.

- [ ] **SMILES / molecular features** (decision D1): RDKit descriptors/fingerprints or a small graph
      encoder, concatenated with tabular features (`DATA_SPEC.md` §8).
- [ ] **Uncertainty** (`MODEL_SPEC.md` §5): MC-Dropout or deep ensembles + calibration diagnostics.
- [ ] **Multi-target deepening:** per-target uncertainty, task-weighting studies.
- [ ] **Formulation optimization:** Bayesian optimization / inverse design over the input space using
      the trained surrogate.

---

## Suggested agent execution notes

- Build **one phase at a time**, in order; do not start Phase N+1 until Phase N's acceptance criteria
  and tests pass.
- Each task = a focused commit referencing the spec section it implements; check its box here in the
  same commit.
- If an **open decision** (`PROJECT_BRIEF.md` §7) blocks a task and no default is documented, stop and
  ask the owner (per `CLAUDE.md` §6) rather than guessing.
- Keep the test set sacred throughout (Golden Rules). When in doubt about leakage, add a test that would
  fail if leakage were present.
