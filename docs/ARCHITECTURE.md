# Architecture

This document describes how the pieces fit together: the pipeline phases, the flow of
data and artifacts, the chosen stack and why, and the mapping from concepts to code.

---

## 1. Design principles

1. **Reproducible by construction.** Every run is defined by a config and a seed.
   Nothing important is decided by ambient state or manual notebook steps.
2. **Leakage-safe by construction.** The split boundary is a hard wall. Transformers fit
   on train only; the test set is scored once, at the end, by a dedicated entry point.
3. **Artifacts are first-class.** A model is not just weights — it is weights *plus* the
   exact scalers/encoders/feature manifest used to produce them. They travel together.
4. **Baselines are not optional.** Classical models are part of the pipeline, not an
   afterthought, because on tabular data they are the benchmark to beat.
5. **Decoupled layers.** Data, features, modeling, evaluation, and (optional) serving are
   separable. The core ML never depends on the serving or UI layers.
6. **Free-tier / local first.** Cloud services (W&B, DVC remote, Render) are enhancements
   behind flags; the core pipeline runs on a laptop with no accounts.

## 2. Pipeline phases (data flow)

```
                ┌──────────────────────────────────────────────────────────────┐
                │                         CONFIG (Hydra)                          │
                │   data / features / model / trainer / eval  +  global seed      │
                └──────────────────────────────────────────────────────────────┘
                                            │ drives every stage
                                            ▼
 raw data ──►  [0] INGEST / GENERATE ──►  [1] VALIDATE ──►  [2] SPLIT ──►  [3] FEATURE
  (CSV/                                   (schema, ranges,   (grouped,      ENGINEERING
  Parquet or                              physical bounds)   stratified)    + FIT transforms
  synthetic)                                                                 on TRAIN only
                                                                                  │
                                                                                  ▼
                                                          persists ──►  artifacts/preprocess/
                                                          (scaler, encoder, imputer,
                                                           feature_manifest.json)
                                                                                  │
                    ┌─────────────────────────────────────────────────────────────┤
                    ▼                                                               ▼
        [4a] BASELINES                                                  [4b] PYTORCH MLP
   linear / ridge / lasso /                                        Lightning module +
   RandomForest / XGBoost /                                        AdamW + cosine LR +
   LightGBM  (CV on train)                                         early stopping
                    │                                                               │
                    └───────────────┬───────────────────────────────────────────────┘
                                    ▼
                         [5] MODEL SELECTION
                  (compare CV / validation metrics; pick a
                   single champion model + config to test)
                                    ▼
                         [6] HELD-OUT EVALUATION   ◄── touches test split for the FIRST time
                  metrics (RMSE/MAE/R²/…), parity plot, residuals,
                  learning curve, feature importance → report + model card
                                    ▼
                         artifacts/reports/<run_id>/
                                    │
                                    ▼  (STRETCH — docs/DEPLOYMENT.md)
                    [7] SERVE (FastAPI /predict)  ──►  [8] UI (Streamlit)  ──►  Docker / Render
```

### Phase responsibilities

- **[0] Ingest / Generate** — Load raw `CSV`/`Parquet`, or produce a labeled **synthetic**
  dataset with plausible structure–property relationships (see `DATA_SPEC.md`). Output is a
  single canonical raw table.
- **[1] Validate** — Enforce the data contract: required columns, dtypes, value ranges,
  compositional groups summing to their expected total, and physical bounds. Fail loudly.
- **[2] Split** — Produce train / validation / test partitions. Use a **grouping key** when
  present so replicate rows of the same formulation never straddle the split; stratify on a
  binned target when the target is skewed. Persist split indices for reproducibility.
- **[3] Feature engineering** — Build model-ready features. **Fit** imputers/scalers/encoders
  and any compositional transforms on the **training split only**, transform the rest, and
  **persist** every fitted object plus a `feature_manifest.json` describing column order.
- **[4a] Baselines** — Fit and cross-validate linear and tree-ensemble models on train; log
  CV metrics. These define the bar the network must clear.
- **[4b] PyTorch MLP** — Train the Lightning module using the config's hyperparameters, with
  validation-based early stopping and checkpointing.
- **[5] Model selection** — Compare candidates on CV/validation metrics only, choose a single
  champion (model + config), and freeze it for testing.
- **[6] Held-out evaluation** — Load the champion + its preprocessing artifacts, score the
  test split **once**, and emit metrics, diagnostic plots, and a model card.
- **[7]/[8] Serve / UI** — Optional. Reuse the *same* persisted artifacts so inference exactly
  mirrors training-time preprocessing.

## 3. Artifact lifecycle

| Artifact | Produced by | Consumed by | Location |
|---|---|---|---|
| Canonical raw table | [0] | [1],[2] | `data/raw/` (DVC) |
| Split indices | [2] | [3],[4],[6] | `data/interim/splits/` |
| Fitted scaler / encoder / imputer | [3] | [4],[6],[7] | `artifacts/preprocess/<hash>/` |
| `feature_manifest.json` (ordered columns, dtypes, transforms) | [3] | [4],[6],[7] | `artifacts/preprocess/<hash>/` |
| Baseline models | [4a] | [5],[6] | `artifacts/models/baselines/` |
| MLP checkpoint(s) | [4b] | [5],[6],[7] | `artifacts/models/mlp/<run_id>/` |
| Evaluation report + plots + model card | [6] | humans | `artifacts/reports/<run_id>/` |

The **preprocessing artifacts and the trained model are a bundle.** A checkpoint is only
valid alongside the exact preprocessing objects it was trained with; the `feature_manifest`
records that linkage (e.g. via a config hash) so serving can't silently mismatch.

## 4. Configuration model

- **Hydra + OmegaConf** compose configs from groups so a run is fully described by the
  merged config it was launched with. Config groups (see `configs/` in `ENGINEERING_STANDARDS.md`):
  `data/`, `features/`, `model/`, `trainer/`, `eval/`, plus a top-level `config.yaml` and a
  global `seed`.
- Every run stamps the fully-resolved config into its output directory, so any result is
  traceable to the exact settings that produced it.
- CLI overrides use Hydra syntax, e.g. `python -m polymer_pipeline.train model=mlp
  model.hidden_dims=[256,128] trainer.max_epochs=200 seed=7`.

## 5. Tech-stack rationale

| Concern | Choice | Why this choice | Free-tier note |
|---|---|---|---|
| DL framework | PyTorch | Ubiquitous, flexible, portfolio-relevant | Local CPU/GPU or Colab/Kaggle |
| Training structure | PyTorch Lightning | Removes boilerplate loops; native logger + checkpoint hooks; keeps the model code readable | — |
| Baselines | scikit-learn + XGBoost/LightGBM | On tabular data, gradient-boosted trees are frequently state of the art; they are the honest benchmark | Pure local |
| Config | Hydra + OmegaConf | Composable, override-friendly, reproducible run capture | — |
| Tracking | Weights & Biases (optional) | Central dashboard for losses/metrics/hyperparameters across runs | Personal free tier; **offline mode** keeps the core dependency-free |
| Data/model versioning | DVC + Google Drive remote (optional) | Keeps large data/checkpoints out of git while versioning them | Drive as free remote; local cache works without it |
| Testing/quality | pytest, ruff, black, isort, pre-commit | Fast, standard, enforceable | — |
| CI | GitHub Actions | Lint + test on push; free for public repos | Free tier |
| Serving (stretch) | FastAPI on Render | Simple REST `/predict`; Render has a free web-service tier | Free tier (cold starts acceptable) |
| UI (stretch) | Streamlit Community Cloud | Fast interactive dashboard straight from the repo | Free tier |

**Deliberate non-choices for the core:** no feature store, no orchestration engine
(Airflow/Prefect), no model registry service, no distributed training. They are overkill
for this data scale and would add operational weight without improving the deliverable. The
DVC pipeline (`dvc.yaml`) provides "just enough" orchestration for the stages above.

## 6. Concept-to-code map

| Concept | Package location | Notes |
|---|---|---|
| Ingestion / synthetic generation | `src/polymer_pipeline/data/` | `load.py`, `generate.py` |
| Validation / schema | `src/polymer_pipeline/data/validate.py` | pandas/pydantic contracts |
| Splitting | `src/polymer_pipeline/data/splits.py` | grouped + stratified |
| Feature engineering + transforms | `src/polymer_pipeline/features/` | fit-on-train; artifact persistence |
| Classical baselines | `src/polymer_pipeline/models/baselines.py` | sklearn/xgboost wrappers |
| PyTorch model + LightningModule | `src/polymer_pipeline/models/mlp.py` | `nn.Module` + Lightning wrapper |
| Training entry point | `src/polymer_pipeline/train.py` | Hydra `@hydra.main` |
| Evaluation entry point | `src/polymer_pipeline/evaluate.py` | held-out only; writes report |
| Metrics + plots | `src/polymer_pipeline/evaluation/` | `metrics.py`, `plots.py`, `report.py` |
| Utilities (seed, io, logging) | `src/polymer_pipeline/utils/` | `seed_everything`, artifact io |
| Serving (stretch) | `app/main.py` (FastAPI), `app/frontend.py` (Streamlit) | reuse preprocess artifacts |

## 7. Reproducibility & determinism (see ENGINEERING_STANDARDS.md for specifics)

- One seed → `random`, `numpy`, `torch` (and CUDA where relevant).
- Deterministic flags enabled where they don't break required ops; residual nondeterminism
  is documented as the "tolerance" within which results must match.
- Split indices, resolved config, and library versions are captured per run so any number in
  a report can be reproduced from a clean environment.
