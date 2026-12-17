# Model Specification

Defines the models to build: the required classical baselines, the primary PyTorch neural
network, the multi-target variant, and the full training procedure. All models consume the
model-ready features from `DATA_SPEC.md` and are configured via `configs/` (no hardcoding).

Default task (per `PROJECT_BRIEF.md`): single-target regression on `glass_transition_c`, with
multi-target supported by config.

---

## 1. Baselines (required, not optional)

On tabular data, well-tuned gradient-boosted trees are frequently the strongest model. The
neural network only "wins" if it beats or matches the best of these on **held-out** metrics.
Baselines are trained and cross-validated on the training split; the test set is untouched.

Implement in `models/baselines.py`, each behind a common `fit/predict` interface so evaluation
treats them uniformly:

1. **Mean / median regressor** — trivial reference (`DummyRegressor`); any real model must beat it.
2. **Linear regression** — plus **Ridge** and **Lasso** (L2/L1) to handle the collinearity that
   compositional features introduce. Use the log-ratio-transformed or `drop_one` composition path
   (see `DATA_SPEC.md` §3) for linear models.
3. **Random Forest regressor** — robust nonlinear baseline, minimal tuning.
4. **Gradient-boosted trees** — **XGBoost** and/or **LightGBM**. This is the primary bar to clear.
   Tune a small, documented hyperparameter grid (n_estimators, max_depth/num_leaves, learning_rate,
   subsample, regularization) via grouped/stratified CV on train only.

For each baseline, log CV metrics (mean ± std across folds) so model selection compares like with
like against the MLP. Persist fitted baselines to `artifacts/models/baselines/`.

## 2. Primary model — PyTorch MLP

Tabular regression workhorse: a feed-forward network with normalization and dropout. Implemented
as an `nn.Module` and wrapped in a `LightningModule` (`models/mlp.py`).

### 2.1 Architecture

```
Input features (from feature_manifest, ordered)
        │
        ▼
[ optional categorical embeddings ]   # if using embeddings instead of one-hot (see §2.2)
        │  concat with continuous features
        ▼
┌───────────────── Hidden block × N ─────────────────┐
│  Linear(in → h)                                     │
│  Normalization (BatchNorm1d  |  LayerNorm)          │
│  Activation (ReLU  |  GELU)                          │
│  Dropout(p)                                          │
└─────────────────────────────────────────────────────┘   (repeat for each hidden dim)
        │
        ▼
Linear(h_last → n_targets)     # 1 node single-target; K nodes multi-target
        │
        ▼
(optional) inverse target transform at inference for reporting in original units
```

Configurable in `configs/model/mlp.yaml`:
- `hidden_dims`: list, e.g. `[256, 128, 64]`.
- `activation`: `relu` | `gelu`.
- `norm`: `batchnorm` | `layernorm` | `none`. (BatchNorm often helps tabular MLPs but interacts
  with small batch sizes; LayerNorm is a stable alternative.)
- `dropout`: float, e.g. `0.1–0.3`.
- `n_targets`: derived from the active target list.
- `input_dim`: derived from the feature manifest (assert it matches at load time).

Keep the module small and well-regularized — the datasets here are modest, so depth/width should
be tuned against validation loss, not maximized.

### 2.2 Categorical handling (choose per config)
- **One-hot (default):** categoricals arrive already encoded from the feature pipeline; the MLP
  sees a flat vector. Simplest, works well for low cardinality.
- **Embeddings (optional):** for higher-cardinality categoricals, pass integer-encoded categories
  through `nn.Embedding` layers, concatenate with continuous features before the hidden block. The
  feature manifest must then expose raw integer category indices (not one-hot). Document which mode a
  run used.

### 2.3 Loss functions
- Default **Huber loss** (a.k.a. smooth L1) — less sensitive to the outliers common in physical
  measurements than pure MSE. **MSE** and **MAE** available via config.
- **Multi-target:** sum (or configurable weighted sum) of per-target losses computed on
  standardized targets so differing scales don't let one target dominate. Report per-target metrics
  in original units (invert the standardization).
- Optionally support a small **physically-motivated penalty** later (e.g. non-negativity of a
  strictly positive target) — out of scope for the core, noted for extension.

### 2.4 Optimizer & schedule
- **AdamW** (decoupled weight decay). Config: `lr`, `weight_decay`, `betas`.
- **Cosine-annealing LR scheduler** (optionally with warmup). Config: `max_epochs`, `warmup_epochs`,
  `min_lr`.
- **Gradient clipping** (config `grad_clip_norm`) for stability.
- **Batch size** configurable; note BatchNorm sensitivity at very small batch sizes.

### 2.5 Regularization & stability
- Dropout (§2.1), weight decay (AdamW), early stopping (§3), and gradient clipping.
- Optional input noise / mixup left as a future experiment, not core.

## 3. Training procedure (Phase [4b])

Entry point `train.py` (Hydra `@hydra.main`). Steps:
1. `seed_everything(cfg.seed)` (one utility → random/numpy/torch/CUDA).
2. Load split indices and the persisted feature pipeline; build train/val tensors/datasets and
   `DataLoader`s. **Assert** the input dimension matches the feature manifest.
3. Instantiate the `LightningModule` from config.
4. Configure the `Trainer` with:
   - **EarlyStopping** on `val_loss` (config `patience`, `min_delta`).
   - **ModelCheckpoint** saving the best `val_loss` checkpoint to
     `artifacts/models/mlp/<run_id>/`.
   - **LearningRateMonitor**, deterministic flags (see `ENGINEERING_STANDARDS.md`), and the logger
     (W&B if enabled, else a local/CSV logger — never a hard W&B dependency).
   - `max_epochs`, `accelerator`/`devices` from config (CPU/GPU/Colab-friendly).
5. `trainer.fit(...)`. Log train/val loss and validation metrics (RMSE/MAE/R²) every epoch.
6. Stamp the fully-resolved config and library versions into the run directory.

Training **must not** touch the test split. Model selection (Phase [5]) compares CV/validation
metrics across baselines and MLP configs and picks a single champion + config to carry to
held-out evaluation.

## 4. Multi-target regression (decision D3)

To enable, set multiple targets in `configs/data/`. The MLP's output layer widens to `K` nodes
(shared trunk, one head per target — the simplest effective design). Targets are standardized for
the loss and de-standardized for reporting. Baselines handle multi-target either natively
(sklearn multi-output) or via one model per target; the evaluation reports **per-target** metrics
and an aggregate. Keep single-target as the default so the core deliverable stays focused.

## 5. Optional — uncertainty (stretch)

Materials scientists value knowing when to trust a prediction. Two lightweight, documented options
(neither is core):
- **MC-Dropout:** keep dropout active at inference, sample `T` forward passes, report predictive
  mean and std as an interval.
- **Deep ensemble:** train `M` MLPs with different seeds; report mean and spread.

If implemented, evaluation adds calibration/interval diagnostics; otherwise omit cleanly.

## 6. Model configuration schema (illustrative)

`configs/model/mlp.yaml` (values illustrative — tune against validation):
```yaml
name: mlp
input_dim: null          # filled from feature_manifest at load; asserted to match
hidden_dims: [256, 128, 64]
activation: gelu
norm: batchnorm
dropout: 0.2
n_targets: 1             # set from active targets
loss: huber              # huber | mse | mae
optimizer:
  name: adamw
  lr: 1.0e-3
  weight_decay: 1.0e-4
scheduler:
  name: cosine
  warmup_epochs: 5
  min_lr: 1.0e-5
grad_clip_norm: 1.0
```

`configs/trainer/default.yaml`:
```yaml
max_epochs: 100
batch_size: 128
accelerator: auto
devices: auto
deterministic: true
early_stopping:
  monitor: val_loss
  patience: 15
  min_delta: 1.0e-4
checkpoint:
  monitor: val_loss
  mode: min
  save_top_k: 1
```

`configs/model/baseline_xgboost.yaml` and analogous files hold baseline hyperparameters and the
small CV search grid.

## 7. Definition of a valid trained model

A model artifact is only usable if it ships as a **bundle** with the exact preprocessing artifacts
it was trained against (scaler/encoder/imputer + `feature_manifest.json`), linked by config hash.
At load time, code asserts the manifest's `input_dim` and feature order match the checkpoint's
expectations; a mismatch is a hard error, never a silent reshape. This guarantees training and
inference (including the stretch serving layer) apply identical transformations.
