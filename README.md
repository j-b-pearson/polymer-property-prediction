# Polymer Property-Prediction Pipeline

Status: Work in progress

A regression pipeline that predicts polymer properties (glass transition temperature, tensile strength, melt flow index, elongation at break) from formulation and process settings. It currently runs on a synthetic data generator, not on real measurements.

## Why it matters for chemistry

In formulation work, each new recipe means a batch, a cure and a round of testing. A model that ranks candidate recipes before anyone mixes them can cut the number of lab runs. Formulation data also has quirks that generic ML pipelines get wrong:

- Composition fractions sum to 1, so they are not independent features.
- Replicate batches of the same recipe are near-duplicates. A random row split leaks them between train and test and makes the model look better than it is.

This project handles both explicitly.

## How to run

Python 3.11.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"            # or: pip install -r requirements.txt && pip install -e .

python -m polymer_pipeline.data.generate          # synthetic dataset -> data/raw/
python -m polymer_pipeline.data.build_features    # validation, splits, fitted preprocessing
python -m polymer_pipeline.models.baselines       # grouped CV -> reports/baselines_cv.md
pytest -q
```

All settings come from Hydra configs in `configs/`. The global seed is 42.

## Method choices

- **Synthetic data with a known answer.** The generator (`configs/data/synthetic.yaml`) builds 300 formulations with 3 replicates each (900 rows). Targets come from written-down structure-property rules (for example, more crosslinker raises Tg, more plasticizer lowers it, tensile strength peaks at a middle filler level) plus noise, missing cells and outliers. Every row is tagged `data_source="synthetic"`.
- **Log-ratio transform for composition.** The five composition fractions are closed (they sum to 1). They go through a centered log-ratio (CLR) transform after zero replacement, so linear models do not see a singular, constrained feature set. ILR and drop-one are also implemented.
- **Formulation-grouped splits.** All replicates of a recipe stay in the same split. Train/val/test is 70/15/15 by formulation, stratified on binned Tg. Cross-validation uses `StratifiedGroupKFold` on the same `formulation_id` groups, and each fold checks that no group appears on both sides.
- **Preprocessing fit on train only.** Scaling, imputation and one-hot encoding are fit inside each training fold and saved for reuse at inference.
- **Classical baselines first.** Mean predictor, linear, ridge, lasso, random forest and XGBoost, all with untuned defaults. A neural network is only worth adding if it beats these.
- **Test set untouched.** The held-out test split has not been scored. It is reserved for one final evaluation.

## Results

From a run in this repo on synthetic data only. Grouped 5-fold CV on the training split (630 rows, 210 formulations), seed 42. Mean (std) over folds, in physical units. Full tables: [reports/baselines_cv.md](reports/baselines_cv.md).

Glass transition temperature (°C), the primary target:

| Model | RMSE | MAE | R2 |
|---|---|---|---|
| Mean predictor | 35.5 (1.1) | 28.4 (0.5) | 0.00 |
| Linear | 16.0 (2.4) | 12.4 (1.6) | 0.79 (0.06) |
| Ridge | 16.0 (2.4) | 12.4 (1.6) | 0.79 (0.06) |
| Lasso | 16.0 (2.4) | 12.4 (1.6) | 0.79 (0.06) |
| Random forest | 19.5 (2.2) | 15.6 (2.0) | 0.70 (0.07) |
| XGBoost | 17.5 (1.4) | 13.9 (1.4) | 0.76 (0.04) |

Best model on the other targets:

| Target | Best model | RMSE | R2 |
|---|---|---|---|
| Tensile strength (MPa) | Lasso | 10.8 (0.4) | 0.46 (0.07) |
| Melt flow index | XGBoost | 1.14 (0.30) | 0.56 (0.18) |
| Elongation at break (%) | XGBoost | 30.7 (3.9) | 0.85 (0.02) |

What this shows and does not show:

- Linear models win on Tg because the generator's Tg rule is mostly linear in the inputs. That is a property of the synthetic data, not a finding about real polymers.
- Trees win on elongation, where the generator has stronger nonlinear terms.
- No model reaches the brief's placeholder target of R2 0.85 on Tg yet. Models are untuned.
- These are CV numbers on the training split. There are no held-out test numbers yet.

## Status

Done:

- Synthetic generator, schema validation, grouped and stratified splits.
- Composition transforms (CLR, ILR, drop-one) and a train-only preprocessing pipeline with saved artifacts.
- Classical baselines with grouped cross-validation.
- 74 unit tests.

Not done:

- Hyperparameter search for the baselines.
- PyTorch MLP (Lightning), training entry point and held-out evaluation.
- Parity plots, residuals and feature importance.
- Any run on real data.

## Next steps

1. Tune the tree and linear baselines inside the grouped CV.
2. Build the MLP and compare it with the best baseline on the same folds.
3. Score the held-out test split once, with diagnostics.
4. Swap in a real public polymer dataset through the existing loader stub.

Specs for each phase are in [docs/](docs/). [CLAUDE.md](CLAUDE.md) holds the rules the coding agents follow in this repo.
