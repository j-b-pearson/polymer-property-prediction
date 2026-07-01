# Evaluation Protocol

How model quality is measured, compared, and reported. Evaluation is where leakage discipline
pays off — the held-out test set is scored **once**, at the end, and everything before it uses
only train/validation via cross-validation.

Entry point: `evaluate.py`. Metrics/plots/report live in `src/polymer_pipeline/evaluation/`.

---

## 1. The one rule that governs this document

**The held-out test set is loaded and scored exactly once, by `evaluate.py`, after model
selection is frozen.** No feature choice, hyperparameter, threshold, or plot inspection may be
informed by test performance. All development-time comparison uses cross-validation on the train
split. (Golden Rule in `CLAUDE.md`; enforceable by keeping the test indices read-only outside
`evaluate.py`.)

## 2. Metrics

Report all of the following for the primary target (and per-target for multi-target), always in
**original physical units** (invert any target transform before computing metrics).

| Metric | Definition / meaning | Notes |
|---|---|---|
| **RMSE** | root mean squared error | Primary headline metric; penalizes large misses; same units as target |
| **MAE** | mean absolute error | Robust, interpretable typical error |
| **R²** | coefficient of determination | Fraction of variance explained; compare across models on the same split |
| **MedAE** | median absolute error | Outlier-robust central error |
| **MAPE / sMAPE** | (symmetric) mean absolute percentage error | **Only** when the target is safely away from zero; skip or use sMAPE if the target crosses/near zero (e.g. some Tg in °C). State which was used |
| **Max error** | worst single-sample error | Surfaces tail behavior relevant to safety-critical screening |

Pick **one** primary metric for model selection (default **RMSE** on the primary target, or mean
standardized RMSE across targets for multi-target) and hold it fixed so comparisons are principled.

## 3. Validation strategy (development time)

- **Cross-validation on the train split** using **grouped** folds by `formulation_id` (and
  stratified by binned target where skewed), matching the split logic in `DATA_SPEC.md` §5.
- Report each candidate's CV metric as **mean ± std across folds** — the std matters as much as the
  mean; a slightly-better-but-high-variance model may be worse in practice.
- Use CV to: tune hyperparameters (baselines and MLP), choose the composition transform, and select
  the champion. The test set is never in any fold.

## 4. Model selection (Phase [5])

1. Collect CV metrics for every candidate: baselines (dummy, linear/ridge/lasso, RF, XGBoost/LightGBM)
   and MLP configuration(s).
2. Rank by the fixed primary metric; break ties by variance and by simplicity (prefer the simpler
   model when differences are within noise — the honest, defensible choice).
3. Freeze **one champion** (model + exact config + preprocessing bundle). Only this is evaluated on
   the test set.
4. Record the full comparison table (all candidates, CV mean ± std) in the report, so the champion's
   selection is transparent — including cases where a baseline wins.

## 5. Held-out evaluation (Phase [6])

`evaluate.py run_id=<id>`:
1. Load the champion model **bundle** (checkpoint + preprocessing artifacts + feature manifest);
   assert manifest/`input_dim` consistency.
2. Load the **test** split indices (first and only use), transform with the persisted pipeline
   (transform, never fit), predict, and invert any target transform.
3. Compute all §2 metrics on the test set.
4. Generate all §6 diagnostics.
5. Write everything to `artifacts/reports/<run_id>/` and render the model card (§7).
6. Also report the **best baseline** on the same test set alongside the champion, so the neural
   network's value (or lack thereof) is explicit and honest.

## 6. Diagnostics (required in the report)

- **Parity plot** (predicted vs. actual) with the y = x line and R²/RMSE annotated; one per target.
  Points hugging the diagonal ⇒ good; systematic curvature ⇒ bias/underfit.
- **Residual plots:** residuals vs. predicted (look for heteroscedastic funnels or trends) and a
  residual histogram/QQ (are errors roughly centered and symmetric?).
- **Error vs. target magnitude:** does the model degrade at extreme property values (often the most
  interesting formulations)?
- **Learning curve:** train/val loss vs. epochs (over/underfitting diagnosis) and, ideally,
  performance vs. training-set size (does more data help — is the ceiling data or model?).
- **Error slices:** metrics broken down by `polymer_class` / `catalyst_type` and by target-value
  quantile, to expose subgroups where the model is weak.
- **Baseline overlay:** champion vs. best baseline on the same plots/metrics.

## 7. Interpretability (required)

Predictions must be explainable to a materials scientist in terms of physically meaningful inputs.

- **Permutation importance** on the validation/test features — model-agnostic, works for baselines
  and the MLP. Primary importance method.
- **SHAP values** (e.g. `KernelExplainer` for the MLP, `TreeExplainer` for tree baselines) for
  richer per-feature and per-prediction attributions, if runtime permits. Include a global
  importance summary and at least one local explanation example.
- **Sanity check against domain intuition:** confirm the recovered drivers align with expectations
  encoded in the synthetic generator (e.g. crosslinker/MW push Tg up, plasticizer pushes it down).
  A mismatch is a signal to investigate leakage or a bug — not something to paper over.
- For linear baselines, report standardized coefficients as a simple, transparent importance view.

## 8. Report & model card (Phase [6] output)

`evaluate.py` writes a self-contained report to `artifacts/reports/<run_id>/` containing:
- **Run identity:** `run_id`, resolved config, seed, library versions, git commit, and **data
  provenance** (`synthetic` vs. real — always stated).
- **Dataset summary:** sample counts per split, target distribution, feature groups, missingness.
- **Model card:** model type + architecture/hyperparameters, intended use, and **limitations**
  (e.g. "trained on synthetic data — not validated against physical measurements"; valid input
  ranges; do not extrapolate beyond training ranges).
- **Results:** the full model-comparison table (CV mean ± std for all candidates) and the held-out
  metrics for the champion **and** the best baseline.
- **Diagnostics:** all §6 plots and §7 importance summaries.
- **Honest conclusion:** whether the neural network beat the baseline, and by how much, with the
  practical takeaway. Reporting "the baseline won" is a successful, credible outcome — do not tune
  on test to avoid it.

Prefer a reproducible rendered artifact (Markdown and/or HTML with embedded plots) generated by
`evaluation/report.py`, so the report regenerates deterministically from a run's outputs.

## 9. Acceptance thresholds

- **Process gates (must pass):** single-use test set (auditable in code), fit-on-train transforms,
  baseline comparison present, interpretability present, report generated.
- **Performance targets (ratify after Phase 1):** on the synthetic dataset, held-out **R² ≥ 0.85**
  and **MAPE ≤ 10%** (or sMAPE where appropriate) on the primary target, with the MLP within noise
  of or better than the best tree baseline. Update these once real baseline numbers exist; a
  well-run project that reports missing a target honestly is preferable to one that hits a target by
  leaking.

## 10. Common evaluation pitfalls to avoid

- Reporting metrics without naming the split, seed, and units.
- Using MAPE on a target that can be near/below zero (Tg in °C) — inflates or explodes; use sMAPE or
  absolute metrics.
- Computing metrics on transformed targets and forgetting to invert to physical units.
- Selecting a model on a single CV fold or on validation-of-one-split rather than proper CV mean ± std.
- Any glance at test performance before the champion is frozen — that silently turns the test set
  into a validation set and voids the headline numbers.
