# Deployment & Serving (Stretch)

Everything here is **beyond the core deliverable** (which ends at held-out evaluation). It's
documented so the serving layer can be added cleanly later. The non-negotiable requirement:
**inference must reuse the exact preprocessing bundle from training** so predictions in
production match predictions in development bit-for-bit on the same input.

Corresponds to Roadmap Phase 6. Lives under `app/`. Free-tier targets: Render (API) and
Streamlit Community Cloud (UI).

---

## 1. Inference parity — the core requirement

The most common production bug in ML is **training/serving skew**: the API preprocesses inputs
differently from training. This project prevents it structurally:

- The API loads the **same persisted artifacts** the model was trained with — the fitted
  scaler/encoder/imputer, the composition transform (with its basis/δ), the target transform, and
  `feature_manifest.json` — as a bundle linked by config hash (`MODEL_SPEC.md` §7).
- Input features are constructed **in the manifest's column order**; the code asserts the
  constructed vector's dimension matches the manifest before predicting. A mismatch is a hard error.
- The model runs in `eval()` mode with gradients disabled; any target transform is inverted so the
  response is in physical units.
- A parity test (Roadmap Phase 6) feeds fixed inputs through both the training pipeline and the API
  and asserts identical predictions.

## 2. FastAPI service (`app/main.py`)

### Endpoints
- `POST /predict` — accepts one sample (or a batch), returns predicted property/properties in
  physical units. Optionally returns an uncertainty interval if the model supports it
  (`MODEL_SPEC.md` §5).
- `GET /health` — liveness/readiness (model + artifacts loaded).
- `GET /metadata` — model type, `run_id`, target name(s), valid input ranges (from the schema), and
  data provenance (**synthetic vs. real** — always surfaced so callers know the model's basis).

### Request/response contract
- Validate the payload with a **pydantic** model mirroring the input schema (`DATA_SPEC.md` §1):
  correct fields, types, and physical-range bounds; reject unknown categoricals per the encoder's
  policy. Return clear 4xx errors on invalid input.
- Enforce (or at least warn on) the **compositional closure** for the fraction group, matching
  training-time validation.
- Response includes the prediction(s), the `run_id`/model version used, and units.

### Loading strategy
- On startup, load the champion bundle once (model + preprocessing artifacts + manifest) into app
  state; fail fast if artifacts are missing or inconsistent with the checkpoint.
- Keep the model on CPU by default (free-tier friendly); make device configurable.

### Guardrails
- **Do not extrapolate silently:** if inputs fall outside the training ranges recorded in the
  manifest/schema, flag it in the response (out-of-distribution warning) rather than returning a
  confident number for an unsupported region.
- Never accept a payload that reconfigures the model or points at arbitrary artifact paths; the
  served model is fixed at deploy time.

## 3. Containerization (`app/Dockerfile`)

- Base on a slim Python 3.11 image; install the package (`pip install .`) plus serving extras.
- Copy in the champion **bundle** (or mount it / pull via DVC at build/boot) so the image is
  self-contained and reproducible.
- Expose the API port; run with a production server (e.g. `uvicorn`/`gunicorn` workers sized for the
  free tier).
- Goal: the container behaves identically locally and on Render.

## 4. Deploy: Render (API) + Streamlit Cloud (UI) — free tiers

- **Render (Web Service, free tier):** connect the repo, build the container (or use a Python
  environment), set the start command, and configure any env vars (none secret are required for the
  core model). Note free-tier **cold starts**: the first request after idle may be slow — acceptable
  for a portfolio demo; document it.
- **Streamlit Community Cloud:** point at `app/frontend.py`; it builds from the repo. Set the API base
  URL via config/secret if the UI calls the FastAPI service; otherwise the UI can load the bundle
  directly for a single-process demo.
- Keep secrets (if any, e.g. `WANDB_API_KEY`) in the platform's secret store, never in the repo.

## 5. Streamlit UI (`app/frontend.py`)

- **Inputs:** sliders/number inputs for continuous formulation and process parameters (bounded to the
  schema's physical ranges), and dropdowns for categoricals (catalyst/reactor/polymer class).
- **Compositional inputs:** present the fraction group so it stays valid (e.g. normalize-to-1 helper or
  a warning when the group doesn't sum to 1.0), matching training-time expectations.
- **Action:** "Predict" sends a request to `/predict` (or calls the local bundle) and displays the
  predicted property/properties, in physical units, with any uncertainty interval.
- **Context for trust:** show the model's `run_id`, an OOD warning when inputs leave training ranges,
  and a clear **"synthetic-data model"** banner when provenance is synthetic, so no one mistakes a demo
  for a validated instrument.
- Optionally visualize local feature attributions (e.g. SHAP for the submitted input) to explain the
  prediction.

## 6. Monitoring & operations (lightweight)

Free-tier appropriate, optional:
- Structured request/latency logging on the API.
- Basic input-distribution logging to spot drift vs. training ranges over time (no PII; inputs are
  formulation/process numbers).
- A documented rollback: deploying a different `run_id` bundle swaps the served model.

## 7. Explicit limitations to state in the UI/API and model card

- If trained on **synthetic** data, the model is a demonstration of the pipeline, **not** a validated
  predictor of real materials — surface this prominently.
- Predictions are only trustworthy **within** the training input ranges; extrapolation is flagged, not
  hidden.
- The model reflects statistical correlations in its training data, not verified physical causation.

## 8. Security notes (serving)

- The served model and its artifact paths are fixed at deploy time; the API never loads arbitrary
  files or executes instructions contained in a request payload.
- Validate and bound every incoming field; reject malformed input with a clear error rather than
  coercing it.
- No secrets in the image or repo; use platform secret stores. Don't log secrets or full raw payloads
  containing anything sensitive.
