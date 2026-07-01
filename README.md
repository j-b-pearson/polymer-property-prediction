# Polymer Property-Prediction Pipeline

A reproducible regression pipeline that predicts polymer material properties (e.g.
glass-transition temperature, tensile strength, melt-flow index) from **formulation**
and **process** parameters. The project spans the full applied-ML lifecycle: data
ingestion and validation → feature engineering → baseline modeling → a PyTorch neural
network → rigorous **held-out** evaluation, with optional serving and UI layers.

Built to run entirely on free-tier / local infrastructure, and structured so that
autonomous coding agents can build it phase by phase from the specs in `docs/`.

---

## Core goal

> Predict continuous polymer properties from tabular formulation + process inputs,
> from feature engineering through held-out evaluation, in Python + PyTorch — with
> a strong classical-ML baseline the neural network must beat or match to justify its
> complexity.

Everything from data ingestion to the final held-out test report is **in scope**.
Serving (FastAPI), a Streamlit UI, containerization, and molecular-structure
(SMILES) features are documented as **stretch phases** beyond the core deliverable.

## Status

Greenfield. This repository currently contains **specifications only**. No source
code has been written yet. Build order is defined in [`docs/ROADMAP.md`](docs/ROADMAP.md).

## Tech stack (summary)

| Concern | Choice | Notes |
|---|---|---|
| Language | Python 3.11 | Type-hinted throughout |
| DL framework | PyTorch + PyTorch Lightning | Lightning removes training-loop boilerplate |
| Classical baselines | scikit-learn, XGBoost / LightGBM | Trees are the benchmark to beat on tabular data |
| Config | Hydra + OmegaConf (YAML) | All runs are config-driven and reproducible |
| Experiment tracking | Weights & Biases (optional, offline fallback) | Never a hard dependency for the core pipeline |
| Data/model versioning | DVC + Google Drive remote (optional) | Keeps large artifacts out of git |
| Testing / quality | pytest, ruff, black, isort, pre-commit | Enforced in CI |
| CI | GitHub Actions | Lint + test on every push |
| Serving (stretch) | FastAPI on Render free tier | `/predict` endpoint |
| UI (stretch) | Streamlit Community Cloud | Interactive parameter sliders |

Full rationale and free-tier notes: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Repository layout

```
polymer-prediction-pipeline/
├── README.md                 # You are here
├── CLAUDE.md                 # Operating manual for coding agents (read first)
├── docs/
│   ├── PROJECT_BRIEF.md      # Problem, objectives, scope, success criteria, open decisions
│   ├── ARCHITECTURE.md       # System design, pipeline phases, data flow, stack rationale
│   ├── DATA_SPEC.md          # Schema, feature engineering, preprocessing, synthetic generator
│   ├── MODEL_SPEC.md         # Baselines + PyTorch model, loss, optimizer, training procedure
│   ├── EVALUATION.md         # Metrics, held-out protocol, diagnostics, interpretability, model card
│   ├── ENGINEERING_STANDARDS.md  # Repo conventions, tooling, testing, reproducibility, CI
│   ├── ROADMAP.md            # Phased build plan with checklists and acceptance criteria
│   └── DEPLOYMENT.md         # (Stretch) FastAPI + Docker + Streamlit serving
│
│   # --- Created during the build (see ROADMAP Phase 0) ---
├── configs/                  # Hydra config groups (data, model, train, eval)
├── data/                     # Git-ignored; DVC-tracked (raw/, interim/, processed/)
├── artifacts/                # Git-ignored; scalers, encoders, checkpoints, reports
├── notebooks/                # EDA only — never a source of truth for the pipeline
├── src/polymer_pipeline/     # Installable package (data, features, models, train, evaluate)
├── tests/                    # pytest suite
├── app/                      # (Stretch) FastAPI + Streamlit + Dockerfile
├── .github/workflows/        # CI pipelines
├── pyproject.toml
├── dvc.yaml
└── .pre-commit-config.yaml
```

## Quickstart (target developer experience)

The commands below describe the intended UX **after Phase 0–4 are built**. They are
the acceptance target for the CLI, not yet runnable.

```bash
# 1. Install (editable, with dev extras)
pip install -e ".[dev]"
pre-commit install

# 2. Generate a synthetic dataset so the whole pipeline runs with zero external data
python -m polymer_pipeline.data.generate --config-name synthetic n_samples=5000

# 3. Build features + splits + persist preprocessing artifacts
python -m polymer_pipeline.data.build_features

# 4. Fit the classical baselines (the benchmark to beat)
python -m polymer_pipeline.train baseline=xgboost

# 5. Train the PyTorch MLP
python -m polymer_pipeline.train model=mlp trainer.max_epochs=100

# 6. Evaluate the chosen model ONCE on the held-out test set → writes a report
python -m polymer_pipeline.evaluate run_id=<run_id>
```

## Where to start

1. Read [`CLAUDE.md`](CLAUDE.md) — how work is done in this repo and the guardrails.
2. Read [`docs/PROJECT_BRIEF.md`](docs/PROJECT_BRIEF.md) — what we're building and why, plus **open decisions** to confirm.
3. Read [`docs/ROADMAP.md`](docs/ROADMAP.md) — pick the next unchecked task and build it against its spec.

## Open decisions (confirm before/early in the build)

These are flagged throughout the specs. Sensible defaults are chosen so work can start
immediately, but the project owner should confirm:

- **Inputs:** tabular-only (default) vs. also ingesting chemical structure via SMILES. Core path is tabular; SMILES is a documented extension.
- **Data source:** synthetic generator (default, unblocks everything) vs. a specific real dataset to swap in.
- **Targets:** single-property vs. multi-target regression. Pipeline supports both; default config targets one property with a clear path to multi-task.

See [`docs/PROJECT_BRIEF.md`](docs/PROJECT_BRIEF.md#open-decisions) for details.
