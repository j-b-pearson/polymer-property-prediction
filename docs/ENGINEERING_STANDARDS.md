# Engineering Standards

Conventions every contributor (human or agent) follows so the repo stays consistent,
reproducible, and reviewable. Where this doc and a task disagree, this doc wins unless a
Golden Rule in `CLAUDE.md` is at stake.

---

## 1. Language, packaging, environment

- **Python 3.11.** Type hints on all public functions/classes.
- **Package layout: `src/` layout.** The importable package is `polymer_pipeline`, living at
  `src/polymer_pipeline/`. Install editable: `pip install -e ".[dev]"`.
- **Dependency management via `pyproject.toml`** (PEP 621). Pin sensible lower bounds; record every
  new dependency there with a one-line justification in the commit body. A `requirements.txt` may be
  generated for environments (e.g. Colab) that expect it, but `pyproject.toml` is the source of truth.
- **No global state / no notebook imports in `src/`.** Notebooks may import from the package, never
  the reverse.

## 2. Repository structure (target)

```
polymer-prediction-pipeline/
├── src/polymer_pipeline/
│   ├── __init__.py
│   ├── data/
│   │   ├── generate.py        # synthetic data (Phase 0)
│   │   ├── load.py            # real-data loader → canonical schema
│   │   ├── validate.py        # data contract / schema checks
│   │   ├── splits.py          # grouped + stratified splitting
│   │   └── build_features.py  # orchestrates validate→split→feature pipeline, persists artifacts
│   ├── features/
│   │   ├── composition.py     # clr/ilr/drop_one transforms
│   │   ├── pipeline.py        # sklearn ColumnTransformer/Pipeline assembly
│   │   └── manifest.py        # feature_manifest.json read/write
│   ├── models/
│   │   ├── baselines.py       # dummy/linear/ridge/lasso/RF/xgboost/lightgbm
│   │   └── mlp.py             # nn.Module + LightningModule
│   ├── evaluation/
│   │   ├── metrics.py
│   │   ├── plots.py           # parity, residual, learning-curve, slices
│   │   ├── importance.py      # permutation importance, SHAP
│   │   └── report.py          # renders report + model card
│   ├── utils/
│   │   ├── seeds.py           # seed_everything
│   │   ├── io.py              # artifact save/load, run dirs, hashing
│   │   └── logging.py         # logging config
│   ├── train.py               # Hydra entry point
│   └── evaluate.py            # Hydra entry point (held-out only)
├── configs/
│   ├── config.yaml            # top-level defaults + global seed
│   ├── data/                  # schema.yaml, synthetic.yaml, real.yaml
│   ├── features/              # composition transform, scaling, encoding options
│   ├── model/                 # mlp.yaml, baseline_*.yaml
│   ├── trainer/               # default.yaml
│   └── eval/                  # metrics, plots, thresholds
├── tests/                     # mirrors src/ structure
├── notebooks/                 # EDA only
├── data/                      # git-ignored, DVC-tracked (raw/ interim/ processed/)
├── artifacts/                 # git-ignored (preprocess/ models/ reports/)
├── app/                       # STRETCH: main.py (FastAPI), frontend.py (Streamlit), Dockerfile
├── .github/workflows/ci.yml
├── dvc.yaml
├── pyproject.toml
├── .pre-commit-config.yaml
├── .gitignore
├── .env.example               # documents optional env vars; never commit real .env
├── CLAUDE.md
└── README.md
```

## 3. Configuration (Hydra)

- Every entry point is a Hydra app; runs are fully described by their composed config.
- Config **groups** live under `configs/` (data/features/model/trainer/eval); `config.yaml` sets
  defaults and the global `seed`.
- Overrides via CLI, e.g. `python -m polymer_pipeline.train model=mlp trainer.max_epochs=200 seed=7`.
- The resolved config is written into each run's output directory; nothing that affects results is
  hidden outside config.

## 4. Reproducibility & determinism

- **One seed** (`cfg.seed`) flows through a single `seed_everything(seed)` utility → Python `random`,
  `numpy`, `torch` (CPU + CUDA). Lightning's `seed_everything` may back it.
- Enable deterministic behavior where feasible: `torch.use_deterministic_algorithms(True)` /
  cuDNN deterministic flags, and set `Trainer(deterministic=True)`. Where an op has no deterministic
  implementation, document the exception and the resulting numeric **tolerance** within which two
  runs must match.
- **DataLoader** determinism: seed workers, fix shuffling via the global seed.
- Each run records: resolved config, seed, git commit hash, and key library versions (a small
  `env.json`). Any number in a report must be reproducible from a clean clone using these.

## 5. Data & artifacts hygiene

- **Never commit** anything under `data/` or `artifacts/` to git. `.gitignore` excludes them; **DVC**
  versions them.
- Fitted transformers, checkpoints, and reports are artifacts, tracked by DVC (optional remote) — not
  git blobs.
- Persist the **preprocessing bundle** with every model (see `MODEL_SPEC.md` §7). A checkpoint without
  its bundle is invalid.

### Artifact naming
- Runs get a stable `run_id` (timestamp + short config hash). Run outputs go under
  `artifacts/models/<model>/<run_id>/` and `artifacts/reports/<run_id>/`.
- Preprocessing artifacts are keyed by a **config hash** and referenced from the feature manifest so
  model↔preprocess linkage is explicit and mismatches are caught at load time.

## 6. Code style & quality

- **Formatters/linters:** `black` (format), `isort` (imports), `ruff` (lint; may subsume flake8).
  All must pass; CI enforces.
- **Type checking:** optional `mypy` on the package is encouraged; at minimum keep annotations honest.
- **Docstrings** explain *intent and contracts* (shapes, units, side effects), not syntax. Public
  functions state input/output shapes and any fitted-state assumptions.
- **Logging** via the stdlib `logging` module (module-level loggers), never `print` in the package.
- **Errors** are actionable: include the offending column/`sample_id`/shape in the message.
- **Pure core, I/O at edges:** transformation logic is pure and testable; file/network I/O is isolated
  in `utils/io.py` and the entry points.

## 7. Testing (pytest)

`tests/` mirrors `src/`. Test the things most likely to silently corrupt results:

- **Data contract:** validation rejects missing columns, closure violations, out-of-range values,
  unknown categories; accepts a known-good frame.
- **No-leakage guarantees:** transformers expose/enforce fit-on-train; a test asserts that fitting on
  train and transforming test does not use test statistics (e.g. scaler mean equals train mean).
- **Split integrity:** `formulation_id` groups never span splits; ratios ≈ configured; splits are
  deterministic under a fixed seed; test indices are disjoint from train/val.
- **Feature pipeline:** output column order matches the manifest; round-trips through save/load; unseen
  category at transform time maps to zeros (no crash).
- **Model wiring:** MLP initializes with `input_dim` from the manifest; forward pass returns the right
  output shape for single- and multi-target; a tiny overfit test (few samples, many steps) drives train
  loss down (sanity that learning works).
- **Metrics:** known inputs give known metric values; target-transform inversion is applied before
  metric computation.
- **Determinism:** two runs with the same seed/config match within tolerance.

Keep tests fast (tiny synthetic fixtures). Every new behavior ships with a test.

## 8. Experiment tracking (W&B — optional)

- W&B is **behind a flag** (`cfg.logging.wandb.enabled`). With it off, use a local/CSV logger. The
  core pipeline must run with tracking fully disabled and **no account**.
- When on, log hyperparameters (the resolved config), train/val curves, validation metrics, and final
  artifacts. Use **offline mode** when there is no network; sync later if desired.
- Never hardcode API keys; read from environment (`.env` / CI secret). `.env.example` documents the
  variable names.

## 9. Data/model versioning (DVC — optional remote)

- `dvc.yaml` defines the pipeline stages (generate → build_features → train → evaluate) so the DAG is
  reproducible with `dvc repro`.
- Large data/model/report artifacts are DVC-tracked. A **Google Drive** remote is the free default;
  the local cache works with no remote configured.
- `.dvc` pointer files are committed to git; the actual bytes are not.

## 10. CI (GitHub Actions)

`.github/workflows/ci.yml` on every push / PR:
1. Set up Python 3.11, install `.[dev]`.
2. `pre-commit run --all-files` (black, isort, ruff).
3. `pytest -q`.
4. (Optional) a smoke run: generate a tiny synthetic set, build features, train 1–2 epochs, evaluate —
   proving the pipeline executes end to end. Keep it fast.

CI must pass before a task counts as done (Definition of Done in `CLAUDE.md`).

## 11. Secrets & configuration values

- No secrets in git. `.env.example` lists needed variables (e.g. `WANDB_API_KEY`); real `.env` is
  git-ignored. CI uses repo secrets.
- No credentials, tokens, or personal data in code, configs, logs, reports, or test fixtures.

## 12. Commits & branches

- Small, focused commits mapped to roadmap tasks. Commit body references the spec section implemented
  and checks off the corresponding `ROADMAP.md` item.
- Conventional-style prefixes encouraged (`feat:`, `fix:`, `test:`, `docs:`, `refactor:`, `chore:`).
- Keep `main` green (lint + tests pass). Feature branches for larger phases if the workflow uses PRs.
