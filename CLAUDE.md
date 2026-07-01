# CLAUDE.md — Agent Operating Manual

This file is the operating contract for any coding agent (Claude Code or otherwise)
working in this repository. Read it in full before writing code. If you are a
non-Claude agent, treat this as your `AGENTS.md`.

---

## 1. What this project is

A regression pipeline that predicts polymer properties from formulation and process
parameters. The authoritative specs live in `docs/`. **The specs are the source of
truth; this file tells you how to execute against them.**

Read order for a cold start:
1. `docs/PROJECT_BRIEF.md` — goals, scope, success criteria, open decisions
2. `docs/ARCHITECTURE.md` — how the pieces fit together
3. `docs/ROADMAP.md` — the ordered task list; find the next unchecked item
4. The spec relevant to that task (`DATA_SPEC.md`, `MODEL_SPEC.md`, `EVALUATION.md`)
5. `docs/ENGINEERING_STANDARDS.md` — conventions you must follow

## 2. Golden rules (do not violate)

These are the rules most likely to be broken by an agent moving fast. Breaking them
silently corrupts the results.

1. **Never leak the held-out test set.** The test split is loaded and scored exactly
   once, by `evaluate.py`, at the very end. No training code, feature-selection step,
   hyperparameter search, or EDA notebook may read it. See `docs/EVALUATION.md`.
2. **Fit all transformers on the training split only.** Scalers, encoders, imputers,
   and any target transforms are `.fit()` on train, then `.transform()` on val/test.
   Fitting on the full dataset is data leakage and is a build-blocking bug.
3. **Persist every preprocessing artifact.** Anything that transforms data at training
   time must be saved and reloaded at inference time so training/serving are identical.
4. **Seed everything and stay reproducible.** One seed flows from config to numpy,
   Python `random`, and torch. Two runs with the same config + seed must match within
   documented tolerance. See `ENGINEERING_STANDARDS.md`.
5. **Synthetic data is always labeled as synthetic.** Never let generated data be
   mistaken for real measurements in filenames, reports, or the model card. Honesty
   about data provenance is non-negotiable.
6. **Config over hardcoding.** No magic numbers in source. Hyperparameters, paths,
   feature lists, and split ratios come from `configs/` (Hydra). Code reads config.
7. **A neural network must earn its place.** The MLP is only "successful" if it beats
   or matches the best classical baseline on held-out metrics. Do not skip baselines.

## 3. Definition of Done (every task)

A task from the roadmap is done only when **all** of these hold:

- [ ] Code implements the referenced spec section (link it in the PR/commit body).
- [ ] Type hints on public functions; docstrings explain intent, not syntax.
- [ ] `ruff`, `black`, and `isort` pass (`pre-commit run --all-files` is clean).
- [ ] Unit tests exist and pass (`pytest -q`). New behavior ⇒ new tests.
- [ ] The relevant checklist item in `docs/ROADMAP.md` is checked off.
- [ ] No secrets, credentials, data files, or large binaries are committed.
- [ ] If the public interface changed, `README.md` quickstart still reflects reality.

## 4. Commands

These are the canonical commands. Implement CLIs so they match (Phase 0 wires them up).

```bash
# Environment
pip install -e ".[dev]"
pre-commit install

# Quality (run before every commit)
pre-commit run --all-files
ruff check src tests
pytest -q

# Pipeline
python -m polymer_pipeline.data.generate        # synthetic data
python -m polymer_pipeline.data.build_features   # features, splits, artifacts
python -m polymer_pipeline.train                 # train (model/baseline via config)
python -m polymer_pipeline.evaluate run_id=<id>  # held-out eval (final step only)
```

## 5. Coding conventions (summary — full detail in ENGINEERING_STANDARDS.md)

- Python 3.11, package lives in `src/polymer_pipeline/`, imported as `polymer_pipeline`.
- Prefer pure functions with explicit inputs/outputs; keep I/O at the edges.
- Data contracts: use `pandas`/`pydantic` schemas; validate shapes and columns early
  and fail loudly with actionable messages.
- Randomness is centralized in one `seed_everything(cfg.seed)` utility.
- Logging via the standard `logging` module, not `print`. W&B is optional and behind a
  flag; the pipeline must run with tracking disabled.
- Save artifacts with versioned, descriptive names (see naming convention in standards).

## 6. When to proceed vs. when to ask

**Proceed autonomously** for anything specified in `docs/`, for implementation details
left open by the spec (choose sensibly and document the choice in a docstring/commit),
and for standard engineering (tests, refactors, config wiring).

**Stop and ask the project owner** when:
- An **open decision** in `PROJECT_BRIEF.md` blocks the task (tabular vs SMILES, real vs
  synthetic data, single vs multi-target) and no default is documented.
- A task requires a real proprietary dataset that is not present.
- A change would violate a Golden Rule to satisfy a request.
- You'd need an account, secret, or paid resource to proceed (W&B, DVC remote, Render).
  These are all optional — implement the offline/local path and note what the owner must
  configure to enable the cloud path.

## 7. What NOT to do

- Do not commit anything under `data/` or `artifacts/` (they are git-ignored; use DVC).
- Do not introduce heavy new dependencies without recording them in `pyproject.toml`
  and justifying them in the commit body.
- Do not turn EDA notebooks into pipeline dependencies. Notebooks explore; `src/` decides.
- Do not report a metric without stating the split it came from and the seed/config used.
- Do not "improve" numbers by touching the test set. There is no acceptable reason.
