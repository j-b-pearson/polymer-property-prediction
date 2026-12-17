"""Classical baselines with grouped cross-validation on the train split (ROADMAP Phase 2).

For each fold the feature pipeline is fit on the fold's training rows only, so the log-ratio
transform, imputer and scaler never see the held-out formulations. Metrics are computed in
physical units after inverting any target transform. The test split is never loaded here.

Runnable as ``python -m polymer_pipeline.models.baselines`` with Hydra overrides.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from omegaconf import DictConfig
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from xgboost import XGBRegressor

from polymer_pipeline.data.load import load_canonical
from polymer_pipeline.data.splits import grouped_stratified_folds, make_splits
from polymer_pipeline.data.validate import validate_dataframe
from polymer_pipeline.features.pipeline import FeaturePipeline
from polymer_pipeline.utils.io import ensure_dir, resolve_path, save_json
from polymer_pipeline.utils.logging import configure_logging, get_logger
from polymer_pipeline.utils.seeds import seed_everything

logger = get_logger(__name__)


# shortcut: untuned defaults (xgboost values copied from configs/model/baseline_xgboost.yaml);
# read them from config when the Phase 2 hyperparameter search is wired up.
def make_models(seed: int) -> dict:
    """Untuned baselines; all accept a 2-D target (one column per property)."""
    return {
        "dummy_mean": DummyRegressor(strategy="mean"),
        "linear": LinearRegression(),
        "ridge": Ridge(alpha=1.0),
        "lasso": Lasso(alpha=0.01, max_iter=20_000),
        "random_forest": RandomForestRegressor(n_estimators=300, random_state=seed, n_jobs=-1),
        "xgboost": XGBRegressor(
            n_estimators=400,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            random_state=seed,
        ),
    }


def _fold_metrics(y_true: np.ndarray, y_pred: np.ndarray, targets: list[str]) -> dict:
    return {
        t: {
            "rmse": float(root_mean_squared_error(y_true[:, j], y_pred[:, j])),
            "mae": float(mean_absolute_error(y_true[:, j], y_pred[:, j])),
            "r2": float(r2_score(y_true[:, j], y_pred[:, j])),
        }
        for j, t in enumerate(targets)
    }


def cross_validate_baselines(cfg: DictConfig, n_splits: int | None = None) -> dict:
    """Grouped, stratified K-fold CV of every baseline on the train split.

    Returns ``{"targets", "n_train_rows", "n_splits", "folds": {model: [per-fold metrics]},
    "summary": {model: {target: {metric: [mean, std]}}}}``.
    """
    seed_everything(int(cfg.seed))
    validated, _ = validate_dataframe(cfg=cfg, df=load_canonical(cfg))
    sid = str(cfg.schema.key_columns.sample_id)
    train_ids = make_splits(validated, cfg).train
    k = int(n_splits or cfg.eval.cv.n_splits)
    folds = grouped_stratified_folds(validated, cfg, train_ids, n_splits=k)
    targets = list(cfg.data.targets)
    ids = validated[sid].astype(str)

    per_model: dict[str, list[dict]] = {name: [] for name in make_models(int(cfg.seed))}
    for fold_train, fold_val in folds:
        tr = validated[ids.isin(set(fold_train))]
        va = validated[ids.isin(set(fold_val))]
        assert not set(tr[str(cfg.split.group_key)]) & set(va[str(cfg.split.group_key)])
        pipe = FeaturePipeline(cfg).fit(tr)
        x_tr, x_va = pipe.transform_features(tr), pipe.transform_features(va)
        y_tr = pipe.transform_targets(tr)
        y_va = va[targets].to_numpy(dtype=float)
        for name, model in make_models(int(cfg.seed)).items():
            model.fit(x_tr, y_tr)
            y_hat = pipe.inverse_transform_targets(
                np.asarray(model.predict(x_va)).reshape(len(va), -1)
            )
            per_model[name].append(_fold_metrics(y_va, y_hat, targets))

    summary = {
        name: {
            t: {
                m: [float(np.mean(v)), float(np.std(v))]
                for m, v in {m: [f[t][m] for f in fold_list] for m in ("rmse", "mae", "r2")}.items()
            }
            for t in targets
        }
        for name, fold_list in per_model.items()
    }
    return {
        "targets": targets,
        "n_train_rows": len(train_ids),
        "n_splits": k,
        "seed": int(cfg.seed),
        "folds": per_model,
        "summary": summary,
    }


def to_markdown(result: dict) -> str:
    """One table per target: CV mean and std of RMSE, MAE and R2."""
    lines = [
        f"Grouped {result['n_splits']}-fold CV on the train split "
        f"({result['n_train_rows']} rows, synthetic data, seed {result['seed']}). "
        "Mean (std) over folds, physical units.",
        "",
    ]
    for t in result["targets"]:
        lines += [f"### {t}", "", "| model | RMSE | MAE | R2 |", "|---|---|---|---|"]
        for name, s in result["summary"].items():
            cells = [f"{s[t][m][0]:.3f} ({s[t][m][1]:.3f})" for m in ("rmse", "mae", "r2")]
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def _main(cfg: DictConfig) -> None:
    configure_logging()
    result = cross_validate_baselines(cfg)
    out = ensure_dir(resolve_path("reports"))
    save_json(result, out / "baselines_cv.json")
    (Path(out) / "baselines_cv.md").write_text(to_markdown(result), encoding="utf-8")
    print(to_markdown(result))


def main() -> None:
    """Console/`python -m` entry point wrapping :func:`_main` with Hydra config composition."""
    import hydra

    hydra.main(version_base=None, config_path="../../../configs", config_name="config")(_main)()


if __name__ == "__main__":
    main()
