"""Baseline CV runs end to end on a tiny synthetic set and reports finite metrics."""

from __future__ import annotations

import math

import pytest

from polymer_pipeline.data.generate import generate_dataset
from polymer_pipeline.models import baselines


@pytest.fixture()
def tiny_cfg(fast_cfg, tmp_path, monkeypatch):
    df = generate_dataset(fast_cfg.data)
    monkeypatch.setattr(baselines, "load_canonical", lambda cfg: df)
    return fast_cfg


def test_cv_reports_every_model_and_target(tiny_cfg):
    result = baselines.cross_validate_baselines(tiny_cfg, n_splits=3)
    assert set(result["summary"]) == set(baselines.make_models(0))
    for per_target in result["summary"].values():
        assert set(per_target) == set(tiny_cfg.data.targets)
        for metrics in per_target.values():
            assert all(math.isfinite(v) for pair in metrics.values() for v in pair)
    assert "### glass_transition_c" in baselines.to_markdown(result)


def test_trees_beat_the_mean_on_the_primary_target(tiny_cfg):
    s = baselines.cross_validate_baselines(tiny_cfg, n_splits=3)["summary"]
    t = str(tiny_cfg.schema.targets.primary)
    assert s["random_forest"][t]["rmse"][0] < s["dummy_mean"][t]["rmse"][0]
