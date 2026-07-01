"""Tests for utils.io: config hashing stability and DataFrame/JSON round-trips."""

from __future__ import annotations

import pandas as pd
import pytest
from omegaconf import OmegaConf

from polymer_pipeline.utils.io import (
    config_hash,
    load_json,
    make_run_id,
    read_dataframe,
    save_json,
    write_dataframe,
)


def test_config_hash_is_stable_and_order_insensitive() -> None:
    """Equal configs hash equally regardless of key order; different configs differ."""
    a = {"b": 2, "a": 1, "nested": {"y": 20, "x": 10}}
    b = {"a": 1, "nested": {"x": 10, "y": 20}, "b": 2}  # same content, different order
    assert config_hash(a) == config_hash(b)

    c = {"a": 1, "b": 3, "nested": {"x": 10, "y": 20}}
    assert config_hash(a) != config_hash(c)


def test_config_hash_accepts_omegaconf_and_resolves() -> None:
    """OmegaConf configs hash by their resolved values (interpolations expanded)."""
    cfg = OmegaConf.create({"seed": 42, "derived": "${seed}"})
    plain = {"seed": 42, "derived": 42}
    assert config_hash(cfg) == config_hash(plain)


def test_config_hash_length() -> None:
    """The hash honors the requested length."""
    assert len(config_hash({"a": 1}, length=8)) == 8
    assert len(config_hash({"a": 1}, length=12)) == 12


def test_make_run_id_uses_timestamp_and_hash() -> None:
    """run_id = <timestamp>_<config_hash>, reproducible for a fixed timestamp."""
    cfg = {"a": 1}
    run_id = make_run_id(cfg, timestamp="2026-07-01_14-15-00")
    assert run_id == f"2026-07-01_14-15-00_{config_hash(cfg)}"


@pytest.mark.parametrize("suffix", [".parquet", ".csv"])
def test_dataframe_round_trip(tmp_path, suffix: str) -> None:
    """write_dataframe then read_dataframe returns equivalent data for parquet and csv."""
    df = pd.DataFrame({"x": [1, 2, 3], "y": ["a", "b", "c"], "z": [0.1, 0.2, 0.3]})
    path = tmp_path / f"frame{suffix}"
    write_dataframe(df, path)
    assert path.exists()
    back = read_dataframe(path)
    pd.testing.assert_frame_equal(df, back)


def test_write_dataframe_rejects_unknown_suffix(tmp_path) -> None:
    df = pd.DataFrame({"x": [1]})
    with pytest.raises(ValueError, match="Unsupported dataframe suffix"):
        write_dataframe(df, tmp_path / "frame.txt")


def test_read_dataframe_missing_file_raises(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        read_dataframe(tmp_path / "nope.parquet")


def test_json_round_trip(tmp_path) -> None:
    obj = {"model": "mlp", "hidden_dims": [256, 128], "seed": 42}
    path = tmp_path / "meta.json"
    save_json(obj, path)
    assert load_json(path) == obj
