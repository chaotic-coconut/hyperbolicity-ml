import os
import json

import pytest
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from hyperbolicity_ml import data, features, point


def _write_part(path, git_hash, z):
    """Write one part file with the run metadata that load_metadata needs."""
    names = ",".join(f"{code}:{name}" for code, name in data.REGIME_NAMES.items())
    metadata = {"config_toml": "seed = 1", "git_hash": git_hash, "regime_names": names,
                "area_screen_names": "0:clear,1:unresolved,2:long_contraction"}
    table = pa.table({"i": [0], "j": [0], "attempt": [0], "z": [z]})
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table.replace_schema_metadata(metadata), path)


def test_feature_cache_key_changes_when_a_dirty_build_writes_the_run_again(tmp_path):
    run = tmp_path / "quad_test"
    points = run / "points" / "part-00000.parquet"
    windows = run / "windows" / "part-00000.parquet"
    _write_part(points, "abc1234-dirty", [0.5, 0.6])
    _write_part(windows, "abc1234-dirty", [0.5, 0.6])
    keys = pl.DataFrame({"i": [2, 1], "j": [0, 1], "attempt": [0, 0]})
    version = features.FEATURES_VERSION
    cache_key = data.feature_cache_key(run, keys, version)

    assert data.feature_cache_key(run, keys, version) == cache_key
    assert data.feature_cache_key(run, keys.reverse(), version) == cache_key
    assert data.feature_cache_key(run, keys.head(1), version) != cache_key
    assert data.feature_cache_key(run, keys, version + 1) != cache_key

    # A second dirty build writes the same run: same metadata, other values, a later time.
    before = windows.stat().st_mtime_ns
    _write_part(windows, "abc1234-dirty", [0.5, 0.7])
    os.utime(windows, ns=(before + 10**9, before + 10**9))
    assert data.feature_cache_key(run, keys, version) != cache_key


@pytest.mark.parametrize("screen_names", [None, "0:clear,1:wrong,2:long_contraction"])
def test_metadata_rejects_old_or_wrong_area_screen_names(tmp_path, screen_names):
    path = tmp_path / "points" / "part-00000.parquet"
    _write_part(path, "abc", [1.0])
    table = pq.read_table(path)
    metadata = dict(table.schema.metadata)
    if screen_names is None:
        del metadata[b"area_screen_names"]
    else:
        metadata[b"area_screen_names"] = screen_names.encode()
    pq.write_table(table.replace_schema_metadata(metadata), path)
    with pytest.raises(ValueError, match="regenerate|area screen"):
        data.load_metadata(tmp_path)


def test_metadata_reads_area_screen_names(tmp_path):
    _write_part(tmp_path / "points" / "part-00000.parquet", "abc", [1.0])
    assert data.load_metadata(tmp_path)["area_screen_names"] == "0:clear,1:unresolved,2:long_contraction"


def test_ph_settings_from_parquet_metadata(tmp_path):
    settings = {"area_windows": [250, 500, 1000, 2000], "area_rate_window": 500,
                "area_rate_min": 0.001, "area_long_window": 1000,
                "area_keep_ratio": 0.75, "beta2_fall_ratio": 0.8, "sv_gap_product_steps": 30}
    path = tmp_path / "points" / "part-00000.parquet"
    _write_part(path, "abc", [1.0])
    table = pq.read_table(path)
    metadata = dict(table.schema.metadata)
    metadata[b"ph_checks"] = json.dumps(settings).encode()
    pq.write_table(table.replace_schema_metadata(metadata), path)
    actual = point.ph_checks(data.load_metadata(tmp_path))
    assert actual == settings
    assert all(type(length) is int for length in actual["area_windows"])
    assert type(actual["area_rate_min"]) is float
    assert type(actual["area_keep_ratio"]) is float
