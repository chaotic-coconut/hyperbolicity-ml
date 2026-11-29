import os

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from hyperbolicity_ml import data, features


def _write_part(path, git_hash, z):
    """Write one part file with the run metadata that load_metadata needs."""
    names = ",".join(f"{code}:{name}" for code, name in data.REGIME_NAMES.items())
    metadata = {"config_toml": "seed = 1", "git_hash": git_hash, "regime_names": names}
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
