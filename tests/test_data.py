import polars as pl

from hyperbolicity_ml import data, features


def test_feature_cache_key_depends_on_run_keys_and_feature_version():
    metadata = {"config_toml": "seed = 1", "git_hash": "abc1234"}
    keys = pl.DataFrame({"i": [2, 1], "j": [0, 1], "attempt": [0, 0]})
    version = features.FEATURES_VERSION
    cache_key = data.feature_cache_key(metadata, keys, version)

    assert data.feature_cache_key(metadata, keys, version) == cache_key
    assert data.feature_cache_key(metadata, keys.reverse(), version) == cache_key
    assert (
        data.feature_cache_key({**metadata, "config_toml": "seed = 2"}, keys, version)
        != cache_key
    )
    assert (
        data.feature_cache_key({**metadata, "git_hash": "def5678"}, keys, version)
        != cache_key
    )
    assert data.feature_cache_key(metadata, keys.head(1), version) != cache_key
    assert data.feature_cache_key(metadata, keys, version + 1) != cache_key
