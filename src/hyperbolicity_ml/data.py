"""Read runs written by henon_data's generator.

A run is a directory under $HENON_DATA with config.toml, points/part-*.parquet
(one row per orbit) and, if windows were on, windows/part-*.parquet (one row
per successful orbit, with the z series). Every part carries the run metadata.
The keys are config_toml, git_hash, compiler, build_type, regime_names,
status_names, ph_checks and area_screen_names. Each part also has chunk_index and table_kind.

Regime 3 (pseudohyperbolic) requires the PH rule, a clear area screen,
and beta2_unresolved false. A failed or missing check gives regime 2.
"""

import json
import os
import tomllib
from collections.abc import Iterator
from hashlib import blake2b
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq

# Codes of the regime column; load_metadata checks them against the files.
ESCAPED, REGULAR, CHAOTIC, PSEUDOHYPERBOLIC, HYPERBOLIC = range(5)
REGIME_NAMES = {
    0: "escaped",
    1: "regular",
    2: "chaotic",
    3: "pseudohyperbolic",
    4: "hyperbolic",
}

AREA_CLEAR, AREA_UNRESOLVED, AREA_LONG_CONTRACTION = range(3)
AREA_SCREEN_NAMES = {0: "clear", 1: "unresolved", 2: "long_contraction"}

KEYS = ["i", "j", "attempt"]  # identify one orbit within a run


def data_root() -> Path:
    return Path(os.environ["HENON_DATA"])


def run_dir(run: str | Path) -> Path:
    """A run name under $HENON_DATA, or a path to a run directory."""
    return run if isinstance(run, Path) else data_root() / run


def list_runs() -> list[str]:
    """Return run names such as "charts/quad_b07", sorted by name."""
    root = data_root()
    return sorted(str(p.parent.relative_to(root)) for p in root.rglob("config.toml"))


def load_metadata(run: str | Path) -> dict[str, str]:
    """The key-value metadata of the run (read from the footer of one points file)."""
    first = min((run_dir(run) / "points").glob("part-*.parquet"))
    return read_file_metadata(first)


def read_file_metadata(first: Path) -> dict[str, str]:
    """Read and validate metadata from a points Parquet file."""
    raw = pq.read_schema(first).metadata or {}
    meta = {k.decode(): v.decode() for k, v in raw.items() if k != b"ARROW:schema"}
    stored = {
        int(code): name
        for code, name in (item.split(":") for item in meta["regime_names"].split(","))
    }
    if stored != REGIME_NAMES:
        raise ValueError(f"regime codes in {first} differ from this module: {stored}")
    if "area_screen_names" not in meta:
        raise ValueError("run made before the window area screen; regenerate it")
    try:
        screens = {int(code): name for code, name in
                   (item.split(":") for item in meta["area_screen_names"].split(","))}
    except ValueError as error:
        raise ValueError("invalid area screen names") from error
    if screens != AREA_SCREEN_NAMES:
        raise ValueError(f"area screen codes in {first} differ from this module: {screens}")
    return meta


def load_config(run: str | Path) -> dict:
    """The run's config as a dict, parsed from the config_toml metadata."""
    return tomllib.loads(load_metadata(run)["config_toml"])


def feature_cache_key(
    run: str | Path, keys: pl.DataFrame, features_version: int
) -> str:
    """Hash the run metadata, its window files, the selected orbit keys and the feature version.

    The size and modification time of each window file change when the run is written
    again. A build with uncommitted changes keeps its git hash ("abc1234-dirty"), so the
    metadata alone cannot show that the windows changed.
    """
    metadata = load_metadata(run)
    stamps = []
    for path in sorted((run_dir(run) / "windows").glob("part-*.parquet")):
        stat = path.stat()
        stamps.append((path.name, stat.st_size, stat.st_mtime_ns))
    header = json.dumps(
        [metadata["config_toml"], metadata["git_hash"], features_version, stamps]
    )
    digest = blake2b(header.encode(), digest_size=8)
    digest.update(keys.select(KEYS).unique().sort(KEYS).write_csv().encode())
    return digest.hexdigest()


def scan_points(run: str | Path) -> pl.LazyFrame:
    return pl.scan_parquet(str(run_dir(run) / "points" / "part-*.parquet"))


def load_points(run: str | Path, columns: list[str] | None = None) -> pl.DataFrame:
    """All points of a run, optionally only some columns (about 50 MB for 1e6 rows)."""
    lf = scan_points(run)
    return (lf if columns is None else lf.select(columns)).collect()


def scan_windows(run: str | Path) -> pl.LazyFrame:
    return pl.scan_parquet(str(run_dir(run) / "windows" / "part-*.parquet"))


def iter_windows(run: str | Path, keys: pl.DataFrame) -> Iterator[pl.DataFrame]:
    """Yield the windows of the orbits listed in keys (columns i, j, attempt).

    Reads one part file at a time and keeps only the requested rows, so memory
    holds one part (a few thousand windows, about 100 MB) plus what you keep.
    Use this when you process windows part by part, e.g. to compute features.
    """
    wanted = keys.select(KEYS).unique()
    for path in sorted((run_dir(run) / "windows").glob("part-*.parquet")):
        part = pl.read_parquet(path).join(wanted, on=KEYS, how="semi")
        if part.height > 0:
            yield part


def load_windows(run: str | Path, keys: pl.DataFrame) -> pl.DataFrame:
    """All windows of the orbits listed in keys, as one table.

    Needs memory for all of them: about 16 kB per window of 4096 values.
    Row order is not keys' order: join on KEYS.
    """
    return pl.concat(list(iter_windows(run, keys)))


def series_array(windows: pl.DataFrame) -> np.ndarray:
    """The series column as a 2D float32 array, one row per window.

    The array is a read-only view of the polars data (no copy). Call .copy()
    before modifying it in place.
    """
    return windows["series"].to_numpy()


def block_id(config: dict, size: int) -> pl.Expr:
    """Spatial block of each pixel: size x size squares, numbered row by row.

    Blocks keep most neighbours on the same side of a train/test split.
    Neighbours on a block edge can land on both sides.
    """
    per_row = -(-config["grid"]["x"]["n"] // size)  # ceil(nx / size)
    return (pl.col("i") // size + per_row * (pl.col("j") // size)).alias("block")
