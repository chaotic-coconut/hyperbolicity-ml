# hyperbolicity-ml

Can a classifier distinguish pseudohyperbolic attractors from quasiattractors using only the `z` time series of a 3D Hénon orbit?

**Status:** early work in progress. The data tools, features and first baselines are in place; there are no results yet.

## Data

The data come from [henon_data](https://github.com/chaotic-coconut/henon_data), a separate C++23/OpenMP generator that computes regime charts of the 3D Hénon map on two-parameter grids and writes them to Parquet. A run is a directory under `$HENON_DATA` with:

- `config.toml`
- `points/part-*.parquet`: one row per orbit, with its regime label
- `windows/part-*.parquet`: one row per successful orbit, with its z series (if windows were enabled)

Every Parquet file carries the run metadata in its footer: config, git hash, compiler and build type.

Among chaotic orbits, only those that pass the PH rule and the area screen, with `beta2` resolved, are labelled `pseudohyperbolic`. A failed or missing check leaves the orbit labelled `chaotic`. The baselines compare these two labels.

## Contents

- `src/hyperbolicity_ml/data.py`: reads runs and their metadata, caches features, assigns parameter-grid blocks.
- `src/hyperbolicity_ml/features.py`: time-series features: amplitude, autocorrelation, ordinal patterns and permutation entropy, return-map histograms.
- `src/hyperbolicity_ml/point.py`: replays a single orbit with henon_data's `henon_point` and reads its PH diagnostics.
- `notebooks/chart.py`: regime chart viewer (marimo).
- `notebooks/baselines.py`: fits logistic-regression and gradient-boosting baselines with cross-validation grouped by parameter-grid block. Uses two control samples, one matched on the largest Lyapunov exponent and one on grid position.

## Setup

Requires Python 3.14, [uv](https://docs.astral.sh/uv/) and runs from [henon_data](https://github.com/chaotic-coconut/henon_data). The baselines train on `charts/quad_b07` and test transfer on `charts/cubic_b07`, both generated with time-series windows enabled. henon_data is not public yet, so these runs cannot be regenerated from this repository alone.

```sh
uv sync
export HENON_DATA=/path/to/henon_data/data   # runs
export HENON_BIN=/path/to/henon_data/build   # henon_point binary, used by point.py
uv run marimo edit notebooks/baselines.py
uv run pytest
```

Parts of the code were written with AI coding tools.
