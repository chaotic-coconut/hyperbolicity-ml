import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import polars as pl
    import pyarrow.parquet as pq
    import tomllib
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    import os
    from pathlib import Path

    return ListedColormap, Patch, Path, mo, np, os, pl, plt, pq, tomllib


@app.cell
def _(Path, os, pl):
    run=Path(os.environ["HENON_DATA"]) / "quad_chart"
    points=pl.read_parquet(str(run / "points" / "*.parquet"))
    points
    return points, run


@app.cell
def _(pq, run, tomllib):
    schema = pq.read_schema(run / "points" / "part-00000.parquet")
    meta = {k.decode(): v.decode() for k, v in schema.metadata.items() if k != b"ARROW:schema"}
    regime_names = {int(code): name for code, name in (item.split(":") for item in meta["regime_names"].split(","))}
    config = tomllib.loads(meta["config_toml"])
    le_zero = config["labels"]["le_zero"]
    meta["git_hash"], regime_names
    return config, le_zero, meta


@app.cell
def _(points):
    points.group_by("regime").len().sort("regime")
    return


@app.cell
def _(le_zero, np, pl, points):
    # 0 escaped, 1 LE1 < 0, 2 LE1 = 0, 3 chaotic (incl. the 39 hyperbolic), 4 pseudohyperbolic
    classes = points.select(
        "i",
        "j",
        pl.when(pl.col("regime") == 0).then(0)
        .when(pl.col("regime") == 1).then(pl.when(pl.col("le1") < -le_zero).then(1).otherwise(2))
        .when(pl.col("regime") == 3).then(4)
        .otherwise(3)
        .alias("c"),
    )
    grid = np.zeros((classes["j"].max() + 1, classes["i"].max() + 1), dtype=np.int8)
    grid[classes["j"].to_numpy(), classes["i"].to_numpy()] = classes["c"].to_numpy()
    return (grid,)


@app.cell
def _(ListedColormap, Patch, config, grid, meta, plt):
    cmap = ListedColormap(["white", "#2ca02c", "#4fc3f7", "#ffd400", "#d62728"])
    names = ["escaped", r"$\Lambda_1 < 0$", r"$\Lambda_1 = 0$", r"$\Lambda_1 > 0$", r"$\Lambda_1 > 0$, PH"]
    gx, gy = config["grid"]["x"], config["grid"]["y"]

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(grid, origin="lower", cmap=cmap, vmin=-0.5, vmax=4.5, interpolation="nearest",
              extent=[gx["min"], gx["max"], gy["min"], gy["max"]], aspect="auto")
    ax.set_xlabel(r"$M_1$")
    ax.set_ylabel(r"$M_2$")
    ax.set_title(f"B = {config['map']['B']}, confirm {config['labels']['confirm_steps']:.0e}, git {meta['git_hash']}")
    ax.legend(handles=[Patch(facecolor=cmap(k), edgecolor="black", label=n) for k, n in enumerate(names)], loc="upper right")
    fig
    return (fig,)


@app.cell
def _(fig, mo):
    mo.mpl.interactive(fig)
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
