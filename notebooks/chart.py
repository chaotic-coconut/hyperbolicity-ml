import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import os
    import subprocess
    import tempfile
    from pathlib import Path

    import marimo as mo
    import numpy as np
    import polars as pl
    import matplotlib.pyplot as plt
    import plotly.graph_objects as go
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    from hyperbolicity_ml import data

    return (
        ListedColormap,
        Patch,
        Path,
        data,
        go,
        mo,
        np,
        os,
        pl,
        plt,
        subprocess,
        tempfile,
    )


@app.cell
def _(data, mo):
    _runs = data.list_runs()
    run_choice = mo.ui.dropdown(
        _runs, value="quad_1e7" if "quad_1e7" in _runs else _runs[0], label="run"
    )
    run_choice
    return (run_choice,)


@app.cell
def _(data, mo, run_choice):
    run = data.run_dir(run_choice.value)
    meta = data.load_metadata(run)
    config = data.load_config(run)
    points = data.load_points(run)
    gx, gy = config["grid"]["x"], config["grid"]["y"]
    mo.md(
        f"**{run_choice.value}**: {points.height} orbits, git {meta['git_hash']}, "
        f"{meta['compiler']}, {meta['build_type']}"
    )
    return config, gx, gy, meta, points, run


@app.cell
def _(data, pl, points):
    points.group_by("regime").len().sort("regime").with_columns(
        pl.col("regime")
        .replace_strict(data.REGIME_NAMES, return_dtype=pl.String)
        .alias("name")
    )
    return


@app.cell
def _(config, data, gx, gy, np, pl, points):
    # 0 escaped, 1 LE1 < 0, 2 LE1 = 0, 3 chaotic (incl. hyperbolic), 4 pseudohyperbolic
    _le_zero = config["labels"]["le_zero"]
    _classes = points.filter(pl.col("attempt") == 0).select(
        "i",
        "j",
        pl.when(pl.col("regime") == data.ESCAPED)
        .then(0)
        .when(pl.col("regime") == data.REGULAR)
        .then(pl.when(pl.col("le1") < -_le_zero).then(1).otherwise(2))
        .when(pl.col("regime") == data.PSEUDOHYPERBOLIC)
        .then(4)
        .otherwise(3)
        .alias("c"),
    )
    grid = np.zeros((gy["n"], gx["n"]), dtype=np.int8)
    grid[_classes["j"].to_numpy(), _classes["i"].to_numpy()] = _classes["c"].to_numpy()
    dx = (gx["max"] - gx["min"]) / (gx["n"] - 1)  # pixel size
    dy = (gy["max"] - gy["min"]) / (gy["n"] - 1)
    return dx, dy, grid


@app.cell
def _(ListedColormap, Patch, config, dx, dy, grid, gx, gy, meta, mo, plt):
    cmap = ListedColormap(["white", "#2ca02c", "#4fc3f7", "#ffd400", "#d62728"])
    _names = [
        "escaped",
        r"$\Lambda_1 < 0$",
        r"$\Lambda_1 = 0$",
        r"$\Lambda_1 > 0$",
        r"$\Lambda_1 > 0$, PH",
    ]
    _tex = {"M1": r"$M_1$", "M2": r"$M_2$", "A": r"$A$", "C": r"$C$"}

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(
        grid,
        origin="lower",
        cmap=cmap,
        vmin=-0.5,
        vmax=4.5,
        interpolation="nearest",
        aspect="auto",
        extent=[
            gx["min"] - dx / 2,
            gx["max"] + dx / 2,
            gy["min"] - dy / 2,
            gy["max"] + dy / 2,
        ],
    )
    ax.set_xlabel(_tex.get(gx["name"], gx["name"]))
    ax.set_ylabel(_tex.get(gy["name"], gy["name"]))
    ax.set_title(
        f"B = {config['map']['B']}, confirm {config['labels']['confirm_steps']:.0e}, git {meta['git_hash']}"
    )
    ax.legend(
        handles=[
            Patch(facecolor=cmap(k), edgecolor="black", label=n)
            for k, n in enumerate(_names)
        ],
        loc="upper right",
    )
    chart = mo.ui.matplotlib(ax, debounce=True)
    chart
    return chart, cmap


@app.cell
def _(chart, gx, gy, mo, pl, points):
    mo.stop(not chart.value, mo.md("Drag a small box on the chart to pick a point."))
    _mask = chart.value.get_mask(
        points[gx["name"]].to_numpy(), points[gy["name"]].to_numpy()
    )
    _sel = points.filter(pl.Series(_mask))
    mo.stop(
        _sel.height == 0, mo.md("No pixel inside the box; drag a slightly larger one.")
    )
    pick = _sel.sort(
        (pl.col("i") - pl.col("i").mean()) ** 2
        + (pl.col("j") - pl.col("j").mean()) ** 2
    ).head(1)
    pick
    return (pick,)


@app.cell
def _(cmap, dx, dy, grid, gx, gy, pick, plt):
    _i0, _j0, _r = int(pick["i"][0]), int(pick["j"][0]), 40  # _r: half-width in pixels
    _ilo, _ihi = max(_i0 - _r, 0), min(_i0 + _r + 1, grid.shape[1])
    _jlo, _jhi = max(_j0 - _r, 0), min(_j0 + _r + 1, grid.shape[0])
    fig_z, ax_z = plt.subplots(figsize=(4, 4))
    ax_z.imshow(
        grid[_jlo:_jhi, _ilo:_ihi],
        origin="lower",
        cmap=cmap,
        vmin=-0.5,
        vmax=4.5,
        interpolation="nearest",
        aspect="auto",
        extent=[
            gx["min"] + (_ilo - 0.5) * dx,
            gx["min"] + (_ihi - 0.5) * dx,
            gy["min"] + (_jlo - 0.5) * dy,
            gy["min"] + (_jhi - 0.5) * dy,
        ],
    )
    ax_z.plot(pick[gx["name"]][0], pick[gy["name"]][0], "k+", ms=12, mew=1.5)
    ax_z.set_title(f"±{_r} pixels around the pick")
    fig_z
    return


@app.cell
def _(mo):
    angle_steps = mo.ui.dropdown(
        {"1e6 (fast)": 1_000_000, "1e7 (paper)": 10_000_000},
        value="1e6 (fast)",
        label="orbit length",
    )
    orbit_points = mo.ui.dropdown(
        {"1e4": 10_000, "1e5": 100_000}, value="1e5", label="points in 3D"
    )
    mo.hstack([angle_steps, orbit_points], justify="start")
    return angle_steps, orbit_points


@app.cell
def _(
    Path,
    angle_steps,
    mo,
    orbit_points,
    os,
    pick,
    pl,
    run,
    subprocess,
    tempfile,
):
    bins = 200
    point_dir = Path(tempfile.gettempdir()) / "henon_point"
    _i, _j, _a = (int(pick[c][0]) for c in ("i", "j", "attempt"))
    _proc = subprocess.run(
        [
            Path(os.environ["HENON_BIN"]) / "henon_point",
            run,
            str(_i),
            str(_j),
            str(_a),
            str(angle_steps.value),
            str(orbit_points.value),
            str(bins),
            point_dir,
        ],
        capture_output=True,
        text=True,
    )
    mo.stop(
        _proc.returncode != 0, mo.md(f"henon_point failed:\n\n```\n{_proc.stderr}\n```")
    )
    detail = pl.read_parquet(point_dir / "points.parquet")
    orbit = pl.read_parquet(point_dir / "windows.parquet")
    mo.vstack(
        [
            mo.md("**Stored in the run**"),
            pick,
            mo.md(f"**Recomputed over {angle_steps.value:.0e} steps**"),
            detail.drop("beta1_hist", "beta2_hist"),
            mo.md(f"`{_proc.stderr.strip()}`") if _proc.stderr else mo.md(""),
        ]
    )
    return bins, detail, orbit


@app.cell
def _(go, gx, gy, mo, orbit, pick):
    mo.stop(orbit.height == 0, mo.md("This orbit escapes; nothing to draw."))
    _z = orbit["series"][0].to_numpy()
    fig3d = go.Figure(
        go.Scatter3d(
            x=_z[:-2],
            y=_z[1:-1],
            z=_z[2:],
            mode="markers",
            marker=dict(size=0.5, color="blue", opacity=0.4),
        )
    )
    fig3d.update_layout(
        scene=dict(
            xaxis_title="x", yaxis_title="y", zaxis_title="z", aspectmode="data"
        ),
        height=550,
        margin=dict(l=0, r=0, t=40, b=0),
        title=f"{gx['name']} = {pick[gx['name']][0]:.5f}, {gy['name']} = {pick[gy['name']][0]:.5f}",
    )
    fig3d
    return


@app.cell
def _(bins, config, detail, mo, np, orbit, plt):
    mo.stop(orbit.height == 0)
    _edges = np.linspace(-10, 0, bins + 1)  # the log_histogram range in analysis.hpp
    fig_h, (ax_h, ax_c) = plt.subplots(1, 2, figsize=(11, 3.5))
    for _name, _label, _color in (
        ("beta1", r"$\beta_1$: $E^u$ vs $E^{cs}$", "C0"),
        ("beta2", r"$\beta_2$: $E^{cu}$ vs $E^{ss}$", "C1"),
    ):
        _counts = detail[f"{_name}_hist"][0].to_numpy()
        _below = detail[f"{_name}_below"][0]
        _total = _counts.sum() + _below
        if _total == 0:
            continue  # angle dropped: its Lyapunov gap is unresolved
        ax_h.stairs(_counts / _total, _edges, color=_color, label=_label)
        _cdf = (
            _below + np.cumsum(_counts)
        ) / _total  # fraction below each right bin edge
        ax_c.step(_edges[1:], _cdf, where="post", color=_color, label=_label)
    _u = np.array([-6.0, -1.0])
    ax_c.plot(_u, 0.1 * 10.0 ** (_u + 1), "k:", lw=0.8, label="slope 1")
    for _ax in (ax_h, ax_c):
        _ax.axvline(
            np.log10(np.sin(config["labels"]["beta_min"])),
            color="gray",
            ls="--",
            lw=0.8,
        )
        _ax.set_yscale("log")
        _ax.set_xlabel(r"$\log_{10}\sin\beta$")
    ax_h.set_ylabel("fraction of steps per bin")
    ax_c.set_ylabel("fraction of steps below x")
    ax_h.legend(fontsize=8)
    ax_c.legend(fontsize=8)
    fig_h.tight_layout()
    fig_h
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
