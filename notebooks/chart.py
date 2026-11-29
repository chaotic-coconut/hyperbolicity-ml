import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    # marimo turns every cell into a function. The names a cell returns can be used by
    # other cells; names starting with _ stay private to their cell.
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import plotly.graph_objects as go
    import polars as pl
    from matplotlib.colors import ListedColormap  # a colour map from a fixed list of colours
    from matplotlib.patches import Patch  # coloured squares for the legend

    from hyperbolicity_ml import data, point

    return (
        ListedColormap,
        Patch,
        data,
        go,
        mo,
        np,
        pl,
        plt,
        point,
    )


@app.cell
def _(mo):
    # A button: a click reruns every cell that uses it (here, the run list below).
    reload_runs = mo.ui.button(label="reload run list")
    return (reload_runs,)


@app.cell
def _(data, mo, reload_runs):
    # A dropdown with the runs found under $HENON_DATA. The list is read when this cell runs,
    # so a run that finished after the notebook started appears after a click on "reload run list".
    # It starts at charts/quad_b07 if that run exists, otherwise at the first run in the list
    # (a reload also resets the choice to that).
    reload_runs  # naming the button here is what makes a click rerun this cell
    _runs = data.list_runs()
    run_choice = mo.ui.dropdown(
        _runs, value="charts/quad_b07" if "charts/quad_b07" in _runs else _runs[0], label="run"
    )
    mo.hstack([run_choice, reload_runs], justify="start")  # side by side
    return (run_choice,)


@app.cell
def _(data, mo, run_choice):
    # Load the chosen run.
    run = data.run_dir(run_choice.value)  # the run's folder
    meta = data.load_metadata(run)  # git hash, compiler, build type, ...
    config = data.load_config(run)  # the run's config.toml as a dict
    points = data.load_points(run)  # one row per orbit
    gx, gy = config["grid"]["x"], config["grid"]["y"]  # the two axes: name, min, max, n
    mo.md(
        f"**{run_choice.value}**: {points.height} orbits, git {meta['git_hash']}, "
        f"{meta['compiler']}, {meta['build_type']}"
    )
    return config, gx, gy, meta, points, run


@app.cell
def _(data, pl, points):
    # How many orbits got each label. replace_strict turns the codes 0..4 into names
    # from data.REGIME_NAMES ("strict": an unknown code is an error, not kept silently).
    points.group_by("regime").len().sort("regime").with_columns(
        pl.col("regime")
        .replace_strict(data.REGIME_NAMES, return_dtype=pl.String)
        .alias("name")
    )
    return


@app.cell
def _(config, meta, mo, point):
    ph_settings = point.ph_checks(meta)
    horizon = point.label_horizon(config)
    statistics = point.chart_statistics(ph_settings)
    colour_by = mo.ui.dropdown(
        ["regime", "why not PH", *statistics], value="regime", label="colour by"
    )
    colour_by
    return colour_by, horizon, ph_settings, statistics


@app.cell
def _(colour_by, config, data, gx, gy, horizon, np, pl, point, points, statistics):
    # The colour class of every pixel, for the picture:
    #   0 escaped
    #   1 regular, LE1 < 0 (a stable cycle)
    #   2 regular, LE1 = 0 (a torus)
    #   3 chaotic (hyperbolic included)
    #   4 pseudohyperbolic
    # Only attempt 0 is used, so there is one orbit per pixel.
    _le_zero = config["labels"]["le_zero"]  # |LE| below this counts as 0
    _regime = pl.col("regime")
    # pl.when(...).then(...) is if / elif / else for a whole column: the first true condition wins.
    _class = (
        pl.when(_regime == data.ESCAPED).then(0)
        .when((_regime == data.REGULAR) & (pl.col("le1") < -_le_zero)).then(1)
        .when(_regime == data.REGULAR).then(2)
        .when(_regime == data.PSEUDOHYPERBOLIC).then(4)
        .otherwise(3)
    )
    _mode = colour_by.value
    colour_names = ()
    pixels = points.filter(pl.col("attempt") == 0)
    if _mode == "regime":
        colour_names = (
            "escaped",
            r"$\Lambda_1 < 0$",
            r"$\Lambda_1 = 0$",
            r"$\Lambda_1 > 0$",
            r"$\Lambda_1 > 0$, PH",
        )
        _values = _class
    elif _mode == "why not PH":
        colour_names = point.WHY_NOT_PH
        _values = point.why_not_ph(horizon).replace_strict(
            {name: index for index, name in enumerate(colour_names)},
            return_dtype=pl.Int8,
        )
    else:
        # Only chaotic and PH pixels enter the statistics and their colour limits.
        _values = pl.when(_regime.is_in([data.CHAOTIC, data.PSEUDOHYPERBOLIC])).then(
            statistics[_mode]
        )
    _colours = pixels.select(_values.cast(pl.Float64)).to_series().to_numpy()
    # Grid rows are j and columns are i. NaN draws as grey.
    grid = np.full((gy["n"], gx["n"]), np.nan)
    grid[pixels["j"].to_numpy(), pixels["i"].to_numpy()] = np.where(
        np.isfinite(_colours), _colours, np.nan
    )
    # True where the run has a row. A NaN pixel with a row matches no class.
    computed = np.zeros(grid.shape, dtype=bool)
    computed[pixels["j"].to_numpy(), pixels["i"].to_numpy()] = True
    dx = (gx["max"] - gx["min"]) / (gx["n"] - 1)  # pixel size along x
    dy = (gy["max"] - gy["min"]) / (gy["n"] - 1)  # pixel size along y
    return colour_names, computed, dx, dy, grid, pixels


@app.cell
def _(
    ListedColormap, Patch, colour_by, colour_names, computed, config, dx, dy,
    grid, gx, gy, horizon, meta, mo, np, plt,
):
    _grey = "#d0d0d0"
    if colour_names:
        _colours = (
            ["white", "#2ca02c", "#4fc3f7", "#ffd400", "#d62728"]
            if colour_by.value == "regime"
            else [
                "white", "#2ca02c", "#f2ca19", "#e28632", "#9467bd",
                "#008176", "#2679b2", "#d62728", "#212121",
            ]
        )
        _cmap = ListedColormap(_colours).with_extremes(bad=_grey)
        _vmin, _vmax = -0.5, len(colour_names) - 0.5
    else:
        _cmap = plt.get_cmap("viridis").with_extremes(bad=_grey)
        _finite = grid[np.isfinite(grid)]
        _vmin, _vmax = np.percentile(_finite, [1, 99]) if _finite.size else (0, 1)
    # Axis names in LaTeX; a name not in this dict is shown as it is.
    _tex = {"M1": r"$M_1$", "M2": r"$M_2$", "A": r"$A$", "C": r"$C$"}

    _fig, _ax = plt.subplots(figsize=(7, 6))
    chart_image = _ax.imshow(
        grid,
        origin="lower",  # row 0 at the bottom, like a y axis
        cmap=_cmap,
        vmin=_vmin,
        vmax=_vmax,
        interpolation="nearest",  # sharp pixels, no smoothing
        aspect="auto",  # fill the figure; pixels need not be square
        # Axis coordinates of the picture's edges. Pixel centres sit at the grid values,
        # so the edges are half a pixel further out.
        extent=[
            gx["min"] - dx / 2,
            gx["max"] + dx / 2,
            gy["min"] - dy / 2,
            gy["max"] + dy / 2,
        ],
    )
    _ax.set_xlabel(_tex.get(gx["name"], gx["name"]))
    _ax.set_ylabel(_tex.get(gy["name"], gy["name"]))
    _ax.set_title(
        f"B = {config['map']['B']}, H = {horizon:.0e}, git {meta['git_hash']}"
    )
    if colour_names:
        _handles = [
            Patch(facecolor=_cmap(k), edgecolor="black", label=name)
            for k, name in enumerate(colour_names)
        ]
        # Grey pixels: no row yet, or a row that matches no class. Name the cases that occur.
        _label = " or ".join(
            name
            for name, present in (
                ("not computed yet", not computed.all()),
                ("no matching class", (np.isnan(grid) & computed).any()),
            )
            if present
        )
        if _label:
            _handles.append(Patch(facecolor=_grey, edgecolor="black", label=_label))
        _ax.legend(handles=_handles, loc="upper right")
    else:
        _fig.colorbar(chart_image, ax=_ax, label=colour_by.value)
    # Make the plot selectable: drag a box, and the box arrives in chart.value.
    # debounce=True sends the box when you release the mouse, not all the time while dragging.
    chart = mo.ui.matplotlib(_ax, debounce=True)
    chart
    return chart, chart_image


@app.cell
def _(chart, gx, gy, mo, pixels, pl):
    # Wait until a box is drawn; mo.stop ends the cell here and shows the message.
    mo.stop(not chart.value, mo.md("Drag a small box on the chart to pick a point."))
    # get_mask gives True for every point inside the box; keep those rows.
    _mask = chart.value.get_mask(
        pixels[gx["name"]].to_numpy(), pixels[gy["name"]].to_numpy()
    )
    _sel = pixels.filter(pl.Series(_mask))
    mo.stop(
        _sel.height == 0, mo.md("No pixel inside the box; drag a slightly larger one.")
    )
    # Several pixels can be inside the box. Take the one closest to their middle:
    # sort by the squared distance from the average (i, j) and keep the first row.
    pick = _sel.sort(
        (pl.col("i") - pl.col("i").mean()) ** 2
        + (pl.col("j") - pl.col("j").mean()) ** 2
    ).head(1)
    pick
    return (pick,)


@app.cell
def _(chart_image, dx, dy, grid, gx, gy, pick, plt):
    # Zoom: the pixels within 40 of the pick in each direction, with a black cross on the pick.
    _i0, _j0 = int(pick["i"][0]), int(pick["j"][0])  # the picked pixel
    _r = 40  # half-width of the zoom, in pixels
    # Index ranges of the zoom, cut off at the edges of the chart.
    _ilo, _ihi = max(_i0 - _r, 0), min(_i0 + _r + 1, grid.shape[1])
    _jlo, _jhi = max(_j0 - _r, 0), min(_j0 + _r + 1, grid.shape[0])
    fig_z, ax_z = plt.subplots(figsize=(4, 4))
    ax_z.imshow(
        grid[_jlo:_jhi, _ilo:_ihi],  # the piece of the picture
        origin="lower",
        cmap=chart_image.get_cmap(),
        norm=chart_image.norm,
        interpolation="nearest",
        aspect="auto",
        # Axis coordinates of the piece's edges: pixel _ilo starts half a pixel left of its centre, etc.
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
def _(config, horizon, mo, pick):
    # The replay turns angles on, even if the stored run had them off.
    _stored = ("stored length (reproduces the label)" if config["analysis"].get("angles", True)
               else "stored length (label can differ: replay uses angles)")
    angle_steps = mo.ui.dropdown(
        {
            _stored: int(pick["n_steps"][0]),
            "1e6": 1_000_000,
            f"H = {horizon:,} (checks for PH and hyperbolic pilot labels)": horizon,
        },
        value=_stored,
        label="orbit length",
    )
    orbit_points = mo.ui.dropdown(
        {"1e4": 10_000, "1e5": 100_000}, value="1e5", label="points in 3D"
    )
    # The notes are separate cells, so this switch does not redraw the figures.
    explanations = mo.ui.checkbox(value=True, label="notes and formulas")
    mo.hstack([angle_steps, orbit_points, explanations], justify="start")  # side by side
    return angle_steps, explanations, orbit_points


@app.cell
def _(angle_steps, mo, orbit_points, pick, point, run):
    bins = 200  # histogram bins for log10(sin beta)
    # The saved window fits inside the requested measurement length.
    _i = int(pick["i"][0])
    _j = int(pick["j"][0])
    _a = int(pick["attempt"][0])
    try:
        _result = point.run_point(
            run, _i, _j, _a, angle_steps.value, min(orbit_points.value, angle_steps.value), bins
        )
    except (RuntimeError, KeyError, OSError) as _error:
        _message = getattr(_error, "stderr", None) or str(_error)
        mo.stop(True, mo.md(f"henon_point failed\n\n```text\n{_message}\n```"))
    detail = _result.points
    orbit = _result.windows
    diagnostics = _result.diagnostics
    mo.md(f"```text\n{_result.stderr.strip()}\n```") if _result.stderr else None
    return bins, detail, diagnostics, orbit


@app.cell
def _(config, detail, mo, ph_settings, pick, point):
    # The comparisons show the measured values. The flags say which checks ran.
    _rows = point.check_rows(
        pick.row(0, named=True), detail.row(0, named=True), config["labels"], ph_settings
    )
    _table = [
        "| Check or value | Threshold | Stored | Recomputed |",
        "| --- | --- | --- | --- |",
        *("| " + " | ".join(row) + " |" for row in _rows),
    ]
    mo.md("### PH checks\n\n" + "\n".join(_table))
    return


@app.cell
def _(config, explanations, mo, ph_settings):
    mo.stop(not explanations.value)
    _labels = config["labels"]
    mo.md(
        r"""
**Notation, used under all figures.** The map is $x_{k+1} = F(x_k)$ with Jacobian
$J_k = DF(x_k)$ and $\det J_k = B$. The steps $k = 1, \dots, n$ are the measured steps after
the transient, $n$ is the orbit length, and $p = n/10$ is the prefix.

- Forward sweep: $u_{k+1} = J_k u_k / \lVert J_k u_k \rVert$ spans $E^u$, and
  $\nu_{k+1} = J_k^{-T} \nu_k / \lVert J_k^{-T} \nu_k \rVert$ is the unit normal of $E^{cu}$.
- Backward sweep: $s_k$ spans $E^{ss}$ (iterated with $J^{-1}$), and $\mu_k$ is the unit
  normal of $E^{cs}$ (iterated with $J^{T}$).
- Exponents: $\Lambda_1 = \frac{1}{n} \sum_{k=1}^{n} \ln \lVert J_k u_k \rVert$,
  $\Lambda_3 = -\frac{1}{n} \sum_{k=1}^{n} \ln \lVert J_k^{-T} \nu_k \rVert$,
  $\Lambda_2 = \ln|B| - \Lambda_1 - \Lambda_3$.
- Angles: $\sin\beta_{1,k} = |\langle u_k, \mu_k \rangle|$ ($E^u$ against $E^{cs}$) and
  $\sin\beta_{2,k} = |\langle \nu_k, s_k \rangle|$ ($E^{cu}$ against $E^{ss}$).
  `min_beta2` $= \arcsin \min_{k \le n} \sin\beta_{2,k}$; `min_beta2_prefix` uses $k \le p$.
- Area: $a_k = \ln|B| + \ln \lVert J_k^{-T} \nu_k \rVert$ is the log of the area growth of
  $E^{cu}$ in step $k$. $A(0) = 0$ and $A(k) = a_1 + \dots + a_k$, so $A(n)/n = \Lambda_1 + \Lambda_2$.
- Windows: $G_L(k) = A(k) - A(k - L)$ for $L \le k$. Over the steps up to $N$, the minimum
  rate is $r_L(N) = \min_{L \le k \le N} G_L(k)/L$ and the nonpositive count is
  $c_L(N) = \#\{k \le N : G_L(k) \le 0\}$.
- Drawdown: $D(k) = \max_{0 \le j \le k} A(j) - A(k)$, the fall of $A$ below its earlier record.
- Singular values of the product $P$ of $L$ Jacobians: $s_1 \ge s_2 \ge s_3$ with
  $s_1 = \lVert P \rVert_2$, $s_3 = 1 / \lVert P^{-T} \rVert_2$ and $s_2 = |B|^L / (s_1 s_3)$.
  $\ln(s_1 s_2) = L \ln|B| - \ln s_3$ is the largest log-area growth of any plane, and
  $\ln(s_2 / s_3)$ is the gap.
- Blocks: $\delta_b = \ln(s_2/s_3)$ of the product over the steps $(b-1) L_b + 1, \dots, b L_b$.
  The blocks do not overlap.

**Table rows.** LE1 + LE2 $= \Lambda_1 + \Lambda_2$. LE3 $= \Lambda_3$.
LE2 − LE3 $= \Lambda_2 - \Lambda_3$ must exceed `le_zero`, else $E^{cu}$ and $E^{ss}$ are not
resolved. The sine ratio is $\sin(\text{min\_beta2}) / \sin(\text{min\_beta2\_prefix})$: how
far $\beta_2$ fell between step $p$ and step $n$. Nonpositive windows $= c_{L_\ell}(n)$.
Min area rate $= r_{L_r}(n)$. Kept share $= r_{L_\ell}(n) / r_{L_\ell}(p)$.
`sv_gap_min` is $\min_b \delta_b$ at $p$ → at $n$; "normalized" divides it by
$L_b (\Lambda_2 - \Lambda_3)$.

**Decision.** PH needs the first four rows, the sine ratio, and a clear area screen.
The screen gives long contraction if $c_{L_\ell}(n) > 0$. Otherwise it gives clear if the
min area rate and the kept share pass, and unresolved if not. "Stored" is the chart run;
"Recomputed" is this replay.
"""
        + rf"""
Here $L_r$ = {ph_settings["area_rate_window"]}, $L_\ell$ = {ph_settings["area_long_window"]},
$L_b$ = {ph_settings["sv_gap_product_steps"]}, `area_rate_min` = {ph_settings["area_rate_min"]},
`area_keep_ratio` = {ph_settings["area_keep_ratio"]},
`beta2_fall_ratio` = {ph_settings["beta2_fall_ratio"]}, `beta_min` = {_labels["beta_min"]},
`le_zero` = {_labels["le_zero"]}.
"""
    )
    return


@app.cell
def _(detail, np):
    unresolved_angles = set()
    for _angle in ("beta1", "beta2"):
        _minimum = detail[f"min_{_angle}"][0]
        if _minimum is None or np.isnan(_minimum):
            unresolved_angles.add(_angle)
    return (unresolved_angles,)


@app.cell
def _(config, detail, diagnostics, mo, ph_settings, plt, unresolved_angles):
    _steps = diagnostics["checkpoint_steps"][0].to_numpy()
    mo.stop(_steps.size == 0, mo.md("No checkpoints for this orbit."))
    _fig, ((_le, _angles), (_rates, _drawdown), (_sv, _empty)) = plt.subplots(3, 2, figsize=(11, 10), sharex=True)
    _empty.set_visible(False)

    # LE2 needs its own scale. The other exponents share the left scale.
    _le2 = _le.twinx()
    _lines = [
        *_le.plot(_steps, diagnostics["checkpoint_le1"][0], ".-", label="LE1"),
        *_le.plot(_steps, diagnostics["checkpoint_le3"][0], ".-", label="LE3"),
        *_le2.plot(_steps, diagnostics["checkpoint_le2"][0], ".-", color="C2", label="LE2"),
    ]
    _le.set_ylabel("LE1 and LE3")
    _le2.set_ylabel("LE2", color="C2")
    _le.legend(handles=_lines)

    for _angle, _color in (("beta1", "C0"), ("beta2", "C1")):
        _raw = _angle in unresolved_angles
        _angles.plot(
            _steps, diagnostics[f"checkpoint_min_{_angle}"][0],
            ".--" if _raw else ".-",
            color="grey" if _raw else _color,
            label=f"{_angle} (raw, gap unresolved)" if _raw else _angle,
        )
    _angles.axhline(config["labels"]["beta_min"], color="gray", ls="--", label="beta_min")
    _angles.set_yscale("log")
    _angles.set_ylabel("Minimum angle (rad)")
    _angles.legend()

    for _length in ph_settings["area_windows"]:
        _rates.plot(_steps, diagnostics[f"checkpoint_area_rate_min_{_length}"][0], ".-", label=f"L = {_length}")
    _rates.axhline(ph_settings["area_rate_min"], color="gray", ls="--", label="area_rate_min")
    _rates.set_ylabel("Minimum area rate per step")
    _rates.legend()
    _drawdown.plot(_steps, diagnostics["checkpoint_area_drawdown"][0], ".-")
    _drawdown.set_ylabel("Area drawdown")
    _block = ph_settings["sv_gap_product_steps"]
    if _block:
        # Per step, as in the other singular-value plots.
        _sv.plot(_steps, diagnostics["checkpoint_sv_gap_min"][0] / _block, ".-")
    else:
        _sv.text(0.5, 0.5, "Not computed: this run has\nanalysis.sv_gap_product_steps = 0",
                 transform=_sv.transAxes, ha="center", va="center")
    _sv.set_ylabel("Minimum singular-value gap per step")

    # The dashed line marks the prefix used by the uniformity checks.
    for _ax in (_le, _angles, _rates, _drawdown, _sv):
        _ax.set_xscale("log")
        _ax.axvline(detail["n_steps"][0] / 10, color="gray", ls="--", lw=0.8)
    for _ax in (_rates, _drawdown, _sv):
        _ax.set_xlabel("Measured steps")
    _fig.suptitle("Convergence at checkpoints")
    _fig.tight_layout()
    _fig
    return


@app.cell
def _(explanations, mo, orbit):
    mo.stop(not explanations.value or orbit.height == 0)
    mo.md(
        r"""
Each point is measured over the first $N$ steps, for
$N \in \{10^3, 2 \cdot 10^3, 5 \cdot 10^3, 10^4, \dots\}$ below $n$, and for $N = p$ and $N = n$.
A curve that still moves at the right end has not converged. The dashed vertical line is
$N = p$, the step that the sine ratio and the kept share compare with $n$.

- LE1, LE2, LE3: $\Lambda_i(N)$, the sums of the exponents taken over $k \le N$ and divided
  by $N$. LE2 has its own scale on the right.
- Minimum angle: $\min_{k \le N} \beta_{i,k}$. Dashed: `beta_min`.
- Minimum area rate: $r_L(N)$ for each $L$. Dashed: `area_rate_min`.
- Area drawdown: $\max_{k \le N} D(k)$.
- Minimum singular-value gap per step: $\min_b \delta_b / L_b$ over the blocks that end by
  step $N$.
"""
    )
    return


@app.cell
def _(detail, diagnostics, mo, np, ph_settings, plt, unresolved_angles):
    _steps = diagnostics["checkpoint_steps"][0].to_numpy()
    mo.stop(_steps.size == 0, mo.md("No checkpoints for this orbit."))
    _lengths = ph_settings["area_windows"]
    _prefix_step = detail["n_steps"][0] // 10
    _prefix = np.flatnonzero(_steps == _prefix_step)
    _fig, (_area_ax, _gap_ax) = plt.subplots(1, 2, figsize=(11, 4))
    _violations = False
    for _length in _lengths:
        _area = np.asarray(diagnostics[f"checkpoint_area_rate_min_{_length}"][0])
        _matched = np.asarray(diagnostics[f"checkpoint_sv_ecu_rate_min_{_length}"][0])
        _sv_area = np.asarray(diagnostics[f"checkpoint_sv_area_rate_min_{_length}"][0])
        _violations |= bool(np.any(_area > _matched) or np.any(_matched > _sv_area + 1e-9))
    for _index, _style, _label in ((-1, "-", "last"),
                                    (int(_prefix[0]) if _prefix.size else None, ":", "prefix")):
        if _index is None:
            continue
        for _ax, _column, _name, _color in (
            (_area_ax, "checkpoint_area_rate_min", "E^cu", "C0"),
            (_area_ax, "checkpoint_sv_ecu_rate_min", "E^cu at SV starts", "C3"),
            (_area_ax, "checkpoint_sv_area_rate_min", "singular-value area", "C1"),
            (_gap_ax, "checkpoint_sv_gap_rate_min", "singular-value gap", "C2"),
        ):
            _values = [diagnostics[f"{_column}_{length}"][0][_index] for length in _lengths]
            _raw = "beta2" in unresolved_angles and _column in ("checkpoint_area_rate_min", "checkpoint_sv_ecu_rate_min")
            # Dashed and dash-dot distinguish last and prefix when both curves are raw.
            _line_style = ("--" if _label == "last" else "-.") if _raw else _style
            _marker = "s" if _column == "checkpoint_sv_ecu_rate_min" else "o"
            _ax.plot(_lengths, _values, marker=_marker, ls=_line_style,
                     color="grey" if _raw else _color,
                     label=f"{_name}{' (raw)' if _raw else ''}, {_label}")
    _area_ax.axhline(0, color="gray", lw=0.8)
    _area_ax.axhline(ph_settings["area_rate_min"], color="gray", ls="--", label="area_rate_min")
    if detail["le2"][0] is not None and detail["le3"][0] is not None:
        _gap_ax.axhline(detail["le2"][0] - detail["le3"][0], color="gray", ls="--", label="LE2 - LE3")
    for _ax in (_area_ax, _gap_ax):
        _ax.set_xscale("log")
        _ax.set_xlabel("Window length L")
        _ax.legend()
    _area_ax.set_ylabel("Minimum area rate")
    _gap_ax.set_ylabel("Minimum singular-value gap rate")
    _fig.suptitle("Lower edge against window length")
    _fig.tight_layout()
    _warning = mo.callout(mo.md("The window minimum relations are violated. This indicates a bug."), kind="warn") if _violations else None
    mo.vstack([_fig, *([_warning] if _violations else [])])
    return


@app.cell
def _(explanations, mo, orbit, ph_settings):
    mo.stop(not explanations.value or orbit.height == 0)
    _strides = ", ".join(f"{length // 8 or 1} for L = {length}" for length in ph_settings["area_windows"])
    mo.md(
        r"""
For each window length $L$, the smallest rate over the windows that end by step $n$ (solid,
"last") or by step $p$ (dotted, "prefix"). The singular-value windows start only every
$d_L = \max(1, \lfloor L/8 \rfloor)$ steps. $S_L(N)$ is the set of their end steps up to $N$.

- E^cu (blue): $r_L(N) = \min_{L \le k \le N} G_L(k)/L$, over all windows.
- E^cu at SV starts (red): $\min_{k \in S_L(N)} G_L(k)/L$, over the singular-value windows.
- Singular-value area (orange): $\min_{k \in S_L(N)} \ln(s_1 s_2)/L$, with $P = J_k \cdots J_{k-L+1}$.
- Singular-value gap (right): $\min_{k \in S_L(N)} \ln(s_2/s_3)/L$.
  Dashed: $\Lambda_2 - \Lambda_3$, its limit for large $L$.
- Reference lines: 0 (solid) and `area_rate_min` (dashed).

Blue ≤ red, because red uses a subset of the windows. Red ≤ orange, because no plane grows
by more than $s_1 s_2$, so $G_L(k) \le \ln(s_1 s_2)$ for the same window. A violation shows a
warning. Blue to red is the cost of the coarse start grid. Red to orange is how far $E^{cu}$
is from the most expanded plane. Under domination, this difference is bounded, so per step it
shrinks as $L$ grows. A positive gap rate that does not fall with $L$ agrees with domination
along this orbit. It does not prove it: all curves are minima over one finite orbit.
"""
        + f"\nStrides $d_L$: {_strides}."
    )
    return


@app.cell
def _(mo):
    _zoom_label = "around the deepest drawdown in the saved window"
    window_view = mo.ui.dropdown(
        [_zoom_label, "full window"],
        value=_zoom_label,
        label="window view",
    )
    window_half_width = mo.ui.number(
        start=50, stop=5000, step=1, value=300, debounce=True, label="half-width (steps)"
    )
    mo.hstack([window_view, window_half_width], justify="start")
    return window_half_width, window_view


@app.cell
def _(
    detail, diagnostics, mo, np, ph_settings, plt, point,
    unresolved_angles, window_half_width, window_view,
):
    _area = diagnostics["area_increment"][0].to_numpy()
    mo.stop(_area.size == 0, mo.md("No window diagnostics for this orbit."))
    _steps = np.arange(_area.size)
    _length = ph_settings["sv_gap_product_steps"]
    _drawdowns, _deepest = point.drawdown(_area)
    _zoom = window_view.value == "around the deepest drawdown in the saved window"
    _limits = None
    if _zoom and _deepest is not None:
        _start, _end = _deepest
        _centre = (_start + _end - 1) / 2
        _half_width = window_half_width.value or 300
        _limits = (max(0, _centre - _half_width), min(_area.size, _centre + _half_width))

    def _draw(ax, steps, values, *, color="C0", linestyle="-", label=None):
        if _limits is None:
            edges, lower, upper = point.bin_envelope(steps, values)
            # Use both edges of each bin so its band stops at the next edge.
            ax.fill_between(
                np.repeat(edges, 2)[1:-1], np.repeat(lower, 2), np.repeat(upper, 2),
                color=color, edgecolor=color, linestyle=linestyle, lw=0.5,
                alpha=0.45, label=label,
            )
        else:
            shown = (steps >= _limits[0]) & (steps <= _limits[1])
            ax.plot(steps[shown], values[shown], color=color, linestyle=linestyle, lw=0.8, label=label)

    _fig, ((_distance, _angles), (_rate, _sv)) = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    _draw(_distance, _steps, _drawdowns)
    if _deepest is not None:
        _distance.axvspan(_deepest[0] - 0.5, _deepest[1] - 0.5, color="C0", alpha=0.35)
    _distance.set_ylabel("Drawdown D")

    for _angle, _color in (("beta1", "C0"), ("beta2", "C1")):
        _sine = diagnostics[f"sin_{_angle}"][0].to_numpy()
        _raw = _angle in unresolved_angles
        _draw(
            _angles, _steps, np.where(_sine > 0, _sine, np.nan),
            color="grey" if _raw else _color,
            linestyle="--" if _raw else "-",
            label=f"sin {_angle} (raw, gap unresolved)" if _raw else f"sin {_angle}",
        )
    _angles.set_yscale("log")
    _angles.set_ylabel("Sine of angle")
    _angles.legend()

    for _mean_length in dict.fromkeys((ph_settings["area_rate_window"], ph_settings["area_long_window"])):
        _draw(_rate, _steps, point.moving_mean(_area, _mean_length),
              color=f"C{0 if _mean_length == ph_settings['area_rate_window'] else 1}",
              label=f"{_mean_length}-step mean")
    _long = ph_settings["area_long_window"]
    _argmin = diagnostics[f"area_rate_argmin_{_long}"][0]
    _outside = None
    if _argmin is not None and _long <= _argmin <= _area.size:
        _rate.axvspan(_argmin - _long - 0.5, _argmin - 0.5, color="C1", alpha=0.25, label=f"minimum L = {_long}")
    elif _argmin is not None and _argmin > _area.size:
        # In the title, so the legend cannot cover it.
        _outside = f"The minimum {_long}-step window ends at step {_argmin}, after the saved window."
    _rate.axhline(detail["le1"][0] + detail["le2"][0], color="gray", ls="--", label="LE1 + LE2")
    _rate.set_ylabel("Log-area growth per step")
    _rate.legend()

    # Gap per step, as in the other singular-value plots. With no blocks, the array is empty.
    _blocks = diagnostics["sv_gap_blocks"][0].to_numpy() / (_length or 1)
    _edges = np.arange(_blocks.size + 1) * _length
    if _limits is None:
        # One value per step of each block, so every bin gets all blocks that overlap it.
        _draw(_sv, np.arange(_blocks.size * _length), np.repeat(_blocks, _length))
    else:
        # Draw each overlapping block over its span, even if its centre is outside the view.
        _shown = np.flatnonzero((_edges[:-1] < _limits[1]) & (_edges[1:] > _limits[0]))
        if _shown.size:
            _sv.stairs(_blocks[_shown], _edges[_shown[0] : _shown[-1] + 2], baseline=None)
    _sv.set_ylabel(f"Singular-value gap per step\n({_length}-step blocks)")
    if not _length:
        _sv.text(0.5, 0.5, "Not computed: this run has\nanalysis.sv_gap_product_steps = 0",
                 transform=_sv.transAxes, ha="center", va="center")
    elif detail["le2"][0] is not None and detail["le3"][0] is not None:
        _sv.axhline(detail["le2"][0] - detail["le3"][0], color="gray", ls="--", label="LE2 - LE3")
        _sv.legend()
    for _ax in (_rate, _sv):
        _ax.set_xlabel("Step index")
    _distance.set_xlim(_limits if _limits is not None else (0, _area.size))
    _full = detail["area_drawdown_final"][0]
    _full_label = "not run" if _full is None else f"{_full:.6g}"
    _title = f"Window diagnostics\nDeepest drawdown: {_drawdowns.max():.6g} saved, {_full_label} full run"
    if _outside:
        _title += "\n" + _outside
    if _zoom and _deepest is None:
        _title += "\nNo drawdown in the saved window. Showing the full window."
    _fig.suptitle(_title)
    _fig.tight_layout()
    _fig
    return


@app.cell
def _(explanations, mo, orbit):
    mo.stop(not explanations.value or orbit.height == 0)
    mo.md(
        r"""
Only the saved window: the first $W$ measured steps, $k = 1, \dots, W$, with $W$ set by
"points in 3D". The area curves come from the saved float32 increments $a_k$. In the full view, each band
spans the minimum to the maximum of the curve over bins of 200 steps. The zoom view draws the
curves as lines, from the deepest drawdown minus to plus the half-width.

- Drawdown: $D(k)$. The shaded span runs from the record step $j$ to the step $k$ of the
  largest $D(k)$. The title compares $\max_{k \le W} D(k)$ with $\max_{k \le n} D(k)$.
- Sine of angle: $\sin\beta_{1,k}$ and $\sin\beta_{2,k}$.
- Log-area growth: the moving means $G_m(k)/m = (a_{k-m+1} + \dots + a_k)/m$ for $m = L_r$
  and $m = L_\ell$, the window lengths of the screen. The smallest value of the $L_\ell$ curve
  over the whole run is $r_{L_\ell}(n)$. The shaded span marks that window if it lies in the
  saved window; otherwise the title gives its end step. Dashed: $\Lambda_1 + \Lambda_2$, the mean
  of $a_k$.
- Singular-value gap per step: $\delta_b / L_b$, drawn over the steps of block $b$.
  Dashed: $\Lambda_2 - \Lambda_3$.
"""
    )
    return


@app.cell
def _(mo, orbit):
    mo.stop(orbit.height == 0)
    orbit_colour = mo.ui.dropdown(
        ["none", "log10 sin_beta2", "log10 sin_beta1", "local area rate", "local stretch"],
        value="none",
        label="colour orbit by",
    )
    orbit_colour
    return (orbit_colour,)


@app.cell
def _(config, diagnostics, go, gx, gy, mo, np, orbit, orbit_colour, pick, plt, point, unresolved_angles):
    def _colour_bar(low, high, mark, mark_label):
        # Label both ends, and the reference if its label does not overlap an end label.
        # Drop the round ticks that would overlap these labels.
        if high <= low:
            return {"tickvals": [low], "ticktext": [f"{low:.3g}"]}
        space = 0.06 * (high - low)
        values, labels = [low, high], [f"{low:.3g} (min)", f"{high:.3g} (max)"]
        if low + space < mark < high - space:
            values.append(mark)
            labels.append(mark_label)
        for tick in plt.MaxNLocator(nbins=6).tick_values(low, high):
            if low <= tick <= high and all(abs(tick - value) > space for value in values):
                values.append(tick)
                labels.append(f"{tick:g}")
        return {"tickvals": values, "ticktext": labels}

    mo.stop(orbit.height == 0, mo.md("This orbit escapes; nothing to draw."))
    _z = orbit["series"][0].to_numpy()
    _indices = np.arange(max(0, _z.size - 2))
    _mode = orbit_colour.value
    _marker = {"size": 0.5, "color": "blue", "opacity": 0.4}
    if _mode != "none":
        _signal = {
            "log10 sin_beta2": "sin_beta2",
            "log10 sin_beta1": "sin_beta1",
            "local area rate": "area_increment",
            "local stretch": "stretch_u",
        }[_mode]
        _values = diagnostics[_signal][0].to_numpy()
        _title = _mode
        if _signal.startswith("sin_"):
            _values = point.log_positive(_values)
            if _signal.removeprefix("sin_") in unresolved_angles:
                _title += " (raw, gap unresolved)"
            # The PH rule needs beta2 above beta_min. beta1 gets the same reference.
            _mark = float(np.log10(np.sin(config["labels"]["beta_min"])))
            _mark_label = f"{_mark:.3g} (beta_min)"
        else:
            _values = point.moving_mean(_values, 30)
            # No threshold applies to 30-step means. Zero separates growth from contraction.
            _mark, _mark_label = 0.0, "0"
        # Point m uses three saved z values and belongs to the state after m + 3 steps.
        _values = _values[3 : 3 + _indices.size]
        _has_value = np.isfinite(_values)
        _indices = _indices[:_values.size][_has_value]
        _shown = _values[_has_value]
        if _shown.size:
            _low, _high = float(_shown.min()), float(_shown.max())
            _where = "below the range" if _mark < _low else "above the range" if _mark > _high else ""
            # The title always gives the threshold, also when it has no tick.
            if _signal.startswith("sin_"):
                _title += f"<br>beta_min at {_mark:.3g}" + (f", {_where}" if _where else "")
            elif _where:
                _title += f"<br>0 is {_where}"
            _marker.update(
                color=_shown, colorscale="Viridis", cmin=_low, cmax=_high, showscale=True,
                # The blank line keeps the label of the top end clear of the title.
                colorbar={"title": _title + "<br>&nbsp;", **_colour_bar(_low, _high, _mark, _mark_label)},
            )
    mo.stop(_indices.size == 0, mo.md("No points with this orbit colour."))
    fig3d = go.Figure(
        go.Scatter3d(
            x=_z[_indices],
            y=_z[_indices + 1],
            z=_z[_indices + 2],
            mode="markers",
            marker=_marker,
        )
    )
    fig3d.update_layout(
        # aspectmode="data": the same scale on all three axes, so the shape is not distorted.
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
def _(explanations, mo, orbit):
    mo.stop(not explanations.value or orbit.height == 0)
    mo.md(
        r"""
The saved window in phase space. The map sets $x_{k+1} = y_k$ and $y_{k+1} = z_k$, so each
point $(z_m, z_{m+1}, z_{m+2})$ of the saved $z$ series is one state $(x, y, z)$.
The colour belongs to the step of that state:

- local area rate: $G_{30}(k)/30$, the mean of $a_k$ over the last 30 steps;
- local stretch: the mean of $\ln \lVert J_k u_k \rVert$ over the last 30 steps;
- $\log_{10} \sin\beta_{1,k}$ or $\log_{10} \sin\beta_{2,k}$.

The colour bar spans the smallest to the largest shown value and labels both ends. It also
marks a reference: $\log_{10} \sin(\text{beta\_min})$ for the angles, and 0 for the local
rates, where growth changes to contraction. No threshold of the PH checks applies to 30-step
means. For the angles, the colour bar title always gives `beta_min`. The title also says when
the reference is outside the range. The reference has no tick when its label would overlap
an end label.
"""
    )
    return


@app.cell
def _(bins, config, detail, diagnostics, mo, np, orbit, ph_settings, plt, unresolved_angles):
    # The distributions behind the three tests. Each row has a histogram (left) and
    # F(x), the fraction of values below x (right). All three tests look at the lower tail.
    # Row 1: log10(sin beta) over the whole replay, from the henon_point histograms.
    # Row 2: the area rate G_L / L of every window of L steps in the saved window.
    # Row 3: ln(s2 / s3) per step of each singular-value block in the saved window.
    mo.stop(orbit.height == 0)
    _area = diagnostics["area_increment"][0].to_numpy()
    _product_steps = ph_settings["sv_gap_product_steps"]
    _blocks = diagnostics["sv_gap_blocks"][0].to_numpy()
    _rows = 1 + (_area.size > 0) + (_blocks.size > 0)
    _fig, _axes = plt.subplots(_rows, 2, figsize=(11, 3.5 * _rows), squeeze=False)

    def _histogram(left, right, values, edges, color, label):
        # Fractions of all values, so the rows with different counts compare.
        fraction = np.histogram(values, edges)[0] / values.size
        left.stairs(fraction, edges, color=color, label=label)
        right.step(edges[1:], np.cumsum(fraction), where="post", color=color, label=label)

    def _full_minimum(name, scale=1):
        value = detail[name][0]
        return "" if value is None or not np.isfinite(value) else f", full run min {value / scale:.3g}"

    ax_h, ax_c = _axes[0]
    _edges = np.linspace(-10, 0, bins + 1)  # bin edges: the log_histogram range in analysis.hpp
    for _name, _label, _color in (
        ("beta1", r"$\beta_1$: $E^u$ vs $E^{cs}$", "C0"),
        ("beta2", r"$\beta_2$: $E^{cu}$ vs $E^{ss}$", "C1"),
    ):
        _counts = detail[f"{_name}_hist"][0].to_numpy()  # steps per bin
        _below = detail[f"{_name}_below"][0]  # steps with sin beta < 1e-10, left of the first bin
        _total = _counts.sum() + _below  # all steps
        if _total == 0:
            continue  # angle dropped: its Lyapunov gap is unresolved
        ax_h.stairs(_counts / _total, _edges, color=_color, label=_label)  # a histogram from counts and edges
        # Fraction of steps below each right bin edge: the steps below 1e-10, plus a running sum.
        _cdf = (_below + np.cumsum(_counts)) / _total
        ax_c.step(_edges[1:], _cdf, where="post", color=_color, label=_label)
    # Reference line F = sin beta: a straight line of slope 1 on these log-log axes.
    _u = np.array([-6.0, -1.0])
    ax_c.plot(_u, 10.0**_u, "k:", lw=0.8, label="slope 1")
    for _ax in (ax_h, ax_c):
        # Dashed line: the PH threshold beta_min from the config.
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
    ax_h.set_title(f"Angles, whole replay ({detail['n_steps'][0]:,} steps)")

    if _area.size:
        _left, _right = _axes[1]
        _sums = np.r_[0.0, np.cumsum(_area, dtype=np.float64)]
        _rates = {
            length: (_sums[length:] - _sums[:-length]) / length
            for length in ph_settings["area_windows"] if length < _sums.size
        }
        _values = np.concatenate(list(_rates.values()))
        # Start at 0 or below, so a gap between 0 and the lower edge shows.
        _edges = np.linspace(min(_values.min(), 0.0), _values.max(), bins + 1)
        for _index, (_length, _rate) in enumerate(_rates.items()):
            _histogram(_left, _right, _rate, _edges, f"C{_index}",
                       f"L = {_length}" + _full_minimum(f"area_rate_min_final_{_length}"))
        for _ax in (_left, _right):
            _ax.axvline(0, color="gray", lw=0.8)
            _ax.axvline(ph_settings["area_rate_min"], color="gray", ls="--", lw=0.8, label="area_rate_min")
            _ax.set_yscale("log")
            _ax.set_xlabel(r"$G_L / L$, log-area growth per step")
        _left.set_ylabel("fraction of windows per bin")
        _right.set_ylabel("fraction of windows below x")
        _raw = " (raw)" if "beta2" in unresolved_angles else ""
        _left.set_title(f"E^cu area rate{_raw}, saved window ({_area.size:,} steps)")

    if _blocks.size:
        _left, _right = _axes[-1]
        _histogram(_left, _right, _blocks / _product_steps,
                   np.linspace(min(_blocks.min(), 0.0), _blocks.max(), bins + 1) / _product_steps,
                   "C2", f"{_product_steps}-step blocks" + _full_minimum("sv_gap_min_final", _product_steps))
        for _ax in (_left, _right):
            _ax.axvline(0, color="gray", lw=0.8)
            if detail["le2"][0] is not None and detail["le3"][0] is not None:
                _ax.axvline(detail["le2"][0] - detail["le3"][0], color="gray", ls="--", lw=0.8, label="LE2 - LE3")
            _ax.set_yscale("log")
            _ax.set_xlabel(r"$\ln(s_2/s_3)$ per step")
        _left.set_ylabel("fraction of blocks per bin")
        _right.set_ylabel("fraction of blocks below x")
        _left.set_title(f"Singular-value gap, saved window ({_blocks.size:,} blocks)")

    # One legend per row, in a corner that F(x) does not reach: upper left for the angles,
    # where F is near 0, and lower right for the rates, where F is near 1.
    for _row, (_left, _right) in enumerate(_axes):
        _right.legend(fontsize=8, loc="upper left" if _row == 0 else "lower right")
    _fig.tight_layout()
    _fig
    return


@app.cell
def _(explanations, mo, orbit):
    mo.stop(not explanations.value or orbit.height == 0)
    mo.md(
        r"""
Each row has a histogram (left, the fraction of values per bin) and
$F(x) = \#\{\text{values} < x\} / \#\{\text{values}\}$ (right). All three tests look at the
lower tail, so read the left end of $F$. On the log axis, the smallest visible $F$ is
$1/\#\{\text{values}\}$.

- Angles, whole replay: the values $\log_{10} \sin\beta_{i,k}$ for $k = 1, \dots, n$, in bins
  on $[-10, 0]$. Steps with $\sin\beta < 10^{-10}$ count in $F$. Dashed:
  $\log_{10} \sin(\text{beta\_min})$. Dotted: $F(x) = 10^x$, slope 1 on these axes. In these
  maps the $\beta_1$ tail and a non-PH $\beta_2$ tail follow about this slope. A PH $\beta_2$
  ends at a hard edge.
- E^cu area rate, saved window: the values $G_L(k)/L$ for $L \le k \le W$, that is
  $W - L + 1$ overlapping windows for each $L$. Neighbouring windows share most steps, so the
  counts are not independent. Solid: 0. Dashed: `area_rate_min`. Legend: $r_L(n)$, the
  minimum over the whole replay.
- Singular-value gap, saved window: the values $\delta_b / L_b$ of the $\lfloor W / L_b \rfloor$
  blocks. Solid: 0. Dashed: $\Lambda_2 - \Lambda_3$. Legend: $\min_b \delta_b / L_b$ over the
  whole replay.
"""
    )
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
