"""Replay a picked orbit and read its PH diagnostics."""

import json
import math
import os
import subprocess
from dataclasses import dataclass
from operator import ge, gt, lt
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from hyperbolicity_ml import data

WHY_NOT_PH = (
    "escaped",
    "regular",
    "chaotic, pilot label only",
    "PH rule failed at H",
    "long area contraction",
    "area unresolved",
    "beta2 falling or missing",
    "PH",
    "hyperbolic",
)


@dataclass
class PointResult:
    points: pl.DataFrame
    windows: pl.DataFrame
    diagnostics: pl.DataFrame
    stderr: str


def run_point(
    run: str | Path,
    i: int,
    j: int,
    attempt: int,
    n_steps: int,
    window_length: int,
    histogram_bins: int = 0,
) -> PointResult:
    """Run henon_point in a private directory and load its three tables."""
    binary = Path(os.environ["HENON_BIN"]) / "henon_point"
    with TemporaryDirectory(prefix="henon_point-") as out_dir:
        try:
            proc = subprocess.run(
                [
                    binary,
                    data.run_dir(run),
                    str(i),
                    str(j),
                    str(attempt),
                    str(n_steps),
                    str(window_length),
                    str(histogram_bins),
                    out_dir,
                ],
                capture_output=True,
                text=True,
                check=True,
            )
        except subprocess.CalledProcessError as error:
            raise RuntimeError(error.stderr or str(error)) from error
        path = Path(out_dir)
        settings = ph_checks(data.load_metadata(run))
        diagnostics = pl.read_parquet(path / "diagnostics.parquet")
        try:
            data.read_file_metadata(path / "points.parquet")
        except (KeyError, ValueError) as error:
            raise RuntimeError(
                "henon_point in $HENON_BIN does not match this code; "
                "rebuild it with just build in henon_data"
            ) from error
        required = {f"checkpoint_sv_ecu_rate_min_{length}" for length in settings["area_windows"]}
        if not required.issubset(diagnostics.columns):
            raise RuntimeError(
                "henon_point in $HENON_BIN does not match this code; "
                "rebuild it with just build in henon_data"
            )
        return PointResult(
            pl.read_parquet(path / "points.parquet"),
            pl.read_parquet(path / "windows.parquet"),
            diagnostics,
            proc.stderr,
        )


def ph_checks(metadata: dict[str, str]) -> dict:
    """Read the PH settings from the run metadata."""
    settings = json.loads(metadata["ph_checks"])
    if "area_windows" not in settings:
        raise ValueError("run made before the window area screen; regenerate it")
    return settings


def label_horizon(config: dict) -> int:
    return max(config["analysis"]["n_steps"], config["labels"]["confirm_steps"])


def why_not_ph(horizon: int) -> pl.Expr:
    """Classify rows with the generator's label and uniformity flags."""
    regime = pl.col("regime")
    chaotic = regime == data.CHAOTIC
    steps = pl.col("n_steps")
    area = pl.col("area_screen")
    beta = pl.col("beta2_unresolved")
    return (
        pl.when(regime == data.ESCAPED)
        .then(pl.lit("escaped"))
        .when(regime == data.REGULAR)
        .then(pl.lit("regular"))
        .when(chaotic & (steps < horizon))
        .then(pl.lit("chaotic, pilot label only"))
        .when(chaotic & (steps == horizon) & area.is_null() & beta.is_null())
        .then(pl.lit("PH rule failed at H"))
        .when(chaotic & (area == data.AREA_LONG_CONTRACTION))
        .then(pl.lit("long area contraction"))
        .when(chaotic & (area == data.AREA_UNRESOLVED))
        .then(pl.lit("area unresolved"))
        .when(chaotic & (area == data.AREA_CLEAR) & beta.fill_null(True))
        .then(pl.lit("beta2 falling or missing"))
        .when(regime == data.PSEUDOHYPERBOLIC)
        .then(pl.lit("PH"))
        .when(regime == data.HYPERBOLIC)
        .then(pl.lit("hyperbolic"))
        .alias("why_not_ph")
    )


def chart_statistics(settings: dict) -> dict[str, pl.Expr]:
    """Build the chart expressions for the stored diagnostic values."""
    statistics = {}
    for length in settings["area_windows"]:
        final = pl.col(f"area_rate_min_final_{length}")
        prefix = pl.col(f"area_rate_min_prefix_{length}")
        statistics[f"min area rate (L = {length})"] = final
        statistics[f"kept share of min area rate (L = {length})"] = (
            pl.when(prefix > 0).then(final / prefix)
        )
        statistics[f"log10(1 + nonpositive windows) (L = {length})"] = (
            (pl.col(f"area_nonpos_final_{length}") + 1).log10()
        )
    statistics["area drawdown"] = pl.col("area_drawdown_final")
    statistics["drawdown growth"] = pl.col("area_drawdown_final") - pl.col("area_drawdown_prefix")
    le1, le2, le3 = (pl.col(name) for name in ("le1", "le2", "le3"))
    denominator = settings["sv_gap_product_steps"] * (le2 - le3)
    statistics.update(
        {
            "log10 min_beta2": pl.col("min_beta2").log10(),
            "LE2": le2,
            "LE1 + LE2": le1 + le2,
            "sv_gap_min_final / (L (LE2 - LE3))": pl.when(denominator != 0).then(
                pl.col("sv_gap_min_final") / denominator
            ),
        }
    )
    return statistics


def drawdown(area_increment: np.ndarray) -> tuple[np.ndarray, tuple[int, int] | None]:
    """Return drawdown after each step and the first deepest peak-to-trough interval."""
    area = np.r_[0.0, np.cumsum(area_increment, dtype=np.float64)]
    curve = np.maximum.accumulate(area) - area
    if len(curve) <= 1 or curve.max() == 0:
        return curve[1:], None
    trough = int(np.argmax(curve))
    peak = int(np.argmax(area[:trough + 1]))
    return curve[1:], (peak, trough)


def moving_mean(values: np.ndarray, length: int) -> np.ndarray:
    """Return trailing means at the last index of each full window."""
    means = np.full(len(values), np.nan)
    if not 0 < length <= len(values):
        return means
    finite = np.isfinite(values)
    sums = np.r_[0.0, np.cumsum(np.where(finite, values, 0.0), dtype=np.float64)]
    missing = np.r_[0, np.cumsum(~finite)]
    complete = missing[length:] == missing[:-length]
    means[length - 1 :] = np.where(
        complete, (sums[length:] - sums[:-length]) / length, np.nan
    )
    return means


def bin_envelope(
    steps: np.ndarray, values: np.ndarray, width: int = 200
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return bin edges and finite extrema for each bin of steps."""
    bins = (steps // width).astype(np.intp)
    count = bins.max(initial=-1) + 1
    edges = np.arange(count + 1) * width
    lower, upper = np.full(count, np.inf), np.full(count, -np.inf)
    finite = np.isfinite(values)
    np.minimum.at(lower, bins[finite], values[finite])
    np.maximum.at(upper, bins[finite], values[finite])
    lower[lower == np.inf] = np.nan
    upper[upper == -np.inf] = np.nan
    return edges, lower, upper


def log_positive(values: np.ndarray) -> np.ndarray:
    """Take log10 where the measurement is positive and finite."""
    return np.log10(
        values,
        out=np.full(values.shape, np.nan),
        where=np.isfinite(values) & (values > 0),
    )


def _value(value) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "not run"
    if isinstance(value, float):
        return f"{value:.8g}"
    return str(value)


def _difference(final, prefix):
    return None if final is None or prefix is None else final - prefix


def _check(value, threshold, compare) -> str:
    display = _value(value)
    if display == "not run":
        return display
    return f"{display} ({'pass' if compare(value, threshold) else 'fail'})"


def _checks(row: dict, labels: dict, settings: dict) -> list[tuple[str, str, str]]:
    le1, le2, le3 = (row[name] for name in ("le1", "le2", "le3"))
    area_rate = le1 + le2 if le1 is not None and le2 is not None else None
    le_gap = _difference(le2, le3)
    beta2, prefix = row["min_beta2"], row["min_beta2_prefix"]
    sine_prefix = math.sin(prefix) if prefix is not None else None
    ratio = math.sin(beta2) / sine_prefix if beta2 is not None and sine_prefix else None
    long_window = settings["area_long_window"]
    rate_window = settings["area_rate_window"]
    prefix_rate = row[f"area_rate_min_prefix_{long_window}"]
    final_rate = row[f"area_rate_min_final_{long_window}"]
    kept = final_rate / prefix_rate if final_rate is not None and prefix_rate is not None and prefix_rate > 0 else None
    comparisons = [
        ("LE1 + LE2", area_rate, ">", 0, gt),
        ("LE3", le3, "<", 0, lt),
        ("LE2 - LE3", le_gap, ">", labels["le_zero"], gt),
        ("min_beta2", beta2, ">", labels["beta_min"], gt),
        (
            "sin(min_beta2) / sin(min_beta2_prefix)",
            ratio,
            "≥",
            settings["beta2_fall_ratio"],
            ge,
        ),
        (f"Nonpositive windows (L = {long_window})", row[f"area_nonpos_final_{long_window}"], "=", 0, lambda x, y: x == y),
        (f"Min area rate (L = {rate_window})", row[f"area_rate_min_final_{rate_window}"], "≥", settings["area_rate_min"], ge),
        (f"Kept share (L = {long_window})", kept, "≥", settings["area_keep_ratio"], ge),
    ]
    rows = [
        (name, f"{symbol} {_value(threshold)}", _check(value, threshold, compare))
        for name, value, symbol, threshold, compare in comparisons
    ]
    rows.extend(
        [
            ("n_steps", "", _value(row["n_steps"])),
            ("Regime", "", data.REGIME_NAMES[row["regime"]]),
            ("area screen", "", data.AREA_SCREEN_NAMES.get(row["area_screen"], "not run")),
            ("beta2_unresolved", "", _value(row["beta2_unresolved"])),
        ]
    )
    sv_final = row["sv_gap_min_final"]
    denominator = settings["sv_gap_product_steps"] * le_gap if le_gap is not None else 0
    normalized = (
        sv_final / denominator if sv_final is not None and denominator != 0 else None
    )
    sv_gaps = f"{_value(row['sv_gap_min_prefix'])} → {_value(sv_final)}"
    rows.append(
        ("sv_gap_min", "", f"{sv_gaps} (normalized final {_value(normalized)})")
    )
    return rows


def check_rows(
    stored: dict, replayed: dict, labels: dict, settings: dict
) -> list[tuple[str, ...]]:
    """Return the rows of the side-by-side checks table."""
    return [
        (name, threshold, before, after)
        for (name, threshold, before), (_, _, after) in zip(
            _checks(stored, labels, settings),
            _checks(replayed, labels, settings),
            strict=True,
        )
    ]
