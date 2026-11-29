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
    "area drift",
    "area check missing",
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
        path = Path(out_dir)
        return PointResult(
            pl.read_parquet(path / "points.parquet"),
            pl.read_parquet(path / "windows.parquet"),
            pl.read_parquet(path / "diagnostics.parquet"),
            proc.stderr,
        )


def ph_checks(metadata: dict[str, str]) -> dict:
    """Read the PH settings from the run metadata."""
    return json.loads(metadata["ph_checks"])


def label_horizon(config: dict) -> int:
    return max(config["analysis"]["n_steps"], config["labels"]["confirm_steps"])


def why_not_ph(horizon: int) -> pl.Expr:
    """Classify rows with the generator's label and uniformity flags."""
    regime = pl.col("regime")
    chaotic = regime == data.CHAOTIC
    steps = pl.col("n_steps")
    area = pl.col("area_drift")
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
        .when(chaotic & area)
        .then(pl.lit("area drift"))
        .when(chaotic & area.is_null() & beta.is_not_null())
        .then(pl.lit("area check missing"))
        .when(chaotic & ~area & beta.fill_null(True))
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
    for slot, fraction in enumerate(settings["area_margins"]):
        final = pl.col(f"area_gap_final_{slot}")
        prefix = pl.col(f"area_gap_prefix_{slot}")
        statistics[f"log10 longest gap (slot {slot}, fraction {fraction:g})"] = (
            final.log10()
        )
        statistics[f"gap growth (slot {slot}, fraction {fraction:g})"] = final - prefix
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


def record_gap(
    area_increment: np.ndarray, eps: float
) -> tuple[np.ndarray, tuple[int, int]]:
    """Return D after each step and the bounds of the longest gap.

    Bounds count completed steps. Zero is the initial record.
    """
    increments = np.asarray(area_increment, dtype=np.float64) - eps
    curve = np.empty_like(increments)
    distance = 0.0
    previous = 0
    longest = (0, 0)
    for step, increment in enumerate(increments, start=1):
        distance += increment
        if distance > 0.0:
            if step - previous > longest[1] - longest[0]:
                longest = (previous, step)
            previous = step
            distance = 0.0
        curve[step - 1] = distance
    if len(increments) - previous > longest[1] - longest[0]:
        longest = (previous, len(increments))
    return curve, longest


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
    margins = settings["area_margins"]
    slot = margins.index(settings["area_margin_decide"])
    growth = _difference(row[f"area_gap_final_{slot}"], row[f"area_gap_prefix_{slot}"])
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
        (
            f"Gap growth (slot {slot}, fraction {margins[slot]:g})",
            growth,
            "<",
            settings["area_drift_min"],
            lt,
        ),
    ]
    rows = [
        (name, f"{symbol} {_value(threshold)}", _check(value, threshold, compare))
        for name, value, symbol, threshold, compare in comparisons
    ]
    rows.extend(
        [
            ("n_steps", "", _value(row["n_steps"])),
            ("Regime", "", data.REGIME_NAMES[row["regime"]]),
            ("area_drift", "", _value(row["area_drift"])),
            ("beta2_unresolved", "", _value(row["beta2_unresolved"])),
        ]
    )
    for slot, fraction in enumerate(margins):
        prefix_gap = _value(row[f"area_gap_prefix_{slot}"])
        final_gap = _value(row[f"area_gap_final_{slot}"])
        rows.append(
            (
                f"Record gap (slot {slot}, fraction {fraction:g})",
                "",
                f"{prefix_gap} → {final_gap}",
            )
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
