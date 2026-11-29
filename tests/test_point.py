import os
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from hyperbolicity_ml import data, point


def test_why_not_ph_classes():
    horizon = 10_000_000
    rows = pl.DataFrame(
        {
            "regime": [0, 1, 2, 2, 2, 2, 2, 2, 3, 4],
            "n_steps": [100_000, 100_000, 100_000] + [horizon] * 7,
            "area_drift": [None, None, None, None, True, None, False, False, False, None],
            "beta2_unresolved": [None, None, None, None, True, False, True, None, False, None],
        }
    )
    assert rows.select(point.why_not_ph(horizon)).to_series().to_list() == [
        "escaped",
        "regular",
        "chaotic, pilot label only",
        "PH rule failed at H",
        "area drift",
        "area check missing",
        "beta2 falling or missing",
        "beta2 falling or missing",
        "PH",
        "hyperbolic",
    ]


def test_record_gap_uses_strict_records_and_counts_the_open_gap():
    # A tie at step 2 is not a record. The first record is at step 3.
    _, gap = point.record_gap(np.array([-1, 1, 1, 1], dtype=np.float32), 0.0)
    assert gap == (0, 3)

    # The open gap after step 3 is longer.
    increments = np.array([-1, 1, 1, -1, 0, 0, 0], dtype=np.float32)
    curve, gap = point.record_gap(increments, 0.0)
    np.testing.assert_array_equal(curve, [-1, 0, 0, -1, -1, -1, -1])
    assert gap == (3, 7)


def test_moving_mean_needs_a_full_finite_window():
    values = np.array([1, 3, np.nan, 7, 9])
    np.testing.assert_array_equal(
        point.moving_mean(values, 2), [np.nan, 2, np.nan, np.nan, 8]
    )


def test_bin_envelope_uses_step_positions_and_keeps_the_partial_bin():
    steps = np.array([15, 195, 200, 215, 230, 615])
    values = np.array([3.0, -2.0, -4.0, 7.0, np.nan, 4.0])

    edges, lower, upper = point.bin_envelope(steps, values)

    np.testing.assert_array_equal(edges, [0, 200, 400, 600, 800])
    np.testing.assert_array_equal(lower, [-2, -4, np.nan, 4])
    np.testing.assert_array_equal(upper, [3, 7, np.nan, 4])


def test_known_point_matches_window_checkpoint():
    bin_dir = os.environ.get("HENON_BIN")
    if not bin_dir or not (Path(bin_dir) / "henon_point").is_file():
        pytest.skip("henon_point is missing. Set HENON_BIN to its directory.")
    if not os.environ.get("HENON_DATA"):
        pytest.skip("HENON_DATA is unset")
    run = data.run_dir("charts/quad_b07")
    if not (run / "config.toml").is_file() or not any(
        (run / "points").glob("part-*.parquet")
    ):
        pytest.skip("charts/quad_b07 is missing")

    result = point.run_point(run, 643, 221, 0, 1_000_000, 100_000)
    row = result.points.row(0, named=True)
    diagnostics = result.diagnostics.row(0, named=True)
    checkpoint = diagnostics["checkpoint_steps"].index(100_000)
    area = result.diagnostics["area_increment"][0].to_numpy()
    stretch = result.diagnostics["stretch_u"][0].to_numpy()
    assert area.shape == stretch.shape == (100_000,)
    assert area.dtype == stretch.dtype == np.dtype("float32")

    slots = [
        slot
        for slot in range(len(point.ph_checks(data.load_metadata(run))["area_margins"]))
        if diagnostics[f"checkpoint_area_gap_{slot}"] is not None
    ]
    assert slots
    for slot in slots:
        _, (start, end) = point.record_gap(area, row[f"area_eps_{slot}"])
        assert end - start == diagnostics[f"checkpoint_area_gap_{slot}"][checkpoint], (
            f"slot {slot}: float32 window gap differs from the C++ checkpoint"
        )

    le1 = diagnostics["checkpoint_le1"][checkpoint]
    le2 = diagnostics["checkpoint_le2"][checkpoint]
    for name, values, expected in [
        ("stretch_u", stretch, le1),
        ("area_increment", area, le1 + le2),
    ]:
        # Each saved step is rounded to float32. Bound the error of its mean.
        rounding = 0.5 * np.spacing(np.abs(values)).mean(dtype=np.float64)
        actual = values.mean(dtype=np.float64)
        assert abs(actual - expected) <= rounding, (name, actual, expected, rounding)
