import os
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from hyperbolicity_ml import data, point


def test_why_not_ph_classes():
    horizon = 10_000
    rows = pl.DataFrame({
        "regime": [0, 1, 2, 2, 2, 2, 2, 2, 3, 4, 2],
        "n_steps": [100, 100, 100] + [horizon] * 8,
        "area_screen": [None, None, None, None, 2, 1, 0, 0, 0, None, 0],
        "beta2_unresolved": [None, None, None, None, True, False, True, None, False, None, False],
    })
    assert rows.select(point.why_not_ph(horizon)).to_series().to_list() == [
        "escaped", "regular", "chaotic, pilot label only", "PH rule failed at H",
        "long area contraction", "area unresolved", "beta2 falling or missing",
        "beta2 falling or missing", "PH", "hyperbolic", None,
    ]


@pytest.mark.parametrize("increments, expected, bounds", [
    ([1, -3, 1, 1, 1, 1, -1, 2], [0, 3, 2, 1, 0, 0, 1, 0], (1, 2)),
    ([-0.25] * 4, [0.25, 0.5, 0.75, 1.0], (0, 4)),
    ([0.25] * 4, [0, 0, 0, 0], None),
    ([1, -1, 1, -1], [0, 1, 0, 1], (1, 2)),
])
def test_drawdown(increments, expected, bounds):
    curve, interval = point.drawdown(np.array(increments, dtype=np.float32))
    np.testing.assert_array_equal(curve, expected)
    assert interval == bounds


def test_chart_statistics_area_values():
    settings = {"area_windows": [2], "sv_gap_product_steps": 30}
    frame = pl.DataFrame({"area_rate_min_final_2": [2., 1., 1.],
        "area_rate_min_prefix_2": [4., 0., -1.],
        "area_nonpos_final_2": [0, 9, 99],
        "area_drawdown_prefix": [1., 2., 3.], "area_drawdown_final": [4., 4., 4.]})
    stats = point.chart_statistics(settings)
    selected = frame.select([stats[name].alias(name) for name in stats if "area" in name or "drawdown" in name or "nonpositive" in name])
    assert selected["kept share of min area rate (L = 2)"].to_list() == [0.5, None, None]
    np.testing.assert_allclose(selected["log10(1 + nonpositive windows) (L = 2)"], [0, 1, 2])
    assert selected["drawdown growth"].to_list() == [3., 2., 1.]


def test_ph_checks_rejects_old_run():
    import json
    settings = {"area_windows": [250, 500, 1000, 2000], "area_rate_window": 500,
                "area_rate_min": 0.001, "area_long_window": 1000,
                "area_keep_ratio": 0.75, "beta2_fall_ratio": 0.8, "sv_gap_product_steps": 30}
    assert point.ph_checks({"ph_checks": json.dumps(settings)}) == settings
    with pytest.raises(ValueError, match="regenerate"):
        point.ph_checks({"ph_checks": json.dumps({"area_margins": [0.1]})})


def test_check_rows_area_thresholds():
    settings = {"area_long_window": 1000, "area_rate_window": 500,
                "area_rate_min": 0.001, "area_keep_ratio": 0.75,
                "beta2_fall_ratio": 0.8, "sv_gap_product_steps": 30}
    row = {"le1": 0.1, "le2": 0.02, "le3": -1., "min_beta2": 0.1,
           "min_beta2_prefix": 0.1, "area_rate_min_prefix_1000": 0.02,
           "area_rate_min_final_1000": 0.015, "area_rate_min_final_500": 0.001,
           "area_nonpos_final_1000": 0, "area_screen": 0, "n_steps": 10000,
           "regime": 3, "beta2_unresolved": False, "sv_gap_min_final": 2.,
           "sv_gap_min_prefix": 3.}
    replay = {**row, "area_nonpos_final_1000": 1, "area_rate_min_final_500": 0.,
              "area_rate_min_final_1000": 0.01, "area_screen": None}
    rows = {name: (threshold, stored, actual) for name, threshold, stored, actual in
            point.check_rows(row, replay, {"le_zero": 0.001, "beta_min": 0.01}, settings)}
    for name in ("Nonpositive windows (L = 1000)", "Min area rate (L = 500)", "Kept share (L = 1000)"):
        assert "pass" in rows[name][1] and "fail" in rows[name][2]
    assert rows["area screen"][1:] == ("clear", "not run")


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
    run = data.run_dir("quad_test")
    if not (run / "config.toml").is_file() or not any((run / "points").glob("part-*.parquet")):
        pytest.skip("quad_test is missing")

    settings = point.ph_checks(data.load_metadata(run))
    pixels = data.load_points(run).filter(pl.col("regime") == data.PSEUDOHYPERBOLIC)
    assert pixels.height, "quad_test has no PH pixel"
    pixel = pixels.row(0, named=True)
    result = point.run_point(run, pixel["i"], pixel["j"], pixel["attempt"], pixel["n_steps"], 1000)
    diagnostics = result.diagnostics.row(0, named=True)
    steps = diagnostics["checkpoint_steps"]
    checkpoint = steps.index(1000)
    area = result.diagnostics["area_increment"][0].to_numpy()
    assert area.shape == (1000,)
    assert area.dtype == np.dtype("float32")
    cumulative = np.r_[0., np.cumsum(area, dtype=np.float64)]
    for length in settings["area_windows"]:
        if length <= 1000:
            rate = np.min(cumulative[length:] - cumulative[:-length]) / length
            assert abs(rate - diagnostics[f"checkpoint_area_rate_min_{length}"][checkpoint]) <= 1e-6
        for area_rate, sv_rate in zip(diagnostics[f"checkpoint_area_rate_min_{length}"],
                                      diagnostics[f"checkpoint_sv_area_rate_min_{length}"], strict=True):
            assert np.isfinite(area_rate) == np.isfinite(sv_rate)
            if np.isfinite(area_rate):
                assert area_rate <= sv_rate + 1e-9
    curve, _ = point.drawdown(area)
    assert abs(curve.max() - diagnostics["checkpoint_area_drawdown"][checkpoint]) <= 1e-4

    stretch = result.diagnostics["stretch_u"][0].to_numpy()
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
