import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import polars as pl
    import matplotlib.pyplot as plt

    from hyperbolicity_ml import data

    return data, pl


@app.cell
def _(data):
    run = "quad_1e7"
    config = data.load_config(run)
    points = data.load_points(run)
    return (points,)


@app.cell
def _(data, pl, points):
    chaos_points = points.filter(pl.col("regime").is_in([data.CHAOTIC, data.PSEUDOHYPERBOLIC]))
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
