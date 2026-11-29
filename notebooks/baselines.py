import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    # marimo turns every cell into a function. The names a cell returns can be used by
    # other cells; names starting with _ stay private to their cell.
    import marimo as mo
    import numpy as np
    import polars as pl
    import matplotlib.pyplot as plt

    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold, cross_validate
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.base import clone
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score

    from hyperbolicity_ml import data
    from hyperbolicity_ml import features

    return (
        GroupKFold,
        HistGradientBoostingClassifier,
        LogisticRegression,
        StandardScaler,
        balanced_accuracy_score,
        clone,
        cross_validate,
        data,
        features,
        make_pipeline,
        mo,
        np,
        pl,
        plt,
        roc_auc_score,
    )


@app.cell
def _(data):
    # The run, its config (a dict) and its points table: one row per orbit,
    # with the regime label, the Lyapunov exponents and the minimal angles.
    run = "charts/quad_b07"
    config = data.load_config(run)
    points = data.load_points(run)
    return config, points, run


@app.cell
def _(data, pl, points):
    # Keep only the two classes we want to tell apart: chaotic (2) and pseudohyperbolic (3).
    chaos_points = points.filter(
        pl.col("regime").is_in([data.CHAOTIC, data.PSEUDOHYPERBOLIC])
    )
    return (chaos_points,)


@app.cell
def _(chaos_points, data, np, pl, plt):
    # Histogram of LE1 for each class.
    # 100 bins from 0 to the 99.9% quantile of LE1. The top 0.1% are rare large values;
    # with them the axis would stretch and the rest would be squeezed into a few bins.
    _bins = np.linspace(0, chaos_points["le1"].quantile(0.999), 100)
    fig_le, ax_le = plt.subplots(figsize=(6, 3.5))
    for _r, _name in (
        (data.CHAOTIC, "chaotic"),
        (data.PSEUDOHYPERBOLIC, "pseudohyperbolic"),
    ):
        _le1 = chaos_points.filter(pl.col("regime") == _r)["le1"].to_numpy()
        # density=True scales each histogram to area 1, so classes of different size compare.
        # histtype="step" draws only the outline, so one histogram doesn't hide the other.
        ax_le.hist(_le1, bins=_bins, density=True, histtype="step", lw=1.5, label=_name)
    ax_le.set_xlabel("LE1")
    ax_le.set_ylabel("density")
    ax_le.legend()
    fig_le
    return


@app.cell
def _(chaos_points, pl):
    # LE1 quantiles per class. Example: q25 = 0.0099 means 25% of the orbits have LE1 below 0.0099.
    # group_by("regime").agg(...) gives one row per class. The list inside builds five
    # expressions, one per quantile, named q10, q25, q50, q75, q90. It is the same as writing
    #   pl.col("le1").quantile(0.1).alias("q10"), pl.col("le1").quantile(0.25).alias("q25"), ...
    # group_by returns the classes in random order; sort puts 2 above 3.
    chaos_points.group_by("regime").agg(
        [
            pl.col("le1").quantile(q).alias(f"q{int(100 * q)}")
            for q in (0.1, 0.25, 0.5, 0.75, 0.9)
        ]
    ).sort("regime")
    return


@app.cell
def _(chaos_points, config, data):
    SEED = 1  # seed for every random choice below: the same seed picks the same orbits every time
    N_PER_CLASS = 20_000  # orbits per class in each sample
    BLOCK = 50  # the chart is cut into 50 x 50 pixel squares ("blocks") for the train/test split
    # Add a "block" column: the number of the square each pixel lies in.
    labelled = chaos_points.with_columns(data.block_id(config, BLOCK))
    return N_PER_CLASS, SEED, labelled


@app.cell
def _(N_PER_CLASS, SEED, labelled, pl):
    # Random sample: 20000 random orbits of each class.
    # How the line works, inside each class separately (that is what .over("regime") does):
    #   pl.int_range(pl.len())   numbers the rows 0, 1, ..., n - 1
    #   .shuffle(seed=SEED)      mixes these numbers randomly
    #   < N_PER_CLASS            keeps the rows whose number is below 20000: 20000 random rows
    sample_random = labelled.filter(
        pl.int_range(pl.len()).shuffle(seed=SEED).over("regime") < N_PER_CLASS
    )
    return (sample_random,)


@app.cell
def _(N_PER_CLASS, SEED, labelled, pl):
    # LE1-matched sample: PH and chaotic orbits with the same LE1 histogram, so LE1 can't
    # help a classifier. LE1 is cut into slices ("bins") 0.001 wide, and each bin keeps the
    # same number of orbits of both classes: as many as the rarer class has there.
    #
    # .over(group) computes something inside each group and writes the answer onto every row
    # of that group. (group_by would shrink each group to one row instead.)
    #
    # Example, one row per (bin, class):
    #   bin 15, chaotic: _n = 3, _k = 2, _n_pair = 3  -> keep all 3
    #   bin 15, PH:      _n = 5, _k = 2, _n_pair = 3  -> keep 3 random out of 5
    #   bin 40, chaotic: _n = 7, _k = 1               -> keep none, this bin has no PH
    sample_matched = (
        labelled
        # Bin number: LE1 = 0.0156 -> bin 15.
        .with_columns((pl.col("le1") / 0.001).floor().cast(pl.Int32).alias("le1_bin"))
        # Two counts, written on every row:
        #   _n: how many orbits of this row's class are in its bin
        #   _k: how many classes are in its bin (1 or 2)
        .with_columns(
            pl.len().over("le1_bin", "regime").alias("_n"),
            pl.col("regime").n_unique().over("le1_bin").alias("_k"),
        )
        # _n_pair: the count of the rarer class in the bin = how many of each class to keep there.
        .with_columns(pl.col("_n").min().over("le1_bin").alias("_n_pair"))
        # Drop bins with one class only; in the others keep _n_pair random orbits of each class
        # (the same random-numbering trick as in the random sample, now per bin and class).
        .filter(
            (pl.col("_k") == 2)
            & (
                pl.int_range(pl.len()).shuffle(seed=SEED).over("le1_bin", "regime")
                < pl.col("_n_pair")
            )
        )
        # Both classes now have identical LE1 histograms. Take 20000 random orbits of each.
        .filter(pl.int_range(pl.len()).shuffle(seed=SEED).over("regime") < N_PER_CLASS)
        # Remove the helper columns.
        .drop("_n", "_k", "_n_pair")
    )
    return (sample_matched,)


@app.cell
def _(mo, pl, sample_border, sample_matched, sample_random):
    # One table per sample, one row per class: number of orbits ("len"), number of different
    # blocks they come from, and the 10%, 50% and 90% quantiles of LE1.
    def _summary(sample):
        return (
            sample.group_by("regime")
            .agg(
                pl.len(),
                pl.col("block").n_unique().alias("blocks"),
                pl.col("le1").quantile(0.1).alias("q10"),
                pl.col("le1").quantile(0.5).alias("q50"),
                pl.col("le1").quantile(0.9).alias("q90"),
            )
            .sort("regime")
        )

    # mo.vstack shows the items one under another.
    mo.vstack(
        [
            mo.md("**Random sample**"),
            _summary(sample_random),
            mo.md("**LE1-matched sample**"),
            _summary(sample_matched),
            mo.md("**Position-matched sample**"),
            _summary(sample_border),
        ]
    )
    return


@app.cell
def _(
    data,
    features,
    mo,
    pl,
    run,
    sample_matched,
    sample_random,
):
    # Cache one feature row for each orbit in either sample.
    _keys = pl.concat(
        [sample_random.select(data.KEYS), sample_matched.select(data.KEYS)]
    ).unique()
    _key = data.feature_cache_key(data.load_metadata(run), _keys, features.FEATURES_VERSION)
    _path = data.data_root() / "derived" / f"{run}_features_{_key}.parquet"
    if _path.exists():
        feature_table = pl.read_parquet(_path)
    else:
        _windows = data.load_windows(run, _keys)  # one row per orbit, with its z series
        _ids = _windows.select(data.KEYS)  # 3 columns: i, j, attempt
        mo.stop(
            _ids.height != _keys.height or _ids.n_unique() != _keys.height,
            mo.md(
                f"Expected one window for each of {_keys.height} training orbits. "
                f"Found {_ids.height} rows."
            ),
        )
        _values = features.compute(
            data.series_array(_windows)
        )  # 103 columns, same row order
        # Glue them side by side: row k of _ids and row k of _values belong to the same orbit.
        feature_table = pl.concat([_ids, _values], how="horizontal")
        _path.parent.mkdir(parents=True, exist_ok=True)
        feature_table.write_parquet(_path)
    feature_table.shape  # (rows, columns)
    return (feature_table,)


@app.cell
def _(data, feature_table, mo, sample_matched, sample_random):
    # Each sampled orbit must get one feature row.
    random_set = sample_random.join(feature_table, on=data.KEYS)
    matched_set = sample_matched.join(feature_table, on=data.KEYS)
    for _name, _sample, _joined in (
        ("random", sample_random, random_set),
        ("LE1-matched", sample_matched, matched_set),
    ):
        mo.stop(
            _joined.height != _sample.height
            or _joined.n_unique(subset=data.KEYS) != _sample.height,
            mo.md(
                f"Expected one row per orbit in the {_name} sample ({_sample.height} rows). "
                f"The feature join returned {_joined.height} rows."
            ),
        )
    random_set.height, matched_set.height
    return matched_set, random_set


@app.cell
def _(matched_set, mo, pl, random_set):
    # Median of a few features per class, in both samples. pl.col(list).median() takes the
    # median of each listed column. A feature that differs between the classes in the random
    # sample but not in the matched one was only telling us LE1 (std is like that).
    _cols = ["mean", "std", "ac1", "ac2", "perm_entropy"]
    mo.vstack(
        [
            mo.md("**Random sample**"),
            random_set.group_by("regime").agg(pl.col(_cols).median()).sort("regime"),
            mo.md("**LE1-matched sample**"),
            matched_set.group_by("regime").agg(pl.col(_cols).median()).sort("regime"),
        ]
    )
    return


@app.cell
def _(
    HistGradientBoostingClassifier,
    LogisticRegression,
    SEED,
    StandardScaler,
    features,
    make_pipeline,
):
    # All 103 series features in one list.
    _series = []
    for _cols in features.GROUPS.values():
        _series += _cols

    # What each classifier may look at: a name and a list of feature columns.
    feature_sets = {
        # From the generator, not from the series. These are reference points, not real competitors.
        "LE1 (oracle)": ["le1"],
        "LE1, LE2, LE3 (oracle)": ["le1", "le2", "le3"],
        # From the series: each group alone (** copies the four entries of GROUPS in here), then all together.
        **features.GROUPS,
        "all series features": _series,
        "M1, M2 (oracle)": ["M1", "M2"],   # the parameters themselves: tests "where on the chart"
        # Everything except amplitude: these features don't depend on the scale of z.
        "scale-free (no amplitude)": features.GROUPS["autocorrelation"]
        + features.GROUPS["ordinal"]
        + features.GROUPS["return_map"],
    }

    # The two classifiers.
    models = {
        # Logistic regression: separates the classes with a straight cut through the features.
        # StandardScaler first rescales every feature to mean 0, std 1, so big-valued ones don't dominate.
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        # Boosting: many small decision trees, each fixing the mistakes of the ones before.
        # It can learn curved boundaries.
        "boosting": HistGradientBoostingClassifier(random_state=SEED),
    }
    return feature_sets, models


@app.cell
def _(
    GroupKFold,
    border_set,
    cross_validate,
    data,
    feature_sets,
    matched_set,
    models,
    pl,
    random_set,
):
    _rows = []
    for _sample, _table in (("random", random_set), ("LE1-matched", matched_set), ("position-matched", border_set)):
        _y = (_table["regime"] == data.PSEUDOHYPERBOLIC).to_numpy()  # the answer per orbit: True = PH
        _groups = _table["block"].to_numpy()  # the block of each orbit
        for _features, _cols in feature_sets.items():
            _X = _table.select(_cols).to_numpy()  # the features, one row per orbit
            for _model, _estimator in models.items():
                # Cross-validation: the blocks are dealt into 5 groups. Train on 4 groups, test on
                # the 5th, five times over. Every orbit is tested once, by a model that never saw its block.
                # (cross_validate trains copies; the models in the dict stay untrained.)
                _cv = cross_validate(
                    _estimator, _X, _y, groups=_groups, cv=GroupKFold(n_splits=5),
                    scoring=["balanced_accuracy", "roc_auc"],
                )
                _rows.append({
                    "sample": _sample,
                    "features": _features,
                    "model": _model,
                    # Average of "share of PH called PH" and "share of chaotic called chaotic".
                    # 0.5 = coin flip, 1 = perfect.
                    "balanced_accuracy": _cv["test_balanced_accuracy"].mean(),
                    # How much the score changes between the 5 tests.
                    "spread": _cv["test_balanced_accuracy"].std(),
                    # Chance that a random PH orbit gets a higher PH score than a random chaotic one.
                    # 0.5 = coin flip, 1 = perfect.
                    "roc_auc": _cv["test_roc_auc"].mean(),
                })
    results = pl.DataFrame(_rows)
    results
    return


@app.cell
def _(config, data, labelled, pl):
    # How big a position-matched sample would be, for squares of 5, 10 and 20 pixels.
    # For each square: count the orbits of each class; keep squares with both classes;
    # the rarer class's count is how many of each class that square can give.
    _rows = []
    for _size in (5, 10, 20):
        _counts = (
            labelled.with_columns(data.block_id(config, _size).alias("cell"))
            .group_by("cell", "regime").len()  # orbits per (square, class), in a column "len"
            .group_by("cell").agg(
                pl.col("len").min().alias("pair"),  # the rarer class's count
                pl.len().alias("classes"),  # how many classes the square has (1 or 2)
            )
            .filter(pl.col("classes") == 2)
        )
        _rows.append({
            "square": _size,
            "squares with both": _counts.height,
            "orbits per class": _counts["pair"].sum(),
        })
    pl.DataFrame(_rows)
    return


@app.cell
def _(SEED, config, data, labelled, pl):
    SQUARE = 10  # side of the matching squares, in pixels

    # Position-matched sample: the same trick as sample_matched, but the bins are small squares
    # of the chart instead of LE1 slices. Each square keeps equal numbers of PH and chaotic
    # orbits (as many as the rarer class has there); squares with one class only are dropped.
    # What remains is the strip along the border of the PH band. No 20000 cap: we take all of it.
    sample_border = (
        labelled
        .with_columns(data.block_id(config, SQUARE).alias("cell"))  # square number of each pixel
        .with_columns(
            pl.len().over("cell", "regime").alias("_n"),  # orbits of this class in this square
            pl.col("regime").n_unique().over("cell").alias("_k"),  # classes in this square (1 or 2)
        )
        .with_columns(pl.col("_n").min().over("cell").alias("_n_pair"))  # the rarer class's count
        .filter(
            (pl.col("_k") == 2)
            & (pl.int_range(pl.len()).shuffle(seed=SEED).over("cell", "regime") < pl.col("_n_pair"))
        )
        .drop("_n", "_k", "_n_pair")
    )
    return SQUARE, sample_border


@app.cell
def _(data, features, mo, pl, run, sample_border):
    _keys = sample_border.select(data.KEYS)
    _key = data.feature_cache_key(data.load_metadata(run), _keys, features.FEATURES_VERSION)
    _path = data.data_root() / "derived" / f"{run}_features_border_{_key}.parquet"
    _cached = _path.exists()
    if _cached:
        border_features = pl.read_parquet(_path)
    else:
        _windows = data.load_windows(run, _keys)
        _ids = _windows.select(data.KEYS)  # i, j, attempt
        _values = features.compute(data.series_array(_windows))  # 103 columns, same row order
        border_features = pl.concat([_ids, _values], how="horizontal")
    # Attach the features to the sample.
    border_set = sample_border.join(border_features, on=data.KEYS)
    mo.stop(
        border_set.height != sample_border.height
        or border_set.n_unique(subset=data.KEYS) != sample_border.height,
        mo.md(
            f"Expected one row per orbit in the border sample ({sample_border.height} rows). "
            f"The feature join returned {border_set.height} rows."
        ),
    )
    if not _cached:
        _path.parent.mkdir(parents=True, exist_ok=True)
        border_features.write_parquet(_path)
    border_set.height
    return (border_set,)


@app.cell
def _(data, features, mo, np, pl):
    # Test set: every chaotic and PH orbit of the twins run.
    test_run = "charts/cubic_b07"
    test_points = data.load_points(test_run).filter(
        pl.col("regime").is_in([data.CHAOTIC, data.PSEUDOHYPERBOLIC])
    )

    # Features of each window twice: for z as it is, and mirrored (-z). Cached in their own file.
    _keys = test_points.select(data.KEYS)
    _key = data.feature_cache_key(data.load_metadata(test_run), _keys, features.FEATURES_VERSION)
    _path = data.data_root() / "derived" / f"{test_run}_features_twins_{_key}.parquet"
    _cached = _path.exists()
    if _cached:
        test_features = pl.read_parquet(_path)
    else:
        _windows = data.load_windows(test_run, _keys)
        _z = data.series_array(_windows)
        # z_mean: the mean of the original window; its sign says which mirror half the orbit is on.
        _ids = _windows.select(data.KEYS).with_columns(pl.Series("z_mean", _z.mean(axis=1, dtype=np.float64)))
        test_features = pl.concat([
            pl.concat([_ids.with_columns(pl.lit(False).alias("flipped")), features.compute(_z)], how="horizontal"),
            pl.concat([_ids.with_columns(pl.lit(True).alias("flipped")), features.compute(-_z)], how="horizontal"),
        ])
    # Two rows per orbit: flipped = False and flipped = True.
    test_set = test_points.join(test_features, on=data.KEYS)
    _expected = 2 * test_points.height
    mo.stop(
        test_set.height != _expected
        or test_set.schema["flipped"] != pl.Boolean
        or test_set["flipped"].null_count() > 0
        or test_set.n_unique(subset=[*data.KEYS, "flipped"]) != _expected,
        mo.md(
            f"Expected a flipped and an unflipped row for each twins orbit ({_expected} rows). "
            f"The feature join returned {test_set.height} rows."
        ),
    )
    if not _cached:
        _path.parent.mkdir(parents=True, exist_ok=True)
        test_features.write_parquet(_path)

    # How many orbits of each class sit on each mirror half.
    test_set.filter(~pl.col("flipped")).group_by(
        "regime", (pl.col("z_mean") > 0).alias("mean_positive")
    ).len().sort("regime", "mean_positive")
    return (test_set,)


@app.cell
def _(
    balanced_accuracy_score,
    border_set,
    clone,
    data,
    feature_sets,
    mo,
    models,
    pl,
    random_set,
    roc_auc_score,
    test_set,
):
    # The three ways of showing the twins windows: which of the two rows of each orbit to use.
    _test_variants = {
        "as is": ~pl.col("flipped"),
        "aligned": pl.col("flipped") == (pl.col("z_mean") < 0),  # flip the windows with a negative mean
        "anti-aligned": pl.col("flipped") == (pl.col("z_mean") > 0),  # flip the windows with a positive mean
    }
    # Only feature sets that exist for both maps (the twins have A, C instead of M1, M2).
    _feature_names = ["LE1 (oracle)", "autocorrelation", "ordinal", "return_map",
                      "scale-free (no amplitude)", "all series features"]
    _rows = []
    for _train_name, _train in (("random", random_set), ("position-matched", border_set)):
        _y_train = (_train["regime"] == data.PSEUDOHYPERBOLIC).to_numpy()
        for _features in _feature_names:
            _cols = feature_sets[_features]
            for _model, _estimator in models.items():
                # clone: a fresh, untrained copy of the model. fit: train it on the whole quad sample.
                _fitted = clone(_estimator).fit(_train.select(_cols).to_numpy(), _y_train)
                for _variant, _condition in _test_variants.items():
                    _test = test_set.filter(_condition)  # one row per twins orbit
                    _y = (_test["regime"] == data.PSEUDOHYPERBOLIC).to_numpy()
                    _p = _fitted.predict_proba(_test.select(_cols).to_numpy())[:, 1]  # PH probability
                    _rows.append({
                        "train": _train_name, "features": _features, "model": _model, "twins": _variant,
                        "balanced_accuracy": balanced_accuracy_score(_y, _p > 0.5),
                        "roc_auc": roc_auc_score(_y, _p),
                    })
    transfer = pl.DataFrame(_rows)

    # Top: balanced accuracy only, one column per variant, easy to read. Below: the full table.
    mo.vstack([
        transfer.pivot(on="twins", index=["train", "features", "model"], values="balanced_accuracy"),
        transfer,
    ])
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
