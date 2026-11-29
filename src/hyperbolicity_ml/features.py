"""Simple features of time-series windows, for baseline classifiers.

A window is one stored piece of an orbit: 4096 consecutive values z_n.
Every function here takes many windows at once, as a 2D array z with one
row per window and one column per time step.

Feature groups (their column names are listed in GROUPS):
- amplitude: where the values lie and how big the oscillations are
- autocorrelation: how similar the series is to itself k steps later
- ordinal: how often each ordering of 4 consecutive values occurs
- return_map: a coarse picture of where the points (z_n, z_n+1) lie

Only amplitude looks at the raw values. The other groups use standardised
windows (mean 0, standard deviation 1), so they describe shape, not size.
"""

import itertools

import numpy as np
import polars as pl

FEATURES_VERSION = 1  # Raise it when a feature changes.

MAX_LAG = 10  # autocorrelation for lags 1 to 10
PATTERN_LENGTH = 4  # ordinal patterns of 4 values: 4! = 24 orderings
GRID = 8  # the return-map histogram has 8 x 8 cells
GRID_LIMIT = 2.5  # and covers -2.5 to 2.5 standard deviations

# All 24 orderings of 4 values, written as ranks: (0, 1, 2, 3), (0, 1, 3, 2), ...
ORDERINGS = list(itertools.permutations(range(PATTERN_LENGTH)))

# Each ordering gets a code: its ranks read as a number in base 4.
# Example: ranks (1, 3, 0, 2) give 1*64 + 3*16 + 0*4 + 2 = 114.
# Codes run from 0 to 255, but only 24 of them are real orderings.
# This table turns a code into the ordering's number 0..23 (-1: impossible).
_CODE_TO_ORDERING = np.full(PATTERN_LENGTH**PATTERN_LENGTH, -1)
for _number, _ranks in enumerate(ORDERINGS):
    _code = sum(
        r * PATTERN_LENGTH ** (PATTERN_LENGTH - 1 - k) for k, r in enumerate(_ranks)
    )
    _CODE_TO_ORDERING[_code] = _number

GROUPS = {
    "amplitude": ["mean", "std", "min", "max"],
    "autocorrelation": [f"ac{k}" for k in range(1, MAX_LAG + 1)],
    "ordinal": [f"op{p:02d}" for p in range(len(ORDERINGS))] + ["perm_entropy"],
    "return_map": [f"rm{c:02d}" for c in range(GRID * GRID)],
}


def standardise(z: np.ndarray) -> np.ndarray:
    """Shift and scale every window to mean 0 and standard deviation 1.

    A constant window (a fixed point) has standard deviation 0. It stays all
    zeros instead of being divided by zero.
    """
    mean = z.mean(axis=1, keepdims=True)  # keepdims: one value per row, as a column
    std = z.std(axis=1, keepdims=True)
    return (z - mean) / np.where(std > 0, std, 1.0)


def amplitude(z: np.ndarray) -> np.ndarray:
    """Mean, standard deviation, minimum and maximum of every window."""
    return np.column_stack(
        [z.mean(axis=1), z.std(axis=1), z.min(axis=1), z.max(axis=1)]
    )


def autocorrelation(zs: np.ndarray, max_lag: int = MAX_LAG) -> np.ndarray:
    """Correlation of every standardised window with itself, k = 1..max_lag steps later.

    zs[:, :-k] drops the last k values and zs[:, k:] drops the first k, so
    multiplying them pairs every z_n with z_n+k. Because zs has mean 0 and
    standard deviation 1, the average of that product is the correlation.
    """
    return np.column_stack(
        [(zs[:, :-k] * zs[:, k:]).mean(axis=1) for k in range(1, max_lag + 1)]
    )


def ordinal_patterns(z: np.ndarray) -> np.ndarray:
    """How often each of the 24 orderings of 4 consecutive values occurs.

    Example: the group (0.3, 0.9, 0.1, 0.5) has ranks (1, 3, 0, 2), because
    0.1 is the smallest (rank 0) and 0.9 the largest (rank 3).
    Returns one row per window with 24 fractions that add up to 1.
    """
    groups = z.shape[1] - PATTERN_LENGTH + 1  # groups of 4 in one window
    # shifted[k] is the series moved by k steps. Column t of shifted[0..3] is
    # the group z_t, z_t+1, z_t+2, z_t+3, so all groups are handled at once.
    shifted = [z[:, k : k + groups] for k in range(PATTERN_LENGTH)]
    code = np.zeros(shifted[0].shape, dtype=np.int64)
    for a in range(PATTERN_LENGTH):
        # The rank of value a is how many of the other values are smaller.
        # Periodic orbits repeat values exactly. On a tie, the earlier value
        # counts as smaller, so every group still gets a proper ordering.
        rank = np.zeros_like(code)
        for b in range(PATTERN_LENGTH):
            if b != a:
                rank += (shifted[b] < shifted[a]) | (
                    (shifted[b] == shifted[a]) & (b < a)
                )
        code += rank * PATTERN_LENGTH ** (PATTERN_LENGTH - 1 - a)  # one base-4 digit
    return _count_per_row(_CODE_TO_ORDERING[code], len(ORDERINGS)) / groups


def permutation_entropy(frequencies: np.ndarray) -> np.ndarray:
    """Entropy of the ordering frequencies, scaled to the range 0..1.

    0 means always the same ordering (for example a fixed point).
    1 means all orderings equally often (white noise).
    """
    p = frequencies
    log_p = np.log(np.where(p > 0, p, 1.0))  # log 1 = 0: unused orderings add nothing
    return -(p * log_p).sum(axis=1) / np.log(p.shape[1])


def return_map(zs: np.ndarray) -> np.ndarray:
    """Coarse 8 x 8 histogram of the points (z_n, z_n+1) of standardised windows.

    The grid covers -2.5 to 2.5 standard deviations in both directions; values
    outside go into the edge cells. Column 8*i + j is the fraction of points
    in cell (i, j), with i for z_n and j for z_n+1.
    """
    # Cell number 0..7 of every value: stretch -2.5..2.5 onto 0..8, round down.
    cell = np.floor((zs + GRID_LIMIT) / (2 * GRID_LIMIT) * GRID).astype(np.int64)
    cell = np.clip(cell, 0, GRID - 1)
    # One number 0..63 for every pair, like the index of a[i][j] in C.
    pair = cell[:, :-1] * GRID + cell[:, 1:]
    return _count_per_row(pair, GRID * GRID) / pair.shape[1]


def _count_per_row(values: np.ndarray, n_values: int) -> np.ndarray:
    """Count how often each integer 0..n_values-1 occurs, separately in every row.

    np.bincount counts integers in one flat array. To get one histogram per
    row, row r is shifted by r * n_values, so every row uses its own range of
    integers. One bincount and a reshape then give all histograms at once.
    """
    rows = values.shape[0]
    shift = np.arange(rows).reshape(rows, 1) * n_values
    counts = np.bincount((values + shift).ravel(), minlength=rows * n_values)
    return counts.reshape(rows, n_values)


def compute(z: np.ndarray, batch: int = 2000) -> pl.DataFrame:
    """All features for the windows in z: one row per window, columns as in GROUPS.

    Windows are processed 2000 at a time to keep memory small. The stored
    series are float32; the arithmetic is done in float64, because sums over
    4096 values lose digits in float32.
    """
    parts = []
    for start in range(0, z.shape[0], batch):
        zb = z[start : start + batch].astype(np.float64)
        zs = standardise(zb)
        ordinal = ordinal_patterns(zb)
        parts.append(
            np.column_stack(
                [
                    amplitude(zb),
                    autocorrelation(zs),
                    ordinal,
                    permutation_entropy(ordinal),
                    return_map(zs),
                ]
            )
        )
    names = [name for group in GROUPS.values() for name in group]
    return pl.DataFrame(np.vstack(parts), schema=names, orient="row")
