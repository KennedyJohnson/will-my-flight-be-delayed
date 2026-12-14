"""Monotone probability calibration, fitted on the temporal holdout and applied after the sigmoid.

The trees rank flights well but their probabilities are off: on the validation months, flights the
model puts at 15-65% are delayed 4-11 points more often than it says, and the >80% decile is
over-predicted (0.92 -> 0.81). A monotone map fitted on holdout predictions fixes the level and
leaves the ranking alone, so AUC is unchanged while Brier and log loss fall. Measured on the
calibration tables already in the repo (10 bins, so these are lower bounds on the gain):
-0.0023 Brier in-sample, -0.0019 and -0.0050 when the map from one month is applied to the next.

The map is exported to model.json as [[predicted, calibrated], ...] and applied by docs/js/model.js
and by the Python port in scorecard.py, so the site and the live scorecard report the same number.
"""
import numpy as np

MIN_ROWS = 20_000  # a smaller holdout can't support a stable map; leave predictions alone
KNOTS = 200  # quantile bins of holdout predictions
MAX_SHIFT = 0.15  # never move a probability further than this (a thin top or bottom bin can be noisy)

IDENTITY = [[0.0, 0.0], [1.0, 1.0]]


def _pava(mean: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Weighted pool-adjacent-violators: the closest non-decreasing fit to `mean`."""
    blocks = [[float(m), float(w), [i]] for i, (m, w) in enumerate(zip(mean, weight))]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] > blocks[i + 1][0]:
            (m0, w0, i0), (m1, w1, i1) = blocks[i], blocks[i + 1]
            blocks[i:i + 2] = [[(m0 * w0 + m1 * w1) / (w0 + w1), w0 + w1, i0 + i1]]
            i = max(i - 1, 0)
        else:
            i += 1
    out = np.empty(len(mean))
    for m, _, idx in blocks:
        out[idx] = m
    return out


def fit(y, p, knots: int = KNOTS) -> list:
    """Fit the map on holdout predictions. Returns [[predicted, calibrated], ...] with x ascending."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    if len(y) < MIN_ROWS or np.unique(p).size < 2:
        return IDENTITY
    edges = np.unique(np.quantile(p, np.linspace(0, 1, knots + 1)))
    if len(edges) < 3:
        return IDENTITY
    k = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    n = np.bincount(k, minlength=len(edges) - 1).astype(float)
    x = np.bincount(k, weights=p, minlength=len(edges) - 1) / n  # mean prediction per bin
    actual = np.bincount(k, weights=y, minlength=len(edges) - 1) / n
    cal = np.clip(_pava(actual, n), x - MAX_SHIFT, x + MAX_SHIFT)
    cal = np.clip(np.maximum.accumulate(cal), 0.0, 1.0)
    keep = np.r_[True, np.diff(x) > 0]
    return [[round(float(a), 6), round(float(b), 6)] for a, b in zip(x[keep], cal[keep])]


def apply(table, p):
    """Map raw probabilities through the table. Vectorized twin of calibrate() in docs/js/model.js."""
    p = np.asarray(p, dtype=float)
    if not table or len(table) < 2:
        return p.copy()
    shape = p.shape
    p = np.atleast_1d(p)
    x = np.array([a for a, _ in table], dtype=float)
    y = np.array([b for _, b in table], dtype=float)
    out = np.interp(p, x, y)  # inside: linear between knots, above x[-1]: holds y[-1]
    low = p < x[0]
    if low.any() and x[0] > 0:  # below the first knot: scale toward the origin rather than jump to y[0]
        out[low] = y[0] * (p[low] / x[0])
    return np.clip(out, 0.0, 1.0).reshape(shape)
