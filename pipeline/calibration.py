"""Monotone probability calibration, fitted on the temporal holdout and applied after the sigmoid.

The trees rank flights well but their probabilities are off: on the validation months, flights the
model puts at 15-65% are delayed 4-11 points more often than it says, and the >80% decile is
over-predicted (0.92 -> 0.81). A monotone map fitted on holdout predictions fixes the level and
leaves the ranking alone, so AUC is unchanged while Brier and log loss fall.

Two monotone families are fitted on the holdout and compared by 5-fold cross-validated log loss:
- beta calibration (Kull, Silva Filho & Flach, 2017): logit(q) = a*log(p) - b*log(1-p) + c with
  a, b > 0. It is strictly increasing (no ties, so AUC is preserved exactly), smooth in the tails
  and includes Platt scaling (a = b) and temperature scaling as special cases. The observed
  sigmoid-shaped distortion is exactly what it models.
- isotonic regression via weighted pool-adjacent-violators (PAVA), kept as the fallback when the
  miscalibration is not smooth or beta calibration has no positive-slope fit.

The smoother map wins ties because isotonic's flat stretches create probability ties and can hurt
ranking and log loss (Niculescu-Mizil & Caruana, 2005; Manokhin, 2026).

The selected map is exported to model.json as [[predicted, calibrated], ...] and applied by
docs/js/model.js and by the Python port in scorecard.py, so the site and the live scorecard report
the same number.
"""
import numpy as np

MIN_ROWS = 20_000  # a smaller holdout can't support a stable map; leave predictions alone
KNOTS = 200  # quantile bins (isotonic) / knots (smooth map)
MAX_SHIFT = 0.15  # never move a probability further than this (a thin top or bottom bin can be noisy)
CV_FOLDS = 5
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


def _shift_guard(x, y):
    """Keep a map monotone and within MAX_SHIFT of the input probability."""
    y = np.clip(y, x - MAX_SHIFT, x + MAX_SHIFT)
    return np.clip(np.maximum.accumulate(y), 0.0, 1.0)


def _isotonic(y, p, knots: int = KNOTS):
    """Isotonic map as an Nx2 array of [predicted, calibrated] knots."""
    edges = np.unique(np.quantile(p, np.linspace(0, 1, knots + 1)))
    if len(edges) < 3:
        return None
    k = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    n = np.bincount(k, minlength=len(edges) - 1).astype(float)
    x = np.bincount(k, weights=p, minlength=len(edges) - 1) / n  # mean prediction per bin
    actual = np.bincount(k, weights=y, minlength=len(edges) - 1) / n
    cal = _shift_guard(x, _pava(actual, n))
    keep = np.r_[True, np.diff(x) > 0]
    return np.column_stack([x[keep], cal[keep]])


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


def _beta_fit(y, p):
    """Fit logit(q) = a*log(p) - b*log(1-p) + c by Newton/IRLS. Returns (a, b, c) or None."""
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    X = np.column_stack([np.log(p), -np.log1p(-p), np.ones(len(p))])
    w = np.array([1.0, 1.0, 0.0])
    for _ in range(60):
        z = X @ w
        mu = _sigmoid(z)
        g = X.T @ (mu - y) / len(y)
        W = np.clip(mu * (1.0 - mu), 1e-9, None)
        H = (X * W[:, None]).T @ X / len(y) + 1e-9 * np.eye(3)
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            return None
        nll = np.mean(np.logaddexp(0.0, z) - y * z)
        t = 1.0
        w_new = w
        while t > 1e-8:
            w_new = w - t * step
            z_new = X @ w_new
            if np.mean(np.logaddexp(0.0, z_new) - y * z_new) <= nll:
                break
            t *= 0.5
        w = w_new
        if np.max(np.abs(t * step)) < 1e-8:
            break
    if not np.isfinite(w).all() or w[0] <= 0.0 or w[1] <= 0.0:
        return None  # not monotone increasing; let isotonic handle it
    return w


def _beta_map(w, p):
    p = np.clip(p, 1e-9, 1.0 - 1e-9)
    q = _sigmoid(w[0] * np.log(p) - w[1] * np.log1p(-p) + w[2])
    return np.clip(q, p - MAX_SHIFT, p + MAX_SHIFT)


def _smooth_table(w, p, knots: int = KNOTS) -> list:
    """Sample the smooth map onto quantile knots, including the 0 and 1 endpoints."""
    inside = np.unique(np.quantile(p, np.linspace(0, 1, knots + 1)))
    x = np.r_[0.0, inside[(inside > 0.0) & (inside < 1.0)], 1.0]
    q = _beta_map(w, x)
    q[0], q[-1] = 0.0, 1.0  # both beta slopes are positive: the curve goes through (0, 0) and (1, 1)
    q = np.clip(np.maximum.accumulate(q), 0.0, 1.0)
    return [[round(float(a), 6), round(float(b), 6)] for a, b in zip(x, q)]


def _apply_arr(table, p):
    x = table[:, 0]
    y = table[:, 1]
    out = np.interp(p, x, y)  # inside: linear between knots, above x[-1]: holds y[-1]
    low = p < x[0]
    if low.any() and x[0] > 0:  # below the first knot: scale toward the origin rather than jump to y[0]
        out[low] = y[0] * (p[low] / x[0])
    return np.clip(out, 0.0, 1.0)


def _logloss(y, p):
    p = np.clip(p, 1e-12, 1.0 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def _choose_smooth(y, p, w, folds: int = CV_FOLDS) -> bool:
    """Compare smooth beta calibration against isotonic on held-out calibration folds."""
    if w is None:
        return False
    if len(y) < folds * MIN_ROWS:
        return True
    fold = np.random.default_rng(0).integers(0, folds, len(p))
    iso_ll, beta_ll = [], []
    for k in range(folds):
        m = fold == k
        tr = ~m
        table = _isotonic(y[tr], p[tr])
        if table is None or len(table) < 2:
            return True
        iso_ll.append(_logloss(y[m], _apply_arr(table, p[m])))
        wk = _beta_fit(y[tr], p[tr])
        if wk is None:
            return False
        beta_ll.append(_logloss(y[m], _beta_map(wk, p[m])))
    return float(np.mean(beta_ll)) <= float(np.mean(iso_ll))


def fit(y, p, knots: int = KNOTS) -> list:
    """Fit the map on holdout predictions. Returns [[predicted, calibrated], ...] with x ascending."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    ok = np.isfinite(y) & np.isfinite(p)
    y, p = y[ok], p[ok]
    if len(y) < MIN_ROWS or np.unique(y).size < 2 or np.unique(p).size < 2:
        return IDENTITY
    iso = _isotonic(y, p, knots)
    if iso is None or len(iso) < 2:
        return IDENTITY
    w = _beta_fit(y, p)
    # Both candidates are fitted on all holdout rows; CV only decides which family to ship.
    if _choose_smooth(y, p, w):
        table = _smooth_table(w, p, knots)
    else:
        table = [[round(float(a), 6), round(float(b), 6)] for a, b in iso]
    return table if len(table) >= 2 else IDENTITY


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
