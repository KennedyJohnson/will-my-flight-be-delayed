// Evaluates the exported LightGBM model in the browser.
// Node layout: [feature, threshold, defaultLeft, missingType(0 None,1 Zero,2 NaN), left, right, value]

function goesLeft(node, x) {
  const [, thr, defLeft, missing] = node;
  if (Number.isNaN(x) || x == null) {
    if (missing === 2) return !!defLeft;
    x = 0;
  }
  if (missing === 1 && Math.abs(x) < 1e-35) return !!defLeft;
  return x <= thr;
}

// Monotone map fitted on the holdout (pipeline/calibration.py), as [[predicted, calibrated], ...].
// Below the first knot it scales toward the origin and above the last it holds, so a probability the
// holdout never saw can't jump. Python twin: calibration.apply().
export function calibrate(table, p) {
  const n = table?.length ?? 0;
  if (n < 2) return p;
  const [x0, y0] = table[0];
  const [xn, yn] = table[n - 1];
  if (p <= x0) return x0 > 0 ? Math.min(1, (y0 * p) / x0) : y0;
  if (p >= xn) return yn;
  let lo = 0, hi = n - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (table[mid][0] <= p) lo = mid; else hi = mid;
  }
  const [xa, ya] = table[lo], [xb, yb] = table[hi];
  return ya + ((yb - ya) * (p - xa)) / (xb - xa);
}

export class DelayModel {
  constructor({ features, trees, calibration }) {
    this.features = features;
    this.trees = trees;
    this.calibration = calibration;
  }

  // Returns probability plus per-feature contributions (path attribution in log-odds space).
  predict(row) {
    const x = this.features.map((f) => (row[f] == null ? NaN : row[f]));
    const contrib = new Float64Array(x.length);
    let score = 0;
    for (const nodes of this.trees) {
      let i = 0;
      while (nodes[i][0] !== -1) {
        const n = nodes[i];
        const next = goesLeft(n, x[n[0]]) ? n[4] : n[5];
        contrib[n[0]] += nodes[next][6] - n[6];
        i = next;
      }
      score += nodes[i][6];
    }
    const p = calibrate(this.calibration, 1 / (1 + Math.exp(-score)));
    const contributions = this.features
      .map((f, k) => ({ feature: f, logit: contrib[k] }))
      .filter((c) => Math.abs(c.logit) > 1e-6);
    return { p, contributions };
  }
}
