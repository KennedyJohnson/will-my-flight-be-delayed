// Evaluates the exported LightGBM model in the browser.
//
// The trees arrive either as the compact binary (docs/data/model.bin, packed by
// pipeline/modelbin.py) or as the JSON dump, which is kept as a fallback and read by the Python
// port in pipeline/scorecard.py. Both are turned into the same columns here, so predict() walks
// one code path.
//
// Binary columns (see modelbin.py for the file layout): internal nodes and leaves are numbered
// separately, and a child link is an offset from its parent - positive for an internal node,
// negative for the leaf at ~link.

const MAGIC = 0x574d4642; // "WMFB"
const FORMAT = 2;
const NODE_LEAF = -1; // feature value that marks a leaf in model.json

// Node fields, in the order model.json uses them:
// [feature, threshold, defaultLeft, missingType(0 None,1 Zero,2 NaN), left, right, value]
function goesLeft(thr, flags, x) {
  if (Number.isNaN(x) || x == null) {
    if ((flags & 3) === 2) return !!((flags >> 2) & 1);
    x = 0;
  }
  if ((flags & 3) === 1 && Math.abs(x) < 1e-35) return !!((flags >> 2) & 1);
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
    const nTrees = trees.length;
    let nInternal = 0, nLeaves = 0;
    for (const nodes of trees) {
      for (const node of nodes) (node[0] === NODE_LEAF ? (nLeaves += 1) : (nInternal += 1));
    }
    const roots = new Int32Array(nTrees);
    const feat = new Uint8Array(nInternal), flags = new Uint8Array(nInternal);
    const left = new Int32Array(nInternal), right = new Int32Array(nInternal);
    const thr = new Float64Array(nInternal), ival = new Float64Array(nInternal);
    const val = new Float64Array(nLeaves);
    const atInternal = new Map(), atLeaf = new Map();
    let i = 0, l = 0;
    trees.forEach((nodes, t) => {
      const split = nodes.some((node) => node[0] !== NODE_LEAF);
      roots[t] = split ? i : -(1 + l); // a tree that never split is one leaf, marked by a negative root
      nodes.forEach((node, j) => {
        if (node[0] === NODE_LEAF) { atLeaf.set(`${t}:${j}`, l); val[l++] = node[6]; }
        else atInternal.set(`${t}:${j}`, i++);
      });
    });
    trees.forEach((nodes, t) => {
      nodes.forEach((node, j) => {
        if (node[0] === NODE_LEAF) return;
        const k = atInternal.get(`${t}:${j}`);
        feat[k] = node[0];
        flags[k] = (node[3] & 3) | ((node[2] & 1) << 2);
        thr[k] = node[1];
        ival[k] = node[6];
        for (const [slot, col] of [[4, left], [5, right]]) {
          const c = node[slot];
          col[k] = nodes[c][0] === NODE_LEAF ? -(1 + atLeaf.get(`${t}:${c}`)) : atInternal.get(`${t}:${c}`) - k;
        }
      });
    });
    Object.assign(this, { features, calibration, roots, feat, flags, left, right, thr, ival, val });
  }

  // Reads docs/data/model.bin. Throws on a file it doesn't recognise, so the caller can fall back
  // to model.json rather than predict from garbage.
  static fromBinary(buffer) {
    const view = new DataView(buffer);
    if (view.getUint32(0, false) !== MAGIC) throw new Error("model.bin: not a WMFB file");
    const version = view.getUint32(4, true);
    if (version !== FORMAT) throw new Error(`model.bin: format ${version}, expected ${FORMAT}`);
    const headerLen = view.getUint32(8, true);
    const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 12, headerLen)));
    const { nInternal, nLeaves, ivalScale, valueScale, sections } = header;

    const ivalRaw = header.ivalDtype === "i16"
      ? new Int16Array(buffer, sections.ival, nInternal)
      : new Int32Array(buffer, sections.ival, nInternal);
    const ival = new Float64Array(nInternal);
    for (let i = 0; i < nInternal; i++) ival[i] = ivalRaw[i] / ivalScale;
    for (const [i, v] of header.ivalEscapes ?? []) ival[i] = v;

    const valRaw = new Int32Array(buffer, sections.val, nLeaves);
    const val = new Float64Array(nLeaves);
    for (let i = 0; i < nLeaves; i++) val[i] = valRaw[i] / valueScale;
    for (const [i, v] of header.valueEscapes ?? []) val[i] = v;

    const model = Object.create(DelayModel.prototype);
    Object.assign(model, {
      features: header.features,
      calibration: header.calibration ?? null,
      roots: new Int32Array(buffer, sections.roots, header.nTrees),
      feat: new Uint8Array(buffer, sections.feat, nInternal),
      flags: new Uint8Array(buffer, sections.flags, nInternal),
      left: new Int32Array(buffer, sections.left, nInternal),
      right: new Int32Array(buffer, sections.right, nInternal),
      thr: new Float64Array(buffer, sections.thr, nInternal),
      ival,
      val,
    });
    return model;
  }

  // Returns probability plus per-feature contributions (path attribution in log-odds space).
  predict(row) {
    const x = this.features.map((f) => (row[f] == null ? NaN : row[f]));
    const contrib = new Float64Array(x.length);
    let score = 0;
    for (let t = 0; t < this.roots.length; t++) {
      let i = this.roots[t];
      if (i < 0) { // a tree that never split contributes its single leaf
        score += this.val[~i];
        continue;
      }
      for (;;) {
        const f = this.feat[i];
        const link = goesLeft(this.thr[i], this.flags[i], x[f]) ? this.left[i] : this.right[i];
        if (link > 0) {
          const next = i + link;
          contrib[f] += this.ival[next] - this.ival[i];
          i = next;
        } else {
          const leaf = ~link;
          contrib[f] += this.val[leaf] - this.ival[i];
          score += this.val[leaf];
          break;
        }
      }
    }
    const p = calibrate(this.calibration, 1 / (1 + Math.exp(-score)));
    const contributions = this.features
      .map((f, k) => ({ feature: f, logit: contrib[k] }))
      .filter((c) => Math.abs(c.logit) > 1e-6);
    return { p, contributions };
  }
}
