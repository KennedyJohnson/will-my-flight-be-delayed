"""Checks for the calibration layer and for the browser/Python agreement on model.json.

Run: .venv/bin/python pipeline/test_calibration.py   (stdlib + numpy; the last check needs node, else skips)
"""
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

import calibration as C
import modelbin
from scorecard import TreeModel

ROOT = Path(__file__).resolve().parent.parent
rng = np.random.default_rng(0)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def brier(y, p):
    return float(np.mean((y - p) ** 2))


def synthetic(n=400_000, a=1.6, b=0.7):
    """Model-like probabilities whose outcome is steeper and higher: what the repo's tables show."""
    p = sigmoid(rng.normal(-1.3, 0.9, n))
    y = (rng.random(n) < sigmoid(a * np.log(p / (1 - p)) + b)).astype(float)
    return y, p


def test_fixes_level_without_touching_ranking():
    y, p = synthetic()
    table = C.fit(y, p)
    q = C.apply(table, p)
    assert q.shape == p.shape
    assert brier(y, q) < brier(y, p) - 0.005, (brier(y, p), brier(y, q))
    # monotone: the ranking (and therefore AUC) is unchanged apart from ties on flat stretches
    assert abs(roc_auc_score(y, q) - roc_auc_score(y, p)) < 1e-3
    knots = [a for a, _ in table]
    vals = [v for _, v in table]
    assert knots == sorted(knots) and vals == sorted(vals)
    assert abs(np.mean(q) - np.mean(y)) < 0.01, (np.mean(q), np.mean(y))  # level is right
    assert all(abs(v - a) <= C.MAX_SHIFT + 1e-6 for a, v in table)


def test_well_calibrated_data_is_left_alone():
    p = sigmoid(rng.normal(-1.3, 0.9, 400_000))
    y = (rng.random(len(p)) < p).astype(float)
    table = C.fit(y, p)
    q = C.apply(table, p)
    assert abs(brier(y, q) - brier(y, p)) < 0.001, (brier(y, p), brier(y, q))
    assert all(abs(v - a) <= C.MAX_SHIFT + 1e-6 for a, v in table)


def test_smooth_calibration_handles_asymmetric_distortion():
    """Beta calibration fits both slopes; Platt scaling cannot correct an asymmetric shift."""
    local = np.random.default_rng(7)
    p = sigmoid(local.normal(-1.3, 0.9, 250_000))
    true = sigmoid(1.5 * np.log(p) - 0.4 * np.log(1 - p) + 0.7)
    y = (local.random(len(p)) < true).astype(float)
    table = C.fit(y, p)
    q = C.apply(table, p)
    assert brier(y, q) < brier(y, p) - 0.0005, (brier(y, p), brier(y, q))
    assert abs(roc_auc_score(y, q) - roc_auc_score(y, p)) < 1e-4
    assert abs(np.mean(q) - np.mean(y)) < 0.005, (np.mean(q), np.mean(y))
    knots = [a for a, _ in table]
    vals = [v for _, v in table]
    assert knots == sorted(knots) and vals == sorted(vals)
    assert all(abs(v - a) <= C.MAX_SHIFT + 1e-6 for a, v in table)


def test_non_smooth_distortion_keeps_isotonic_gain():
    """A dip/step distortion that a sigmoid cannot fit falls back to isotonic and still improves."""
    local = np.random.default_rng(11)
    p = sigmoid(local.normal(-1.3, 0.9, 250_000))
    true = sigmoid(1.2 * np.log(p / (1 - p)) + 0.4 + 0.3 * np.tanh(8 * (p - 0.35)))
    y = (local.random(len(p)) < true).astype(float)
    table = C.fit(y, p)
    q = C.apply(table, p)
    assert brier(y, q) < brier(y, p) - 0.002, (brier(y, p), brier(y, q))
    assert abs(roc_auc_score(y, q) - roc_auc_score(y, p)) < 1e-3
    knots = [a for a, _ in table]
    vals = [v for _, v in table]
    assert knots == sorted(knots) and vals == sorted(vals)
    assert all(abs(v - a) <= C.MAX_SHIFT + 1e-6 for a, v in table)


def test_small_holdout_is_identity():
    y, p = synthetic(n=1000)
    assert C.fit(y, p) == C.IDENTITY
    probe = np.array([0.0, 0.01, 0.3, 0.9, 1.0])
    assert np.allclose(C.apply(C.IDENTITY, probe), probe)
    assert np.allclose(C.apply(None, probe), probe)


def test_endpoints():
    table = [[0.10, 0.14], [0.50, 0.60], [0.90, 0.75]]
    assert C.apply(table, 0.0) == 0.0
    assert C.apply(table, 0.05) < 0.14  # below the first knot: scales toward the origin
    assert C.apply(table, 0.99) == 0.75  # above the last: holds instead of jumping
    assert abs(C.apply(table, 0.30) - 0.37) < 1e-12  # linear between knots


def test_json_round_trip():
    y, p = synthetic(n=60_000)
    table = C.fit(y, p)
    assert np.allclose(C.apply(json.loads(json.dumps(table)), p), C.apply(table, p))


# ---- binary model (docs/data/model.bin): same trees, same predictions, fewer bytes ----
def test_modelbin_round_trip():
    dump = tree_dump()
    back = modelbin.decode(modelbin.encode(dump))
    assert back["features"] == dump["features"]
    assert back["calibration"] == dump["calibration"]
    for original, packed in zip(dump["trees"], back["trees"]):
        assert len(original) == len(packed)
        for a, b in zip(original, packed):
            if a[0] == -1:
                assert a == b  # leaf values have to survive exactly
            else:
                assert a[:6] == b[:6]
                assert abs(a[6] - b[6]) <= 5e-4  # internal values are display-only, 3 decimals


def test_modelbin_rejects_non_preorder_tree():
    bad = {"features": ["a"], "trees": [[[0, 1.0, 1, 0, 2, 1, 0.0], [-1, 0, 0, 0, 0, 0, 0.0], [-1, 0, 0, 0, 0, 0, 0.0]]]}
    try:
        modelbin.encode(bad)
    except ValueError:
        return
    raise AssertionError("encode() accepted a tree whose left child isn't the next node")


def test_published_model_sizes():
    """The binary has to stay a clear win over the JSON it replaces."""
    published = ROOT / "docs" / "data" / "model.json"
    if not published.exists():
        print("  skipped published model check: no docs/data/model.json")
        return
    binary = published.with_suffix(".bin")
    model = json.loads(published.read_text())
    assert binary.exists(), "docs/data/model.bin is missing: run pipeline/export.py"
    packed = modelbin.decode(binary.read_bytes())
    assert packed["features"] == model["features"]
    assert len(packed["trees"]) == len(model["trees"])
    assert binary.stat().st_size < published.stat().st_size / 2, (binary.stat().st_size, published.stat().st_size)
    assert packed["calibration"] == model.get("calibration")


# ---- browser port parity: same trees, same calibration, same probabilities ----
def tree_dump(with_calibration=True):
    leaf = lambda v: [-1, 0, 0, 0, 0, 0, v]  # noqa: E731
    # preorder: a node's left child is the next one, so the binary format can drop the left pointer
    t1 = [[0, 0.5, 1, 2, 1, 4, 0.1], [1, 0.3, 0, 0, 2, 3, -0.2], leaf(0.4), leaf(0.05), leaf(-0.3)]
    t2 = [[1, 0.0, 0, 1, 1, 2, 0.0], leaf(0.2), leaf(-0.15)]  # missing-value split (missing type: zero)
    t3 = [leaf(0.25)]  # a tree that never split
    dump = {"features": ["a", "b"], "trees": [t1, t2, t3]}
    if with_calibration:
        dump["calibration"] = [[0.05, 0.06], [0.2, 0.24], [0.5, 0.58], [0.85, 0.78]]
    return dump


def test_browser_matches_python():
    node = shutil.which("node")
    if not node:
        print("  skipped browser parity: no node")
        return
    rows = [{f: (None if rng.random() < 0.15 else float(rng.normal(0.5, 0.4))) for f in ("a", "b")}
            for _ in range(200)]
    rows += [{"a": 0.0, "b": 0.0}, {"a": 3.0, "b": -3.0}, {"a": None, "b": None}]
    for with_cal in (True, False):
        dump = tree_dump(with_cal)
        X = np.array([[np.nan if row[f] is None else row[f] for f in dump["features"]] for row in rows])
        py = TreeModel(dump).predict(X)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            shutil.copy(ROOT / "docs/js/model.js", tmp / "model.mjs")
            (tmp / "run.mjs").write_text(
                "import { DelayModel } from './model.mjs';\n"
                "import { readFileSync } from 'node:fs';\n"
                "const spec = JSON.parse(readFileSync(new URL('./in.json', import.meta.url), 'utf8'));\n"
                "const m = new DelayModel(spec.dump);\n"
                "console.log(JSON.stringify(spec.rows.map((r) => m.predict(r).p)));\n")
            (tmp / "in.json").write_text(json.dumps({"dump": dump, "rows": rows}))
            out = subprocess.run([node, "run.mjs"], cwd=tmp, check=True, capture_output=True, text=True)
        js = np.array(json.loads(out.stdout))
        assert np.max(np.abs(js - py)) < 1e-9, np.max(np.abs(js - py))
        if with_cal:  # the calibration actually changed the probabilities
            assert not np.allclose(py, TreeModel({**dump, "calibration": None}).predict(X))


def test_binary_model_matches_json():
    """model.bin has to predict exactly what model.json does, on the real published trees."""
    node = shutil.which("node")
    published = ROOT / "docs" / "data" / "model.json"
    binary = published.with_suffix(".bin")
    if not node or not published.exists() or not binary.exists():
        print("  skipped binary parity: no node or no published model")
        return
    dump = json.loads(published.read_text())
    rows = [{f: (None if rng.random() < 0.1 else float(rng.standard_normal() * 40)) for f in dump["features"]}
            for _ in range(150)]
    rows += [{f: None for f in dump["features"]}, {f: 0.0 for f in dump["features"]}]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        shutil.copy(ROOT / "docs/js/model.js", tmp / "model.mjs")
        shutil.copy(published, tmp / "model.json")
        shutil.copy(binary, tmp / "model.bin")
        (tmp / "run.mjs").write_text(
            "import { DelayModel } from './model.mjs';\n"
            "import { readFileSync } from 'node:fs';\n"
            "const rows = JSON.parse(readFileSync(new URL('./rows.json', import.meta.url), 'utf8'));\n"
            "const json = new DelayModel(JSON.parse(readFileSync(new URL('./model.json', import.meta.url), 'utf8')));\n"
            "const bin = DelayModel.fromBinary(readFileSync(new URL('./model.bin', import.meta.url)).buffer);\n"
            "const walk = new Float64Array(json.features.length);\n"
            "const bars = (x) => { walk.fill(0); for (const c of x.contributions) walk[json.features.indexOf(c.feature)] = c.logit; return [...walk]; };\n"
            "const a = rows.map((r) => json.predict(r));\n"
            "const b = rows.map((r) => bin.predict(r));\n"
            "console.log(JSON.stringify({ p: a.map((x) => x.p), bp: b.map((x) => x.p),\n"
            "  c: a.map(bars), bc: b.map(bars) }));\n")
        (tmp / "rows.json").write_text(json.dumps(rows))
        out = subprocess.run([node, "run.mjs"], cwd=tmp, check=True, capture_output=True, text=True)
    res = json.loads(out.stdout)
    assert np.max(np.abs(np.array(res["bp"]) - np.array(res["p"]))) == 0, "binary predictions differ from model.json"
    # Internal values (the per-feature bars) are stored at the 3 decimals export.py writes them to;
    # the published model.json still carries more, so a bar can move by that much.
    moved = np.abs(np.array(res["bc"]) - np.array(res["c"]))
    assert moved.max() < 0.05, ("contribution bars moved", moved.max())


TESTS = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]

if __name__ == "__main__":
    for fn in TESTS:
        fn()
        print("ok", fn.__name__)
    print("all calibration checks passed")
