"""Compact binary form of the tree dump the site evaluates (docs/data/model.bin).

model.json is 16 MB of nested arrays: a browser has to build 570k little arrays before the first
prediction, which costs ~1.5 s and well over 100 MB of heap on a phone. The same trees packed as
typed-array columns need no parsing at all (the loader takes views over the response buffer), gzip
to roughly a third less on the wire, and stay exact: every threshold is stored as the same double,
and leaf/internal values are scaled integers that convert back to the identical double.

Layout (little endian):

    magic "WMFB" | version u32 | headerLen u32 | header JSON | sections (8-byte aligned)

Internal nodes and leaves live in two separate index spaces - internal 0..nInternal-1, leaves
0..nLeaves-1 - so the per-node columns hold no leaf slots. A child link is stored as an offset from
the parent: positive means another internal node, negative means the leaf at index ~link.

    roots   Int32  nTrees     first internal node of each tree
    feat    Uint8  nInternal  feature index
    flags   Uint8  nInternal  missingType (2 bits) | defaultLeft << 2
    left    Int32  nInternal  child offset when the split goes left
    right   Int32  nInternal  child offset when it goes right
    thr     f64    nInternal  split threshold
    ival    Int32  nInternal  internal value * ivalScale (per-feature contributions only)
    val     Int32  nLeaves    leaf value * valueScale

Internal nodes are numbered in preorder within each tree, so the left child of an internal node is
always the next internal node; encode() refuses a dump where that doesn't hold, because a silently
wrong tree would be far worse than a failed export.
"""
import json
import struct
from pathlib import Path

import numpy as np

MAGIC = b"WMFB"
VERSION = 2
LEAF = -1
SECTIONS = ("roots", "feat", "flags", "left", "right", "thr", "ival", "val")
COUNTS = {"roots": "nTrees", "val": "nLeaves"}
MAX_POW = 7
INTERNAL_DECIMALS = 3


def _pick_scale(values: np.ndarray, limit: int) -> tuple[int, np.ndarray, np.ndarray]:
    """Smallest power of ten that stores every value exactly as an integer of this width.

    Returns (scale, scaled integers with escapes zeroed, escape mask).
    """
    v = np.asarray(values, np.float64)
    for p in range(MAX_POW + 1):
        s = 10**p
        scaled = np.round(v * s)
        ok = (scaled / s == v) & (np.abs(scaled) <= limit)
        if ok.all():
            return s, scaled.astype(np.int64), np.zeros(len(v), bool)
    s = 10**MAX_POW
    scaled = np.round(v * s)
    ok = (scaled / s == v) & (np.abs(scaled) <= limit)
    return s, np.where(ok, scaled, 0).astype(np.int64), ~ok


def encode(model: dict) -> bytes:
    """Pack {"features", "trees", "calibration"} into the binary layout above."""
    trees = model["trees"]
    features = model["features"]
    if len(features) > 254:
        raise ValueError("binary model format supports at most 254 features")

    n_internal = sum(1 for t in trees for nd in t if nd[0] != LEAF)
    n_leaves = sum(len(t) for t in trees) - n_internal
    roots = np.zeros(len(trees), np.int64)
    feat = np.zeros(n_internal, np.uint8)
    flags = np.zeros(n_internal, np.uint8)
    left = np.zeros(n_internal, np.int64)
    right = np.zeros(n_internal, np.int64)
    thr = np.zeros(n_internal, np.float64)
    ival = np.zeros(n_internal, np.float64)
    val = np.zeros(n_leaves, np.float64)

    internal_at, leaf_at = {}, {}
    i = leaf = 0
    for ti, nodes in enumerate(trees):
        first_leaf = None
        first_internal = i
        for j, nd in enumerate(nodes):
            if nd[0] == LEAF:
                leaf_at[(ti, j)] = leaf
                val[leaf] = nd[6]
                first_leaf = leaf if first_leaf is None else first_leaf
                leaf += 1
            else:
                if nd[4] != j + 1:  # the left child follows its parent in preorder
                    raise ValueError(f"tree {ti} node {j}: left child {nd[4]} is not {j + 1}")
                internal_at[(ti, j)] = i
                i += 1
        # a tree with no split at all is just one leaf; negative root marks that
        roots[ti] = first_internal if any(nd[0] != LEAF for nd in nodes) else -(1 + first_leaf)
    if (i, leaf) != (n_internal, n_leaves):  # pragma: no cover
        raise AssertionError((i, n_internal, leaf, n_leaves))

    for (ti, j), node in internal_at.items():
        nd = trees[ti][j]
        feat[node] = nd[0]
        flags[node] = int(nd[3]) | (int(nd[2]) << 2)
        thr[node] = nd[1]
        ival[node] = nd[6]
        for col, child in ((left, nd[4]), (right, nd[5])):
            col[node] = -(1 + leaf_at[(ti, child)]) if trees[ti][child][0] == LEAF else internal_at[(ti, child)] - node

    value_scale, scaled_val, val_esc = _pick_scale(val, 2**31 - 1)
    # Internal values only feed the site's per-feature contribution bars (docs/js/model.js), never a
    # prediction, and export.py already writes them to 3 decimals; rounding here keeps the two files
    # in step and lets the column fit in 16 bits. Python's round, not np.round, so ties round the
    # same way export.py's r() does.
    ival = np.array([round(float(v), INTERNAL_DECIMALS) for v in ival])
    ival_scale, scaled_ival, ival_esc = _pick_scale(ival, 2**15 - 1)
    ival_dtype = np.int16
    if ival_esc.any():  # needs more than 16 bits at the exact scale
        ival_scale, scaled_ival, ival_esc = _pick_scale(ival, 2**31 - 1)
        ival_dtype = np.int32

    arrays = {"roots": roots.astype("<i4"), "feat": feat.astype(np.uint8), "flags": flags.astype(np.uint8),
              "left": left.astype("<i4"), "right": right.astype("<i4"), "thr": thr.astype("<f8"),
              "ival": scaled_ival.astype(np.dtype(ival_dtype).newbyteorder("<")), "val": scaled_val.astype("<i4")}
    header = {
        "features": features,
        "calibration": model.get("calibration"),
        "nTrees": len(trees),
        "nInternal": n_internal,
        "nLeaves": n_leaves,
        "valueScale": value_scale,
        "ivalScale": ival_scale,
        "ivalDtype": "i16" if ival_dtype is np.int16 else "i32",
        # values that no integer scale stored exactly, as [index, value]: normally empty
        "valueEscapes": [[int(k), float(v)] for k, v in zip(np.flatnonzero(val_esc), val[val_esc])],
        "ivalEscapes": [[int(k), float(v)] for k, v in zip(np.flatnonzero(ival_esc), ival[ival_esc])],
        "sections": {},
    }
    blobs = {name: arrays[name].tobytes() for name in SECTIONS}

    # The header length depends on the offsets it records, so repeat until both agree.
    head_len = 0
    for _ in range(4):
        pos = (12 + head_len + 7) // 8 * 8
        for name in SECTIONS:
            header["sections"][name] = pos
            pos += len(blobs[name]) + (-len(blobs[name]) % 8)
        head = json.dumps(header, separators=(",", ":")).encode()
        if len(head) == head_len:
            break
        head_len = len(head)
    else:
        raise RuntimeError("header length did not settle")

    out = bytearray(MAGIC + struct.pack("<II", VERSION, head_len) + head)
    out += b"\0" * (-len(out) % 8)
    for name in SECTIONS:
        assert len(out) == header["sections"][name], (name, len(out), header["sections"][name])
        out += blobs[name]
        out += b"\0" * (-len(blobs[name]) % 8)
    return bytes(out)


def decode(buf: bytes) -> dict:
    """Inverse of encode(), shaped like model.json (used by the tests)."""
    if buf[:4] != MAGIC:
        raise ValueError("not a WMFB model")
    version, head_len = struct.unpack("<II", buf[4:12])
    if version != VERSION:
        raise ValueError(f"unsupported version {version}")
    header = json.loads(buf[12:12 + head_len])
    sec = header["sections"]

    def read(name, dtype):
        return np.frombuffer(buf, dtype=dtype, count=header[COUNTS.get(name, "nInternal")], offset=sec[name])

    roots = read("roots", "<i4")
    feat, flags = read("feat", np.uint8), read("flags", np.uint8)
    left, right = read("left", "<i4"), read("right", "<i4")
    thr = read("thr", "<f8")
    ival = read("ival", "<i2" if header["ivalDtype"] == "i16" else "<i4").astype(np.float64) / header["ivalScale"]
    val = read("val", "<i4").astype(np.float64) / header["valueScale"]
    for k, v in header.get("ivalEscapes", []):
        ival[k] = v
    for k, v in header.get("valueEscapes", []):
        val[k] = v

    trees = []
    for t in range(header["nTrees"]):
        nodes = []
        root = int(roots[t])
        if root < 0:  # a tree that never split
            trees.append([[LEAF, 0, 0, 0, 0, 0, float(val[~root])]])
            continue

        def build(node):
            j = len(nodes)
            nodes.append([int(feat[node]), float(thr[node]), int(flags[node]) >> 2 & 1, int(flags[node]) & 3,
                          j + 1, 0, float(ival[node])])
            for slot, link in ((4, left[node]), (5, right[node])):
                if link >= 0:
                    nodes[j][slot] = build(node + link)
                else:
                    nodes[j][slot] = len(nodes)
                    nodes.append([LEAF, 0, 0, 0, 0, 0, float(val[~link])])
            return j

        build(int(roots[t]))
        trees.append(nodes)
    return {"features": header["features"], "trees": trees, "calibration": header.get("calibration")}


def write(model: dict, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encode(model))
    return path


if __name__ == "__main__":  # re-pack an existing model.json (converts the published model)
    import sys
    src = Path(sys.argv[1] if len(sys.argv) > 1 else "docs/data/model.json")
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else src.with_suffix(".bin")
    model = json.loads(src.read_text())
    write(model, dst)
    back = decode(dst.read_bytes())
    # the only expected difference: internal values land on the display precision
    expected = [[nd if nd[0] == LEAF else [nd[0], nd[1], nd[2], nd[3], nd[4], nd[5], round(nd[6], INTERNAL_DECIMALS)]
                 for nd in t] for t in model["trees"]]
    assert back["trees"] == expected, "round trip changed the trees"
    assert back["features"] == model["features"]
    assert back["calibration"] == model.get("calibration")
    print(f"wrote {dst} ({dst.stat().st_size:,} bytes) from {len(model['trees'])} trees")
