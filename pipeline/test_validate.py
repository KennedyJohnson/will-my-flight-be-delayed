"""Checks for the schema validation: the committed export passes, each kind of corruption fails clearly.

Run: .venv/bin/python pipeline/test_validate.py   (stdlib + pandas; no pytest needed)
"""
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

import pandas as pd

import atomic
import validate

ROOT = Path(__file__).resolve().parent.parent
EXPORT = ROOT / "docs" / "data"


def copy_export(tmp: Path) -> Path:
    out = tmp / "data"
    shutil.copytree(EXPORT, out)
    return out


def expect(fn, needle, *args):
    try:
        fn(*args)
    except validate.SchemaError as e:
        assert needle in str(e), f"message {e!r} does not name {needle!r}"
        return
    raise AssertionError(f"expected SchemaError mentioning {needle!r}")


def test_committed_export_passes():
    assert validate.check_export(EXPORT).startswith("ok: ")


def test_missing_stats_key_fails():
    with tempfile.TemporaryDirectory() as tmp:
        out = copy_export(Path(tmp))
        stats = json.loads((out / "stats.json").read_text())
        del stats["origin_rate"]
        (out / "stats.json").write_text(json.dumps(stats))
        expect(validate.check_export, "origin_rate", out)


def test_truncated_model_fails():
    with tempfile.TemporaryDirectory() as tmp:
        out = copy_export(Path(tmp))
        text = (out / "model.json").read_text()
        (out / "model.json").write_text(text[: len(text) // 3])
        expect(validate.check_export, "not valid JSON", out)


def test_model_feature_drift_fails():
    with tempfile.TemporaryDirectory() as tmp:
        out = copy_export(Path(tmp))
        model = json.loads((out / "model.json").read_text())
        model["features"] = model["features"][:-1]
        (out / "model.json").write_text(json.dumps(model))
        expect(validate.check_export, "features differ", out)


def test_model_binary_mismatch_fails():
    with tempfile.TemporaryDirectory() as tmp:
        out = copy_export(Path(tmp))
        binary = bytearray((out / "model.bin").read_bytes())
        binary[0:4] = b"XXXX"  # wrong magic: an old format or a truncated download
        (out / "model.bin").write_bytes(bytes(binary))
        expect(validate.check_export, "unreadable", out)


def test_non_monotone_calibration_fails():
    with tempfile.TemporaryDirectory() as tmp:
        out = copy_export(Path(tmp))
        metrics = json.loads((out / "metrics.json").read_text())
        metrics["calibration_map"] = [[0.01, 0.9], [0.5, 0.2]]
        (out / "metrics.json").write_text(json.dumps(metrics))
        model = json.loads((out / "model.json").read_text())
        model["calibration"] = metrics["calibration_map"]
        (out / "model.json").write_text(json.dumps(model))
        expect(validate.check_export, "not monotone", out)


def test_duplicate_calibration_knots_fail():
    with tempfile.TemporaryDirectory() as tmp:
        out = copy_export(Path(tmp))
        metrics = json.loads((out / "metrics.json").read_text())
        metrics["calibration_map"] = [[0.2, 0.2], [0.2, 0.3], [0.8, 0.8]]
        (out / "metrics.json").write_text(json.dumps(metrics))
        model = json.loads((out / "model.json").read_text())
        model["calibration"] = metrics["calibration_map"]
        (out / "model.json").write_text(json.dumps(model))
        expect(validate.check_export, "duplicate", out)


def test_schedule_entry_missing_a_key_fails():
    with tempfile.TemporaryDirectory() as tmp:
        out = copy_export(Path(tmp))
        p = sorted((out / "flights").glob("*.json"))[0]
        body = json.loads(p.read_text())
        num = next(iter(body))
        del body[num][0]["turn"]
        p.write_text(json.dumps(body))
        expect(validate.check_export, "turn", out)


def test_bts_renamed_column_fails():
    with tempfile.TemporaryDirectory() as tmp:
        z = Path(tmp) / "2026_1.zip"
        header = ",".join(c if c != "ArrDel15" else "ArrDeliberatelyRenamed" for c in validate.BTS_REQUIRED)
        with zipfile.ZipFile(z, "w") as zf:
            zf.writestr("2026_1.csv", header + "\n")
        expect(validate.check_bts_zip, "ArrDel15", z)


def test_bts_quoted_header_passes():
    # BTS PREZIP files quote every header field; the plain split(",") missed all required columns.
    with tempfile.TemporaryDirectory() as tmp:
        z = Path(tmp) / "2026_1.zip"
        header = ",".join(f'"{c}"' for c in validate.BTS_REQUIRED)
        with zipfile.ZipFile(z, "w") as zf:
            zf.writestr("2026_1.csv", header + "\n")
        assert validate.check_bts_zip(z) == "2026_1.csv"


def test_flights_frame_missing_column_fails():
    df = pd.DataFrame({c: [1] for c in validate.FLIGHT_REQUIRED if c != "carrier"})
    expect(validate.check_flights, "carrier", df)


def test_weather_missing_field_fails():
    df = pd.DataFrame({"time": ["2026-01-01T00:00"], **{c: [1.0] for c in validate.WX_REQUIRED if c != "visibility"}})
    expect(validate.check_weather, "visibility", df, "MSP")


def test_atomic_publish_swaps_and_clears_staging():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        stage, dest = tmp / "stage", tmp / "dest"
        (stage / "flights").mkdir(parents=True)
        dest.mkdir()
        (dest / "keep.json").write_text("old")
        (dest / "flights").mkdir()
        (dest / "flights" / "stale.json").write_text("stale")
        (stage / "keep.json").write_text("new")
        (stage / "flights" / "AA.json").write_text("{}")
        atomic.publish(stage, dest)
        assert (dest / "keep.json").read_text() == "new"
        assert (dest / "flights" / "AA.json").exists()
        assert not (dest / "flights" / "stale.json").exists()  # the whole folder was replaced
        assert not stage.exists()


TESTS = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]

if __name__ == "__main__":
    for fn in TESTS:
        fn()
        print("ok", fn.__name__)
    print("all schema checks passed")
