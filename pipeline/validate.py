"""Schema checks for the inputs and for the exported site data.

Fail before a renamed BTS/Open-Meteo/OurAirports field reaches training, and before a truncated or
old-format export replaces the one the site is serving. Every message names the file and field.

    python pipeline/validate.py [docs/data]     # check a committed export (CI runs this)
"""
import csv
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

# BTS On-Time Performance columns the pipeline asks for (01_load.py COLS). A rename fails loudly.
BTS_REQUIRED = ["FlightDate", "Reporting_Airline", "Flight_Number_Reporting_Airline", "Tail_Number", "Origin",
                "Dest", "CRSDepTime", "CRSArrTime", "CRSElapsedTime", "Distance", "DepDelay", "ArrDelay",
                "ArrDel15", "Cancelled", "Diverted"]
AIRPORT_REQUIRED = ["iata_code", "name", "municipality", "iso_region", "latitude_deg", "longitude_deg", "type"]
FLIGHT_REQUIRED = {"date", "carrier", "flight_num", "origin", "dest", "crs_dep", "crs_arr", "crs_elapsed",
                   "distance", "dep_delay", "arr_delay", "arr_del15", "cancelled", "diverted", "delayed"}
WX_REQUIRED = ["temperature_2m", "precipitation", "snowfall", "wind_speed_10m", "wind_gusts_10m", "cloud_cover",
               "cloud_cover_low", "weather_code", "visibility"]
SCHEDULE_KEYS = {"o", "d", "dep", "arr", "el", "dist", "dows", "n", "last", "leg", "turn", "ac", "age", "seats",
                 "inb", "fr", "hn", "hr", "ad", "cx"}


class SchemaError(RuntimeError):
    """An input or output file is missing a required field, has the wrong shape, or holds implausible values."""


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise SchemaError(msg)


def _json(path: Path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise SchemaError(f"{path}: missing") from None
    except json.JSONDecodeError as e:
        raise SchemaError(f"{path}: not valid JSON ({e}); write was truncated") from None


def _finite(v, where: str) -> None:
    require(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v),
            f"{where}: expected a finite number, got {v!r}")


def _rate(v, where: str) -> None:
    _finite(v, where)
    require(0 <= v <= 1, f"{where}: {v!r} is not a probability in [0,1]")


def _opt(fn, v, where: str) -> None:
    """Optional values (unknown turnaround, aircraft type) are null in the export; check the rest."""
    if v is not None:
        fn(v, where)


def _iso(s, where: str, fmt="%Y-%m-%d") -> None:
    try:
        datetime.strptime(str(s), fmt)
    except ValueError:
        raise SchemaError(f"{where}: expected a date like {fmt}, got {s!r}") from None


# ---------- inputs ----------
def check_bts_zip(z: Path) -> str:
    """The zip has one CSV with every column the loader asks for."""
    import zipfile

    with zipfile.ZipFile(z) as zf:
        names = [n for n in zf.namelist() if n.endswith(".csv")]
        require(len(names) == 1, f"{z}: expected one CSV member, found {names or 'none'} (BTS repackaged the zip)")
        with zf.open(names[0]) as f:
            line = f.readline().decode("utf-8-sig")
        header = next(csv.reader([line]))
    missing = [c for c in BTS_REQUIRED if c not in header]
    require(not missing, f"{z}: missing column(s) {missing}; BTS renamed fields in the On-Time Performance zip")
    return names[0]


def check_flights(df, source="flights.parquet") -> None:
    """The combined flights table, just before weather / training."""
    missing = sorted(FLIGHT_REQUIRED - set(df.columns))
    require(not missing, f"{source}: missing column(s) {missing}")
    require(len(df) > 0, f"{source}: no rows")
    lo, hi = df["date"].min(), df["date"].max()
    require(lo.year >= 1987, f"{source}: earliest date {lo} is implausible")
    require(hi.year <= datetime.now(timezone.utc).year + 1, f"{source}: newest date {hi} is in the future")
    for c in ("dep_delay", "arr_delay", "distance", "crs_dep", "crs_arr"):
        require(df[c].notna().mean() > 0.5, f"{source}: column {c!r} is mostly empty (BTS unit/field change?)")
    _rate(float(df["delayed"].mean()), f"{source}: delayed share")


def check_weather(df, code: str) -> None:
    missing = [c for c in ["time", *WX_REQUIRED] if c not in df.columns]
    require(not missing, f"weather {code}: missing column(s) {missing}; Open-Meteo changed the hourly fields")
    require(len(df) > 0, f"weather {code}: no rows")


def check_airports(df, source="airports.csv") -> None:
    missing = [c for c in AIRPORT_REQUIRED if c not in df.columns]
    require(not missing, f"{source}: missing column(s) {missing}; OurAirports changed the CSV header")
    require(len(df) > 1000, f"{source}: only {len(df)} airports (download truncated?)")


# ---------- exported site data ----------
def check_model(data: Path) -> int:
    import numpy as np

    import features as F
    import modelbin
    from scorecard import TreeModel

    m = _json(data / "model.json")
    where = str(data / "model.json")
    require(set(m) >= {"features", "trees"}, f"{where}: expected keys features/trees, got {sorted(m)}")
    # train.py's SHAP pass drops the least useful features; the model must carry the rest, in order.
    dropped = _json(data / "metrics.json").get("dropped")
    require(isinstance(dropped, list), f"{data / 'metrics.json'}: missing 'dropped' feature list")
    expected = [f for f in F.FEATURES if f not in dropped]
    require(list(m["features"]) == expected,
            f"{where}: features differ from pipeline/features.py minus metrics.dropped; the site would build "
            "rows the model can't read")
    require(50 <= len(m["trees"]) <= 5000, f"{where}: {len(m['trees'])} trees is implausible")
    for ti, tree in enumerate(m["trees"]):
        require(len(tree) >= 1, f"{where}: tree {ti} has no nodes")
        for ni, node in enumerate(tree):
            require(len(node) == 7, f"{where}: tree {ti} node {ni} has {len(node)} fields, expected 7")
            _finite(node[6], f"{where}: tree {ti} node {ni} value")
            if node[0] != -1:
                _finite(node[1], f"{where}: tree {ti} node {ni} threshold")
    cal = m.get("calibration")
    if cal:
        require(isinstance(cal, list) and len(cal) >= 2, f"{where}: calibration map is empty")
        knots = [a for a, _ in cal]
        vals = [v for _, v in cal]
        require(knots == sorted(knots) and vals == sorted(vals), f"{where}: calibration map is not monotone")
        require(all(b > a for a, b in zip(knots, knots[1:])),
                f"{where}: calibration map has duplicate input knots")
        for v in knots:
            _rate(v, f"{where}: calibration input probability")
        for v in vals:
            _rate(v, f"{where}: calibration value")
    # Predict through the site's evaluator on neutral rows: probabilities must be finite and in [0,1].
    model = TreeModel(m)
    probes = np.zeros((3, len(m["features"])))
    probes[1] = np.nan
    p = model.predict(probes)
    require(bool(np.isfinite(p).all()), f"{where}: predictions are not finite")
    require(float(p.min()) >= 0 and float(p.max()) <= 1,
            f"{where}: predictions outside [0,1] (min {p.min():.3g}, max {p.max():.3g})")

    # The site loads model.bin first; it must decode to the same trees.
    binary = data / "model.bin"
    try:
        decoded = modelbin.decode(binary.read_bytes())
    except (FileNotFoundError, ValueError, IndexError, KeyError) as e:
        raise SchemaError(f"{binary}: unreadable ({e}); the site will fall back to model.json") from None
    require(list(decoded["features"]) == list(m["features"]), f"{binary}: feature list differs from model.json")
    require(len(decoded["trees"]) == len(m["trees"]), f"{binary}: tree count differs from model.json")
    return len(m["trees"])


def check_stats(data: Path) -> dict:
    import features as F

    s = _json(data / "stats.json")
    where = str(data / "stats.json")
    need = [k for k in F.TE_KEYS if k != "flight_rate"] + ["origin_hour_volume", "dest_hour_volume", "prior"]
    require([k for k in need if k not in s] == [], f"{where}: missing key(s) {[k for k in need if k not in s]}")
    _rate(s["prior"], f"{where}: prior")
    for k in need:
        if k == "prior":
            continue
        require(isinstance(s[k], (dict, int, float)), f"{where}: {k!r} has the wrong shape")
        if k.endswith("_rate"):
            for key, v in list(s[k].items())[:500]:
                _rate(v, f"{where}: {k}[{key}]")
    return s


def check_schedules(data: Path, stats: dict) -> int:
    legs = 0
    files = sorted((data / "flights").glob("*.json"))
    require(files, f"{data / 'flights'}: no carrier files")
    for p in files:
        legs += 1
        body = _json(p)
        require(isinstance(body, dict) and body, f"{p}: no flights")
        for num, entries in body.items():
            require(isinstance(entries, list) and entries, f"{p}: flight {num} has no legs")
            for e in entries:
                where = f"{p}: flight {num}"
                missing = sorted(SCHEDULE_KEYS - set(e))
                require(not missing, f"{where}: missing key(s) {missing}")
                for k in ("el", "dist", "leg", "turn", "age", "seats", "hn"):
                    _opt(_finite, e[k], f"{where}: {k}")
                for k in ("fr", "hr", "cx"):
                    _opt(_rate, e[k], f"{where}: {k}")
                for k in ("dep", "arr"):
                    t = int(e[k])
                    require(0 <= t <= 2359 and t % 100 < 60, f"{where}: {k}={e[k]!r} is not an HHMM clock time")
                _iso(e["last"], f"{where}: last")
                require(str(e["o"]) in stats["origin_rate"], f"{where}: origin {e['o']!r} is not in stats.json")
    return legs


def check_export(data: Path) -> str:
    """Everything docs/js/app.js reads. Raises SchemaError naming the first file/field that is wrong."""
    data = Path(data)
    require(data.is_dir(), f"{data}: export directory is missing")
    trees = check_model(data)
    stats = check_stats(data)
    legs = check_schedules(data, stats)

    airports = _json(data / "airports.json")
    require(isinstance(airports, dict) and len(airports) > 100, f"{data / 'airports.json'}: too few airports")
    for code, a in airports.items():
        missing = sorted({"name", "city", "region", "lat", "lon", "rate", "flights"} - set(a))
        require(not missing, f"{data / 'airports.json'}: {code} is missing {missing}")
        _finite(a["lat"], f"{data / 'airports.json'}: {code} lat")
        _finite(a["lon"], f"{data / 'airports.json'}: {code} lon")
        require(-90 <= a["lat"] <= 90 and -180 <= a["lon"] <= 180, f"{data / 'airports.json'}: {code} coordinates")
        if a["rate"] is not None:
            _rate(a["rate"], f"{data / 'airports.json'}: {code} rate")

    carriers = _json(data / "carriers.json")
    require(isinstance(carriers, dict) and carriers, f"{data / 'carriers.json'}: no carriers")
    for code, c in carriers.items():
        missing = sorted({"name", "rate", "flights"} - set(c))
        require(not missing, f"{data / 'carriers.json'}: {code} is missing {missing}")
        if c["rate"] is not None:
            _rate(c["rate"], f"{data / 'carriers.json'}: {code} rate")

    metrics = _json(data / "metrics.json")
    mw = str(data / "metrics.json")
    for k in ("n_flights", "train_period", "validation_period", "schedule_through", "dropped", "results"):
        require(k in metrics, f"{mw}: missing {k!r}")
    require(metrics["n_flights"] > 0, f"{mw}: no flights")
    require(isinstance(metrics["train_period"], list) and len(metrics["train_period"]) == 2,
            f"{mw}: train_period must be [start, end]")
    for d in metrics["train_period"]:
        _iso(d, f"{mw}: train_period")
    _iso(metrics["schedule_through"], f"{mw}: schedule_through")
    sel = metrics["results"].get("selected_features")
    require(isinstance(sel, dict), f"{mw}: results.selected_features is missing")
    for k in ("auc", "brier", "logloss"):
        _finite(sel.get(k), f"{mw}: selected_features.{k}")
    _rate(sel["auc"], f"{mw}: selected_features.auc")

    stamp = data / "last_updated.json"
    if stamp.exists():
        body = _json(stamp)
        require(set(body) >= {"updated", "retrained"}, f"{stamp}: expected updated/retrained")
        require(isinstance(body["retrained"], bool), f"{stamp}: retrained must be true/false")
        _iso(body["updated"], f"{stamp}: updated", fmt="%Y-%m-%dT%H:%M:%SZ")

    card = data / "scorecard.json"
    if card.exists():
        body = _json(card)
        require(isinstance(body.get("months"), list), f"{card}: expected a months list")
        for m in body["months"]:
            _iso(m.get("month"), f"{card}: month", fmt="%Y-%m")
            _rate(m.get("auc"), f"{card}: {m.get('month')} auc")
    return f"ok: {trees} trees, {legs} carrier files, {len(airports)} airports"


def main(argv=None):
    data = Path((argv or sys.argv[1:] or [str(ROOT / "docs" / "data")])[0])
    try:
        print(check_export(data))
    except SchemaError as e:
        raise SystemExit(f"FAIL: {e}") from None


if __name__ == "__main__":
    main()
