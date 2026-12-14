#!/usr/bin/env python3
"""Fail when the README evaluation table disagrees with report/metrics.json.

metrics.json is written by pipeline/train.py; the README table is typed by hand.
This compares the AUC and Brier cells row by row so a retrain that moves a
number is caught until the README is updated. Stdlib only:

    python3 scripts/check_docs.py

Exit status 0 when every row matches, 1 with expected vs actual on drift.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "README.md"
METRICS = ROOT / "report" / "metrics.json"

# README row label -> key in metrics.json["results"]
ROWS = {
    "National average": "baseline_overall_rate",
    "Airline's historical rate": "baseline_carrier_rate",
    "Flight number's historical rate": "baseline_flight_rate",
    "Model, no weather": "selected_no_weather",
    "Model, with weather": "selected_features",
}

METRICS_SHOWN = ["auc", "brier"]


def cells(line):
    return [c.strip().strip("*") for c in line.strip().strip("|").split("|")]


def main():
    results = json.loads(METRICS.read_text())["results"]
    lines = README.read_text().splitlines()
    rows = [line for line in lines if line.strip().startswith("|")]
    header_at = next((i for i, line in enumerate(rows) if cells(line)[0] == "Predictor"), None)
    if header_at is None:
        sys.exit("FAIL: no evaluation table found in README.md")

    header = [c.lower() for c in cells(rows[header_at])]
    for metric in METRICS_SHOWN:
        if metric not in header:
            sys.exit(f"FAIL: README evaluation table has no {metric.upper()} column")

    problems, checked, seen = [], 0, set()
    for line in rows[header_at + 2:]:  # skip the header and the |---| separator
        row = cells(line)
        label = row[0]
        if label not in ROWS:
            break  # a later table in the README (data sources)
        seen.add(label)
        stats = results.get(ROWS[label])
        if stats is None:
            problems.append(f"{label}: metrics.json has no {ROWS[label]!r}")
            continue
        for metric in METRICS_SHOWN:
            cell, value = row[header.index(metric)], stats.get(metric)
            if value is None:
                problems.append(f"{label} {metric.upper()}: metrics.json has no {metric}")
                continue
            want = f"{value:.3f}"
            checked += 1
            if cell != want:
                problems.append(f"{label} {metric.upper()}: README {cell}, metrics.json {want} (raw {value})")
    for label in ROWS:
        if label not in seen:
            problems.append(f"README evaluation table has no {label!r} row")

    print(f"README evaluation table: {len(seen)} rows, {checked} numbers compared")

    for p in problems:
        print(f"FAIL: {p}")
    if problems:
        print(f"\nFAIL: {len(problems)} README number(s) drift from report/metrics.json")
        return 1
    print("\nPASS: README evaluation matches report/metrics.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
