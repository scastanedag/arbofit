#!/usr/bin/env python3
"""Gather the per-study posterior summaries written by the workflow into one table on stdout.

One row per study, with the quantities a surveillance team compares across places: transmission
potential, when the type reproduction number fell below one, how large the epidemic was, and the
share of the population it reached. Intervals are the 2.5th and 97.5th percentiles of the posterior.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

FIELDS = [
    "study",
    "location",
    "population",
    "rt_max",
    "rt_max_lo",
    "rt_max_hi",
    "rt_below_one",
    "control_midpoint",
    "infections",
    "infections_lo",
    "infections_hi",
    "attack_rate_pct",
    "forecast_total",
]


def row(path: Path) -> dict:
    d = json.loads(path.read_text())
    prov = d.get("provenance", {}).get("study", {})
    rt, inf = d["rt_max"], d["infections"]
    return {
        "study": prov.get("name", path.parent.name),
        "location": prov.get("location", ""),
        "population": prov.get("population", ""),
        "rt_max": rt[1],
        "rt_max_lo": rt[0],
        "rt_max_hi": rt[2],
        "rt_below_one": d["rt_below_one"]["median"],
        "control_midpoint": d["control_midpoint"]["median"],
        "infections": inf[1],
        "infections_lo": inf[0],
        "infections_hi": inf[2],
        "attack_rate_pct": d["attack_rate_pct"][1],
        "forecast_total": d.get("forecast", {}).get("total", [None, None, None])[1],
    }


def main(paths: list[str]) -> int:
    rows = sorted((row(Path(p)) for p in paths), key=lambda r: -float(r["rt_max"]))
    writer = csv.DictWriter(sys.stdout, fieldnames=FIELDS)
    writer.writeheader()
    writer.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
