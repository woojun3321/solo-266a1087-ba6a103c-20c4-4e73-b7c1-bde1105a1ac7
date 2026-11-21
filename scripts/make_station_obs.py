#!/usr/bin/env python3
"""Build a demo station-observation CSV for the magnitude back-test.

For every catalog event of the chosen run window it emits one row per station.
Each station has a deliberately stable magnitude bias (plus small deterministic
noise) so the leave-one-day-out back-test can show the correction carrying over
to held-out days:

* ``STA01`` reports ~0.40 above the catalog scale,
* ``STA02`` reports ~0.25 below,
* ``STA03`` only covers a couple of days, so most of its rows fall into the
  "sample insufficient" bucket.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import random
import sys
from pathlib import Path

STATIONS = {
    # station: (bias, noise, day filter)
    "STA01": (0.40, 0.05, None),
    "STA02": (-0.25, 0.08, None),
    "STA03": (0.10, 0.04, {dt.date(2024, 3, 1), dt.date(2024, 3, 2)}),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("start", help="run start UTC date, YYYY-MM-DD")
    parser.add_argument("end", help="run end UTC date, YYYY-MM-DD")
    parser.add_argument("--catalog", default="seed/catalog.json")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    start = dt.date.fromisoformat(args.start)
    end = dt.date.fromisoformat(args.end)
    with open(args.catalog, encoding="utf-8") as fh:
        events = json.load(fh)["events"]
    rows = sorted(
        (e for e in events if start <= dt.date.fromisoformat(e["time"][:10]) <= end),
        key=lambda e: (e["time"], e["id"]),
    )

    rng = random.Random(20240312)
    out = Path(args.out or f"seed/station_obs_{start}_{end}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with open(out, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["station", "day", "event_id", "magnitude"])
        for event in rows:
            day = dt.date.fromisoformat(event["time"][:10])
            for station, (bias, noise, allowed) in STATIONS.items():
                if allowed is not None and day not in allowed:
                    continue
                magnitude = event["magnitude"] + bias + rng.uniform(-noise, noise)
                writer.writerow(
                    [station, day.isoformat(), event["id"], f"{magnitude:.2f}"]
                )
                written += 1
    print(f"wrote {written} observations across {len(rows)} events to {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
