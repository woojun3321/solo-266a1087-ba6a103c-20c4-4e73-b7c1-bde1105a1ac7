"""Station magnitude correction back-test.

The question being answered: if a station shows a stable magnitude bias against
the archived catalog, does a correction estimated on other UTC days hold for a
held-out day?

For every (station, day) that has at least one matched pair we run a
leave-one-day-out evaluation:

* a pair is a station observation whose (day, event id) matches a catalog event
  of a *fully checked* day; its residual is ``station_mag - catalog_mag``;
* the day's own pairs are held out, and the station bias is estimated as the
  median residual of the pairs on every *other* day;
* fewer than ``MIN_REFERENCE_PAIRS`` reference pairs means the sample is too
  small and the row is flagged as insufficient;
* otherwise the mean absolute error (MAE) of the held-out day is listed both
  before and after subtracting the estimated bias.

Everything in this module is pure: persistence lives in :mod:`archive_app.catalog`
and CSV parsing in :mod:`archive_app.station_csv`.
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import median
from typing import Iterable, Sequence

#: Minimum number of paired residuals on other days needed to estimate a bias.
MIN_REFERENCE_PAIRS = 3


@dataclass(frozen=True)
class StationObservation:
    station: str
    day: str  # YYYY-MM-DD, inside the owning run's date range
    event_id: str
    magnitude: float  # same scale as the catalog magnitude


@dataclass(frozen=True)
class BacktestRow:
    station: str
    day: str
    pair_count: int        # matched pairs held out on this day
    reference_count: int   # matched pairs available on other days
    bias: float | None     # median residual of the other days, when sufficient
    mae_before: float | None
    mae_after: float | None
    sufficient: bool


def compute_backtest(
    observations: Sequence[StationObservation],
    catalog_events: Iterable[tuple[str, str, float]],
) -> list[BacktestRow]:
    """Compute leave-one-day-out back-test rows for every station/day pair.

    ``catalog_events`` holds ``(day, event_id, magnitude)`` tuples of catalog
    events belonging to fully checked days only.  Observations whose
    (day, event id) cannot be matched are simply unused.
    """
    catalog_mag = {(day, event_id): mag for day, event_id, mag in catalog_events}

    # station -> day -> list of residuals
    pairs: dict[str, dict[str, list[float]]] = {}
    for obs in observations:
        catalog_value = catalog_mag.get((obs.day, obs.event_id))
        if catalog_value is None:
            continue
        pairs.setdefault(obs.station, {}).setdefault(obs.day, []).append(
            obs.magnitude - catalog_value
        )

    rows: list[BacktestRow] = []
    for station in sorted(pairs):
        by_day = pairs[station]
        for day in sorted(by_day):
            today = by_day[day]
            others = [
                residual
                for other_day, residuals in by_day.items()
                if other_day != day
                for residual in residuals
            ]
            if len(others) < MIN_REFERENCE_PAIRS:
                rows.append(
                    BacktestRow(
                        station=station,
                        day=day,
                        pair_count=len(today),
                        reference_count=len(others),
                        bias=None,
                        mae_before=None,
                        mae_after=None,
                        sufficient=False,
                    )
                )
                continue
            bias = median(others)
            mae_before = sum(abs(residual) for residual in today) / len(today)
            mae_after = sum(abs(residual - bias) for residual in today) / len(today)
            rows.append(
                BacktestRow(
                    station=station,
                    day=day,
                    pair_count=len(today),
                    reference_count=len(others),
                    bias=float(bias),
                    mae_before=mae_before,
                    mae_after=mae_after,
                    sufficient=True,
                )
            )
    return rows
