"""Parsing/validation for the whole-run station observation CSV.

An uploaded table *replaces* every stored station observation of the run, so
the file is validated wholesale before anything touches the database:

* columns: station, UTC day within the run, event id, magnitude on the same
  scale as the catalog;
* each (station, day, event id) combination appears at most once;
* every day must fall inside the run's [start_date, end_date] window.
"""

from __future__ import annotations

import csv
import datetime as dt
import io
import math
from dataclasses import dataclass

from .backtest import StationObservation
from .catalog import parse_day
from .csv_import import CsvValidationError, _decode

STATION_NAMES = {"station", "sta", "site", "台站", "台站代码", "台站名"}
DAY_NAMES = {"day", "date", "utc_day", "utcdate", "utc日期", "日期", "utc日"}
ID_NAMES = {"event_id", "eventid", "id", "编号", "事件编号"}
MAG_NAMES = {"magnitude", "mag", "m", "震级"}


@dataclass
class ParsedStationCsv:
    observations: list[StationObservation]


def _column_map(header: list[str]) -> dict[str, int] | None:
    names = [cell.strip().lower() for cell in header]
    mapping: dict[str, int] = {}
    for key, aliases in (
        ("station", STATION_NAMES),
        ("day", DAY_NAMES),
        ("id", ID_NAMES),
        ("mag", MAG_NAMES),
    ):
        for index, name in enumerate(names):
            if name in aliases:
                mapping[key] = index
                break
    if len(mapping) != 4:
        return None
    return mapping


def _looks_like_header(row: list[str]) -> bool:
    if len(row) < 4:
        return False
    try:
        parse_day(row[1])
        float(row[3])
    except ValueError:
        return True
    return False


def parse_station_csv(
    data: bytes,
    start: dt.date | str,
    end: dt.date | str,
) -> ParsedStationCsv:
    """Parse a station observation table bounded by the run's date window."""
    start_day = start if isinstance(start, dt.date) else parse_day(start)
    end_day = end if isinstance(end, dt.date) else parse_day(end)

    text = _decode(data)
    reader = csv.reader(io.StringIO(text))
    rows = [row for row in reader if any(cell.strip() for cell in row)]
    if not rows:
        raise CsvValidationError(["CSV 文件为空"])

    if _looks_like_header(rows[0]):
        mapping = _column_map(rows[0])
        if mapping is None:
            raise CsvValidationError(
                ["表头无法识别，应包含台站、UTC 日、事件编号、震级四列"]
            )
        rows = rows[1:]
        if not rows:
            raise CsvValidationError(["CSV 文件没有数据行，整份替换至少需要一条观测"])
        first_data_line = 2
    else:
        mapping = {"station": 0, "day": 1, "id": 2, "mag": 3}
        first_data_line = 1

    observations: list[StationObservation] = []
    errors: list[str] = []
    seen: set[tuple[str, str, str]] = set()
    for line_no, row in enumerate(rows, start=first_data_line):
        if len(row) < 4:
            errors.append(f"第 {line_no} 行缺少列")
            continue
        station = row[mapping["station"]].strip()
        day_text = row[mapping["day"]].strip()
        event_id = row[mapping["id"]].strip()
        mag_text = row[mapping["mag"]].strip()
        if not station:
            errors.append(f"第 {line_no} 行台站为空")
            continue
        if not event_id:
            errors.append(f"第 {line_no} 行事件编号为空")
            continue
        try:
            day = parse_day(day_text)
        except ValueError:
            errors.append(f"第 {line_no} 行 UTC 日无效: {day_text!r}")
            continue
        if not (start_day <= day <= end_day):
            errors.append(
                f"第 {line_no} 行日期 {day.isoformat()} 超出任务范围 "
                f"{start_day.isoformat()} ~ {end_day.isoformat()}"
            )
            continue
        try:
            magnitude = float(mag_text)
            if not math.isfinite(magnitude):
                raise ValueError
        except ValueError:
            errors.append(f"第 {line_no} 行震级无效: {mag_text!r}")
            continue
        key = (station, day.isoformat(), event_id)
        if key in seen:
            errors.append(
                f"第 {line_no} 行重复填报: 台站 {station} / {day.isoformat()} / {event_id}"
            )
            continue
        seen.add(key)
        observations.append(
            StationObservation(
                station=station,
                day=day.isoformat(),
                event_id=event_id,
                magnitude=magnitude,
            )
        )

    if errors:
        raise CsvValidationError(errors)
    return ParsedStationCsv(observations=observations)
