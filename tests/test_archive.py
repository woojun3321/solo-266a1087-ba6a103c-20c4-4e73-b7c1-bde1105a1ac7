import datetime as dt
import io
import json

import pytest

from archive_app import create_app
from archive_app.catalog import (
    MAX_SPAN_DAYS,
    STATUS_BLOCKED,
    STATUS_COMPLETE,
    STATUS_FAILED,
    STATUS_PENDING,
    Event,
    MockCatalogSource,
    StaleTableError,
    Store,
)
from archive_app.collector import collect, contiguous_segments
from archive_app.csv_import import CsvValidationError, parse_csv, verify_includes_collected
from archive_app.backtest import (
    MIN_REFERENCE_PAIRS,
    StationObservation,
    compute_backtest,
)
from archive_app.station_csv import parse_station_csv


def write_catalog(tmp_path, events):
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps({"events": events}), encoding="utf-8")
    return str(path)


def ev(eid, day, hh=0, mm=0, mag=3.0):
    return {"id": eid, "time": f"{day}T{hh:02d}:{mm:02d}:00Z", "magnitude": mag}


def make_store(tmp_path):
    store = Store(str(tmp_path / "archive.db"))
    store.init()
    return store


def statuses(store, run_id):
    return {row["day"]: row["status"] for row in store.days(run_id)}


def test_contiguous_segments():
    d = dt.date(2024, 1, 1)
    segs = contiguous_segments([d, d + dt.timedelta(days=1), d + dt.timedelta(days=5)])
    assert len(segs) == 2
    assert len(segs[0]) == 2 and len(segs[1]) == 1


def test_under_full_range_marks_every_day_complete_including_empty(tmp_path):
    path = write_catalog(tmp_path, [ev("A", "2024-01-02"), ev("B", "2024-01-03")])
    store = make_store(tmp_path)
    run = store.create_run(dt.date(2024, 1, 1), dt.date(2024, 1, 5))
    summary = collect(store, MockCatalogSource(path), run)
    assert summary.completed == 5
    assert all(v == STATUS_COMPLETE for v in statuses(store, run).values())
    assert [r["event_id"] for r in store.events(run)] == ["A", "B"]


def test_full_page_splits_until_exhausted(tmp_path):
    # 25 events inside a 3-day range: the whole range is full (20), splitting
    # yields a 1-day + 2-day pair that are both under the limit.
    events = [ev(f"D1-{i}", "2024-01-01", i % 24, i) for i in range(8)]
    events += [ev(f"D2-{i}", "2024-01-02", i % 24, i) for i in range(9)]
    events += [ev(f"D3-{i}", "2024-01-03", i % 24, i) for i in range(8)]
    path = write_catalog(tmp_path, events)
    store = make_store(tmp_path)
    run = store.create_run(dt.date(2024, 1, 1), dt.date(2024, 1, 3))
    summary = collect(store, MockCatalogSource(path), run)
    assert summary.blocked == 0
    assert all(v == STATUS_COMPLETE for v in statuses(store, run).values())
    assert len(store.events(run)) == 25


def test_single_full_day_is_blocked_and_keeps_first_page(tmp_path):
    events = [ev(f"X{i:02d}", "2024-01-02", i % 24, i) for i in range(27)]
    path = write_catalog(tmp_path, events)
    store = make_store(tmp_path)
    run = store.create_run(dt.date(2024, 1, 1), dt.date(2024, 1, 3))
    collect(store, MockCatalogSource(path), run)
    st = statuses(store, run)
    assert st["2024-01-02"] == STATUS_BLOCKED
    assert st["2024-01-01"] == STATUS_COMPLETE
    assert st["2024-01-03"] == STATUS_COMPLETE
    assert len(store.events(run, "2024-01-02")) == 20


def test_failed_request_marks_days_and_retry_skips_complete_and_blocked(tmp_path):
    events = [ev("A", "2024-01-01")]
    events += [ev(f"X{i:02d}", "2024-01-02", i % 24, i) for i in range(25)]
    path = write_catalog(tmp_path, events)
    store = make_store(tmp_path)
    run = store.create_run(dt.date(2024, 1, 1), dt.date(2024, 1, 3))

    # The upstream rejects the whole window; none of its days can be considered
    # archived, so every non-complete day is marked for retry.
    summary = collect(store, MockCatalogSource(path, fail_dates=["2024-01-03"]), run)
    assert summary.failed == 3
    assert set(statuses(store, run).values()) == {STATUS_FAILED}

    # Retry: the full range is split, day 1/3 complete and day 2 is blocked.
    summary = collect(store, MockCatalogSource(path), run)
    assert summary.failed == 0
    st = statuses(store, run)
    assert st["2024-01-01"] == STATUS_COMPLETE
    assert st["2024-01-02"] == STATUS_BLOCKED
    assert st["2024-01-03"] == STATUS_COMPLETE

    # A further retry must not request anything: complete and blocked days are
    # skipped, and the blocked day keeps its first-page snapshot.
    before = [r["event_id"] for r in store.events(run, "2024-01-02")]
    calls = []

    class Recording(MockCatalogSource):
        def fetch_page(self, start, end):
            calls.append((start, end))
            return super().fetch_page(start, end)

    summary = collect(store, Recording(path), run)
    assert calls == []
    assert summary.completed == summary.blocked == summary.failed == 0
    assert before == [r["event_id"] for r in store.events(run, "2024-01-02")]


def test_retry_is_noop_when_everything_done(tmp_path):
    path = write_catalog(tmp_path, [ev("A", "2024-01-01")])
    store = make_store(tmp_path)
    run = store.create_run(dt.date(2024, 1, 1), dt.date(2024, 1, 1))
    collect(store, MockCatalogSource(path), run)
    calls = []

    class Recording(MockCatalogSource):
        def fetch_page(self, start, end):
            calls.append((start, end))
            return super().fetch_page(start, end)

    collect(store, Recording(path), run)
    assert calls == []


def test_run_rejects_more_than_max_span():
    assert MAX_SPAN_DAYS == 31
    # App-level enforcement is covered through the Flask test client below.


def test_csv_parse_accepts_header_and_canonicalises(tmp_path):
    data = (
        "event_id,utc_time,magnitude\n"
        "E1,2024-02-01T05:06:07Z,3.4\n"
        "E2,2024-02-01 23:59:59,1.2\n"
    ).encode()
    parsed = parse_csv(data, "2024-02-01")
    assert [e.event_id for e in parsed.events] == ["E1", "E2"]
    assert parsed.events[0].utc_time == "2024-02-01 05:06:07"


def test_csv_rejects_other_day_duplicates_and_bad_values():
    data = (
        "event_id,utc_time,magnitude\n"
        "E1,2024-02-01T05:06:07Z,3.4\n"
        "E1,2024-02-01T06:00:00Z,2.0\n"
        "E2,2024-02-02T00:00:00Z,1.0\n"
        "E3,2024-02-01T00:00:00Z,not-a-number\n"
    ).encode()
    try:
        parse_csv(data, "2024-02-01")
    except CsvValidationError as exc:
        text = " ".join(exc.errors)
        assert "重复" in text
        assert "不属于" in text
        assert "震级无效" in text
    else:  # pragma: no cover
        raise AssertionError("expected validation failure")


def test_csv_without_header_uses_positional_columns():
    parsed = parse_csv(b"E1,2024-02-01T01:02:03Z,4.1\n", "2024-02-01")
    assert parsed.events[0].event_id == "E1"


def test_verify_includes_collected_requires_verbatim_rows():
    parsed = parse_csv(b"E1,2024-02-01T01:00:00Z,3.0\n", "2024-02-01")
    verify_includes_collected(parsed, [Event("E1", "2024-02-01 01:00:00", 3.0)])
    try:
        verify_includes_collected(parsed, [Event("E1", "2024-02-01 01:00:00", 4.0)])
    except CsvValidationError:
        pass
    else:  # pragma: no cover
        raise AssertionError("magnitude change must be rejected")


# ---------------------------------------------------------------------------
# Flask flows
# ---------------------------------------------------------------------------


def make_client(tmp_path, events, fail_dates=()):
    path = write_catalog(tmp_path, events)
    app = create_app(
        database=str(tmp_path / "web.db"),
        source=MockCatalogSource(path, fail_dates=fail_dates),
        testing=True,
    )
    return app.test_client(), app


def upload(client, run_id, day, content, filename="day.csv"):
    return client.post(
        f"/runs/{run_id}/days/{day}/upload",
        data={"csv": (io.BytesIO(content.encode("utf-8")), filename)},
        content_type="multipart/form-data",
        follow_redirects=True,
    )


def test_web_end_to_end_blocked_day_backfill_and_download(tmp_path):
    events = [ev("Q", "2024-01-01")]
    events += [ev(f"X{i:02d}", "2024-01-02", i % 24, i) for i in range(23)]
    client, _ = make_client(tmp_path, events)

    resp = client.post(
        "/runs", data={"start_date": "2024-01-01", "end_date": "2024-01-03"}
    )
    assert resp.status_code == 302
    run_id = 1

    client.post(f"/runs/{run_id}/collect")
    page = client.get(f"/runs/{run_id}").get_data(as_text=True)
    assert "待补档" in page
    assert "下载完整目录" in page

    # Download is blocked until the blocked day is backfilled.
    blocked = client.get(f"/runs/{run_id}/download")
    assert blocked.status_code == 302

    rows = "event_id,utc_time,magnitude\n"
    for i in range(23):
        rows += f"X{i:02d},2024-01-02T{i % 24:02d}:{i:02d}:00Z,3.0\n"

    resp = upload(client, run_id, "2024-01-02", rows)
    assert resp.status_code == 200
    page = resp.get_data(as_text=True)
    assert "已补档" in page
    assert "下载完整目录" in page

    out = client.get(f"/runs/{run_id}/download")
    assert out.status_code == 200
    text = out.get_data(as_text=True)
    lines = text.strip().splitlines()
    assert lines[0] == "event_id,utc_time,magnitude"
    assert len(lines) == 1 + 24  # 1 event on day 1 + 23 backfilled


def test_web_invalid_upload_preserves_progress(tmp_path):
    events = [ev(f"X{i:02d}", "2024-01-02", i % 24, i) for i in range(22)]
    client, app = make_client(tmp_path, events)
    client.post("/runs", data={"start_date": "2024-01-01", "end_date": "2024-01-02"})
    client.post("/runs/1/collect")
    store = app.extensions["store"]
    before = [dict(r) for r in store.events(1, "2024-01-02")]
    assert len(before) == 20

    # Missing an already-collected event -> rejected, progress untouched.
    bad = "event_id,utc_time,magnitude\nX00,2024-01-02T00:00:00Z,3.0\n"
    resp = upload(client, 1, "2024-01-02", bad)
    assert "校验失败" in resp.get_data(as_text=True)
    assert [dict(r) for r in store.events(1, "2024-01-02")] == before
    assert statuses(store, 1)["2024-01-02"] == STATUS_BLOCKED


def test_web_rejects_over_31_days_and_non_pending_upload(tmp_path):
    client, _ = make_client(tmp_path, [])
    resp = client.post(
        "/runs", data={"start_date": "2024-01-01", "end_date": "2024-02-01"}
    )
    assert resp.status_code == 302
    assert b"/runs/" not in resp.headers["Location"].encode()
    assert "最多 31" in client.get("/").get_data(as_text=True)

    client.post("/runs", data={"start_date": "2024-01-01", "end_date": "2024-01-01"})
    client.post("/runs/1/collect")
    resp = upload(client, 1, "2024-01-01", "E1,2024-01-01T00:00:00Z,1.0\n")
    assert "无需上传" in resp.get_data(as_text=True)


def test_web_failed_day_retry_flow(tmp_path):
    events = [ev("A", "2024-01-01")]
    path = write_catalog(tmp_path, events)
    app = create_app(
        database=str(tmp_path / "web.db"),
        source=MockCatalogSource(path, fail_dates=["2024-01-02"]),
        testing=True,
    )
    client = app.test_client()
    client.post("/runs", data={"start_date": "2024-01-01", "end_date": "2024-01-02"})
    client.post("/runs/1/collect")
    page = client.get("/runs/1").get_data(as_text=True)
    assert "待重试" in page

    app.extensions["source"] = MockCatalogSource(path)  # upstream recovered
    client.post("/runs/1/collect")
    assert statuses(app.extensions["store"], 1)["2024-01-02"] == STATUS_COMPLETE
    assert client.get("/runs/1/download").status_code == 200


def test_web_events_listing_shows_required_fields(tmp_path):
    client, _ = make_client(tmp_path, [ev("Z1", "2024-01-01", 3, 4, 2.5)])
    client.post("/runs", data={"start_date": "2024-01-01", "end_date": "2024-01-01"})
    client.post("/runs/1/collect")
    page = client.get("/runs/1").get_data(as_text=True)
    assert "Z1" in page
    assert "2024-01-01 03:04:00" in page
    assert "2.5" in page


# ---------------------------------------------------------------------------
# Back-test pure logic
# ---------------------------------------------------------------------------


def obs(station, day, event_id, magnitude):
    return StationObservation(station=station, day=day, event_id=event_id, magnitude=magnitude)


def test_backtest_leave_one_day_out_bias_and_mae():
    # Catalog magnitude is always 3.0; S1 reports catalog + 0.4 on day 1 and
    # catalog + 0.6 on the other three days.  Holding any one of those three
    # out leaves residuals of [0.4, 0.6, 0.6, 0.6] -> median 0.6.
    catalog = [
        (f"2024-01-0{d}", f"E{d}{k}", 3.0)
        for d in range(1, 5)
        for k in range(2)
    ]
    observations = []
    for d in range(1, 5):
        bias = 0.4 if d == 1 else 0.6
        for k in range(2):
            observations.append(obs("S1", f"2024-01-0{d}", f"E{d}{k}", 3.0 + bias))
    rows = compute_backtest(observations, catalog)
    assert len(rows) == 4
    by_day = {row.day: row for row in rows}
    for day in ("2024-01-02", "2024-01-03", "2024-01-04"):
        row = by_day[day]
        assert row.sufficient
        assert row.pair_count == 2
        assert row.reference_count == 6
        assert row.bias == pytest.approx(0.6)
        assert row.mae_before == pytest.approx(0.6)
        assert row.mae_after == pytest.approx(0.0)
    held = by_day["2024-01-01"]
    assert held.sufficient
    assert held.bias == pytest.approx(0.6)  # median of the other days
    assert held.mae_before == pytest.approx(0.4)
    assert held.mae_after == pytest.approx(0.2)  # |0.4 - 0.6|


def test_backtest_flags_insufficient_samples_below_three_pairs():
    catalog = [
        ("2024-01-01", "E10", 3.0),
        ("2024-01-02", "E20", 3.0),
        ("2024-01-03", "E30", 3.0),
    ]
    # Two pairs on day 1, one on day 2 -> each row sees fewer than three
    # reference pairs, even though the station has three pairs in total.
    observations = [
        obs("S2", "2024-01-01", "E10", 3.5),
        obs("S2", "2024-01-01", "E11", 3.5),
        obs("S2", "2024-01-02", "E20", 3.5),
    ]
    catalog = [
        ("2024-01-01", "E10", 3.0),
        ("2024-01-01", "E11", 3.0),
        ("2024-01-02", "E20", 3.0),
        ("2024-01-03", "E30", 3.0),
    ]
    rows = compute_backtest(observations, catalog)
    assert {row.day: row.sufficient for row in rows} == {
        "2024-01-01": False,
        "2024-01-02": False,
    }
    assert all(row.bias is None and row.mae_before is None for row in rows)
    assert MIN_REFERENCE_PAIRS == 3


def test_backtest_only_pairs_completed_days_and_known_events():
    catalog = [
        ("2024-01-01", "E10", 3.0),
        ("2024-01-02", "E20", 3.0),
    ]
    observations = [
        obs("S1", "2024-01-01", "E10", 3.5),
        obs("S1", "2024-01-01", "GHOST", 9.9),   # unknown event id -> unmatched
        obs("S1", "2024-01-03", "E30", 3.5),     # day not in completed catalog
    ]
    rows = compute_backtest(observations, catalog)
    assert len(rows) == 1
    assert rows[0].day == "2024-01-01"
    assert rows[0].pair_count == 1
    assert rows[0].reference_count == 0
    assert rows[0].sufficient is False


def test_backtest_runs_per_station_independently():
    catalog = [
        (f"2024-01-0{d}", f"E{d}0", 3.0) for d in range(1, 5)
    ]
    observations = []
    for d in range(1, 5):
        observations.append(obs("A", f"2024-01-0{d}", f"E{d}0", 3.1))
        observations.append(obs("B", f"2024-01-0{d}", f"E{d}0", 4.0))
    rows = compute_backtest(observations, catalog)
    assert {row.station for row in rows} == {"A", "B"}
    by_station = {row.station: row for row in rows if row.day == "2024-01-01"}
    assert by_station["A"].bias == pytest.approx(0.1)
    assert by_station["B"].bias == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Station CSV parsing
# ---------------------------------------------------------------------------


def test_station_csv_header_and_positional_parsing(tmp_path):
    data = (
        "station,day,event_id,magnitude\n"
        "STA01,2024-02-01,E1,3.4\n"
        "STA01,2024-02-02,E2,1.2\n"
    ).encode()
    parsed = parse_station_csv(data, "2024-02-01", "2024-02-03")
    assert [(o.station, o.day, o.event_id, o.magnitude) for o in parsed.observations] == [
        ("STA01", "2024-02-01", "E1", 3.4),
        ("STA01", "2024-02-02", "E2", 1.2),
    ]
    positional = parse_station_csv(
        "STA02,2024-02-01,E9,2.0\n".encode(), "2024-02-01", "2024-02-01"
    )
    assert positional.observations[0].station == "STA02"


def test_station_csv_rejects_duplicates_range_and_bad_values():
    data = (
        "station,day,event_id,magnitude\n"
        "S1,2024-02-01,E1,3.4\n"
        "S1,2024-02-01,E1,3.5\n"
        "S1,2024-02-04,E2,1.0\n"
        "S1,2024-02-01,E3,bad\n"
        ",2024-02-01,E4,1.0\n"
    ).encode()
    try:
        parse_station_csv(data, "2024-02-01", "2024-02-03")
    except CsvValidationError as exc:
        text = " ".join(exc.errors)
        assert "重复填报" in text
        assert "超出任务范围" in text
        assert "震级无效" in text
        assert "台站为空" in text
    else:  # pragma: no cover
        raise AssertionError("expected validation failure")


def test_station_csv_rejects_empty_and_unknown_header():
    try:
        parse_station_csv(b"", "2024-02-01", "2024-02-01")
    except CsvValidationError as exc:
        assert "为空" in exc.errors[0]
    else:  # pragma: no cover
        raise AssertionError("expected failure")
    try:
        parse_station_csv(
            "station,day,event_id,magnitude\n".encode(),
            "2024-02-01",
            "2024-02-01",
        )
    except CsvValidationError as exc:
        assert "数据行" in exc.errors[0]
    else:  # pragma: no cover
        raise AssertionError("expected failure")
    try:
        parse_station_csv(
            "a,b,c,d\nS,2024-02-01,E,1\n".encode(),
            "2024-02-01",
            "2024-02-01",
        )
    except CsvValidationError as exc:
        assert "表头" in exc.errors[0]
    else:  # pragma: no cover
        raise AssertionError("expected failure")


# ---------------------------------------------------------------------------
# Store integration: swap, recompute and atomicity
# ---------------------------------------------------------------------------


def completed_catalog(store, run_id):
    return [
        (r["day"], r["event_id"], r["magnitude"])
        for r in store.events(run_id)
    ]


def test_store_swap_persists_results_and_later_completion_refreshes_them(tmp_path):
    path = write_catalog(
        tmp_path,
        [ev(f"E{d}0", f"2024-01-0{d}") for d in range(1, 5)],
    )
    store = make_store(tmp_path)
    run = store.create_run(dt.date(2024, 1, 1), dt.date(2024, 1, 4))
    collect(store, MockCatalogSource(path), run)

    observations = [
        obs("S1", f"2024-01-0{d}", f"E{d}0", 3.5) for d in range(1, 5)
    ]
    signature = store.completed_signature(run)
    precomputed = store.preview_backtest(run, observations)
    store.activate_station_table(run, observations, signature, precomputed=precomputed)

    assert len(store.station_observations(run)) == 4
    results = store.backtest_results(run)
    assert len(results) == 4
    assert all(r["sufficient"] == 1 and abs(r["bias"] - 0.5) < 1e-9 for r in results)

    # A second, smaller table replaces the first one wholesale.
    smaller = [obs("S9", "2024-01-01", "E10", 3.2)]
    store.activate_station_table(run, smaller, store.completed_signature(run))
    assert [r["station"] for r in store.station_observations(run)] == ["S9"]
    assert {r["station"] for r in store.backtest_results(run)} == {"S9"}


def test_store_rejects_stale_swap_without_touching_data(tmp_path):
    path = write_catalog(tmp_path, [ev("E10", "2024-01-01"), ev("E20", "2024-01-02")])
    store = make_store(tmp_path)
    run = store.create_run(dt.date(2024, 1, 1), dt.date(2024, 1, 2))
    collect(store, MockCatalogSource(path), run)
    observations = [obs("S1", "2024-01-01", "E10", 3.5)]
    store.activate_station_table(
        run, observations, store.completed_signature(run)
    )

    stale = tuple()  # as if completion had moved since the snapshot
    try:
        store.activate_station_table(run, [obs("S8", "2024-01-02", "E20", 3.1)], stale)
    except StaleTableError:
        pass
    else:  # pragma: no cover
        raise AssertionError("stale swap must be rejected")

    # Old table and results remain in place.
    assert [r["station"] for r in store.station_observations(run)] == ["S1"]
    assert [r["station"] for r in store.backtest_results(run)] == ["S1"]


def test_collect_and_backfill_recompute_backtest_in_same_transaction(tmp_path):
    # 23 events on day 2 -> blocked; day 1 collects normally.
    events = [ev("A1", "2024-01-01")]
    events += [ev(f"X{i:02d}", "2024-01-02", i % 24, i) for i in range(23)]
    path = write_catalog(tmp_path, events)
    store = make_store(tmp_path)
    run = store.create_run(dt.date(2024, 1, 1), dt.date(2024, 1, 2))
    collect(store, MockCatalogSource(path), run)

    # Upload a table before the blocked day is resolved: only day-1 pairs can
    # form and they are all insufficient.  Day-2 rows are stored but cannot be
    # paired yet because the day is not fully checked.
    observations = [obs("S1", "2024-01-01", "A1", 3.5)]
    observations += [
        obs("S1", "2024-01-02", f"X{i:02d}", 3.5) for i in range(23)
    ]
    store.activate_station_table(run, observations, store.completed_signature(run))
    initial = store.backtest_results(run)
    assert len(initial) == 1 and initial[0]["day"] == "2024-01-01"
    assert initial[0]["sufficient"] == 0

    # Backfill day 2; its completion transaction must refresh the results so
    # both days appear, and every stored row stays consistent on failure.
    rows = "event_id,utc_time,magnitude\n"
    for i in range(23):
        rows += f"X{i:02d},2024-01-02T{i % 24:02d}:{i:02d}:00Z,3.0\n"
    parsed_csv = parse_csv(rows.encode(), "2024-01-02")
    store.backfill_day(
        run,
        "2024-01-02",
        parsed_csv.events,
        verify=lambda existing: verify_includes_collected(parsed_csv, existing),
    )
    results = {r["day"]: r for r in store.backtest_results(run)}
    assert set(results) == {"2024-01-01", "2024-01-02"}
    # Day 2's 23 pairs are held out; day 1 supplies one reference pair, so the
    # day-2 row stays insufficient; day 1 gets all 23 other-day pairs.
    assert results["2024-01-02"]["pair_count"] == 23
    assert results["2024-01-02"]["reference_count"] == 1
    assert results["2024-01-02"]["sufficient"] == 0
    assert results["2024-01-01"]["pair_count"] == 1
    assert results["2024-01-01"]["reference_count"] == 23
    assert results["2024-01-01"]["sufficient"] == 1
    assert results["2024-01-01"]["bias"] == pytest.approx(0.5)
    assert results["2024-01-01"]["mae_after"] == pytest.approx(0.0)


def test_backfill_failure_rolls_back_progress_and_results(tmp_path):
    events = [ev(f"X{i:02d}", "2024-01-01", i % 24, i) for i in range(22)]
    path = write_catalog(tmp_path, events)
    store = make_store(tmp_path)
    run = store.create_run(dt.date(2024, 1, 1), dt.date(2024, 1, 1))
    collect(store, MockCatalogSource(path), run)
    store.activate_station_table(
        run,
        [obs("S1", "2024-01-01", "X00", 3.5)],
        store.completed_signature(run),
    )
    results_before = [dict(r) for r in store.backtest_results(run)]
    events_before = [dict(r) for r in store.events(run)]

    bad = parse_csv(
        b"event_id,utc_time,magnitude\nX00,2024-01-01T00:00:00Z,3.0\n",
        "2024-01-01",
    )
    try:
        store.backfill_day(
            run,
            "2024-01-01",
            bad.events,
            verify=lambda existing: verify_includes_collected(bad, existing),
        )
    except CsvValidationError:
        pass
    else:  # pragma: no cover
        raise AssertionError("verification should fail")

    assert [dict(r) for r in store.events(run)] == events_before
    assert [dict(r) for r in store.backtest_results(run)] == results_before
    assert statuses(store, run)["2024-01-01"] == STATUS_BLOCKED


# ---------------------------------------------------------------------------
# Flask flows for the station table / back-test
# ---------------------------------------------------------------------------


def station_upload(client, run_id, content, filename="station.csv"):
    return client.post(
        f"/runs/{run_id}/station-table",
        data={"csv": (io.BytesIO(content.encode("utf-8")), filename)},
        content_type="multipart/form-data",
        follow_redirects=True,
    )


def test_web_backtest_entry_and_saved_results(tmp_path):
    events = [ev(f"E{d}0", f"2024-01-0{d}") for d in range(1, 5)]
    client, _ = make_client(tmp_path, events)
    client.post("/runs", data={"start_date": "2024-01-01", "end_date": "2024-01-04"})
    client.post("/runs/1/collect")

    page = client.get("/runs/1").get_data(as_text=True)
    assert "台站震级校正回测" in page
    assert "/runs/1/station-table" in page

    content = "station,day,event_id,magnitude\n"
    for d in range(1, 5):
        content += f"S1,2024-01-0{d},E{d}0,3.5\n"
    resp = station_upload(client, 1, content)
    assert "整份替换" in resp.get_data(as_text=True)

    page = client.get("/runs/1").get_data(as_text=True)
    assert "样本充足" in page
    assert "校正前 MAE" in page and "校正后 MAE" in page
    assert "0.500" in page  # bias / before-MAE
    assert "0.000" in page  # after-MAE
    assert "S1" in page


def test_web_backtest_insufficient_sample_display(tmp_path):
    events = [ev(f"E{d}0", f"2024-01-0{d}") for d in range(1, 5)]
    client, _ = make_client(tmp_path, events)
    client.post("/runs", data={"start_date": "2024-01-01", "end_date": "2024-01-04"})
    client.post("/runs/1/collect")
    content = (
        "station,day,event_id,magnitude\n"
        "S2,2024-01-01,E10,3.2\n"
        "S2,2024-01-02,E20,3.2\n"
    )
    station_upload(client, 1, content)
    page = client.get("/runs/1").get_data(as_text=True)
    assert "样本不足" in page
    assert "配对不足 3 个" in page


def test_web_invalid_station_csv_changes_nothing(tmp_path):
    events = [ev("E10", "2024-01-01"), ev("E20", "2024-01-02")]
    client, app = make_client(tmp_path, events)
    store = app.extensions["store"]
    client.post("/runs", data={"start_date": "2024-01-01", "end_date": "2024-01-02"})
    client.post("/runs/1/collect")

    bad = (
        "station,day,event_id,magnitude\n"
        "S1,2024-01-01,E10,3.5\n"
        "S1,2024-01-01,E10,3.6\n"
        "S1,2024-03-01,E99,1.0\n"
    )
    resp = station_upload(client, 1, bad)
    assert "校验失败" in resp.get_data(as_text=True)
    assert store.station_observations(1) == []
    assert store.backtest_results(1) == []

    # Missing file is rejected as well.
    resp = client.post("/runs/1/station-table", data={}, follow_redirects=True)
    assert "请选择" in resp.get_data(as_text=True)


def test_web_swap_computes_while_collection_lands_and_stale_swap_is_rejected(tmp_path):
    # Day 1 collects cleanly; day 2 has a full page and starts blocked so a
    # backfill can complete it while a swap is mid-computation.
    events = [ev("A1", "2024-01-01")]
    events += [ev(f"X{i:02d}", "2024-01-02", i % 24, i) for i in range(23)]
    path = write_catalog(tmp_path, events)
    app = create_app(
        database=str(tmp_path / "web.db"),
        source=MockCatalogSource(path),
        testing=True,
    )
    client = app.test_client()
    store = app.extensions["store"]
    client.post("/runs", data={"start_date": "2024-01-01", "end_date": "2024-01-02"})
    client.post("/runs/1/collect")
    assert statuses(store, 1)["2024-01-02"] == STATUS_BLOCKED

    content = "station,day,event_id,magnitude\nS1,2024-01-01,A1,3.5\n"
    for i in range(23):
        content += f"S1,2024-01-02,X{i:02d},3.5\n"
    parsed = parse_station_csv(content.encode(), "2024-01-01", "2024-01-02")

    real_preview = store.preview_backtest
    snapshot = {"inside": False}

    def slow_preview(run_id, observations):
        snapshot["inside"] = True
        # While the swap computes, a backfill completes another day.
        rows = "event_id,utc_time,magnitude\n"
        for i in range(23):
            rows += f"X{i:02d},2024-01-02T{i % 24:02d}:{i:02d}:00Z,3.0\n"
        day_csv = parse_csv(rows.encode(), "2024-01-02")
        store.backfill_day(
            1,
            "2024-01-02",
            day_csv.events,
            verify=lambda existing: verify_includes_collected(day_csv, existing),
        )
        assert store.is_ready(1)  # collection landed while swap still in flight
        return real_preview(run_id, observations)

    store.preview_backtest = slow_preview
    try:
        resp = station_upload(client, 1, content)
    finally:
        store.preview_backtest = real_preview
    assert snapshot["inside"]
    page = resp.get_data(as_text=True)
    assert "本次换表未生效" in page

    # Nothing from the rejected swap persisted; the backfill itself stayed.
    assert store.station_observations(1) == []
    assert store.backtest_results(1) == []
    assert statuses(store, 1)["2024-01-02"] == STATUS_COMPLETE

    # Retrying with the current catalog activates the table and covers the day
    # that had completed before the successful swap.  Day 1 has 23 other-day
    # pairs (sufficient); day 2 only has the single day-1 pair (insufficient).
    signature = store.completed_signature(1)
    precomputed = real_preview(1, parsed.observations)
    store.activate_station_table(1, parsed.observations, signature, precomputed=precomputed)
    rows = {r["day"]: r for r in store.backtest_results(1)}
    assert set(rows) == {"2024-01-01", "2024-01-02"}
    assert rows["2024-01-01"]["sufficient"] == 1
    assert rows["2024-01-01"]["reference_count"] == 23
    assert rows["2024-01-02"]["sufficient"] == 0
    assert rows["2024-01-02"]["reference_count"] == 1


def test_web_write_error_rolls_the_whole_swap_back(tmp_path):
    events = [ev(f"E{d}0", f"2024-01-0{d}") for d in range(1, 5)]
    client, app = make_client(tmp_path, events)
    store = app.extensions["store"]
    client.post("/runs", data={"start_date": "2024-01-01", "end_date": "2024-01-04"})
    client.post("/runs/1/collect")

    content = "station,day,event_id,magnitude\n"
    for d in range(1, 5):
        content += f"S1,2024-01-0{d},E{d}0,3.5\n"
    station_upload(client, 1, content)
    before = [dict(r) for r in store.station_observations(1)]
    assert before

    def broken_activate(run_id, observations, expected_signature, precomputed=()):
        raise RuntimeError("disk on fire")

    store.activate_station_table = broken_activate
    resp = station_upload(client, 1, content)
    assert "写入失败" in resp.get_data(as_text=True)
    assert [dict(r) for r in store.station_observations(1)] == before
    assert len(store.backtest_results(1)) == 4
