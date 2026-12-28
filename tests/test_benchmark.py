# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""The parts of the feature store benchmark that every system shares, under
benchmarks/feature_store: the data, and the driver run against a backend that answers from
the data instead of a store."""

import json
import pathlib
import random
import subprocess
import sys
import zlib
from datetime import datetime, timedelta

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "benchmarks" / "feature_store"))

import backend
import backend_rondb
import datagen
import driver
import report

LINE = {
    "system",
    "workload",
    "params",
    "workers",
    "processes",
    "seconds",
    "requests",
    "rows",
    "errors",
    "rps",
    "rows_per_s",
    "mean_ms",
    "p50_ms",
    "p95_ms",
    "p99_ms",
    "max_ms",
    "client_cpu",
    "started",
}

# Fails every request after the one that opens its connection.
FLAKY = """
import backend_fake


class Backend(backend_fake.Backend):
    name = "flaky"

    def __init__(self):
        super().__init__()
        self.calls = 0

    def vectors(self, keys, columns):
        self.calls += 1
        if self.calls > 1:
            raise RuntimeError("no answer from store.example.com")
        return super().vectors(keys, columns)
"""
UNREACHABLE = """
class Backend:
    def __init__(self):
        raise ConnectionError("cannot reach store.example.com")
"""
REVERSED = """
import backend
import backend_rondb
import backend_fake


class Backend(backend_fake.Backend):
    def vectors(self, keys, columns):
        return super().vectors(keys, columns)[::-1]

    def latest(self, key, n):
        raise backend.Unsupported("this store keeps no order")
"""
# Written before the filter workloads.
OLDER = """
import backend_fake


class Backend:
    name = "older"

    def __init__(self):
        fake = backend_fake.Backend()
        self.vectors, self.latest, self.aggregate = fake.vectors, fake.latest, fake.aggregate

    def close(self):
        pass
"""
SOURCES = {"flaky": FLAKY, "unreachable": UNREACHABLE, "reversed": REVERSED, "older": OLDER}


@pytest.fixture
def systems(tmp_path, monkeypatch):
    """Backends that go wrong, as modules that the driver's processes can import too."""
    for name, source in SOURCES.items():
        (tmp_path / f"backend_{name}.py").write_text(source, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("FSBENCH_FAKE_MS", "5")


def level(system, workload="vector", warmup=0.1, seconds=0.4, **params):
    return driver.Level(system, workload, tuple(params.items()), warmup, seconds)


class TestData:
    def test_a_customer_row_has_its_key_and_64_features_of_three_types(self):
        row = datagen.customer_row(123_456)

        assert len(row) == len(datagen.CUSTOMER_COLUMNS) == 65 and row[0] == 123_456
        assert [type(value) for value in row[1:]] == [float] * 40 + [int] * 16 + [str] * 8
        assert all(16 <= len(text) <= 32 and text.isascii() for text in row[57:])
        assert all(abs(number) < 2**53 for number in row[41:57])
        assert all(round(number, 3) == number for number in row[1:41])

    def test_the_rows_are_the_same_wherever_they_are_generated(self):
        customers = [datagen.customer_row(i) for i in (0, 1, 123_456, 999_999)]
        events = [datagen.event_row(i, j) for i in (0, 1_999) for j in (0, 1, 9_999)]

        assert zlib.crc32(repr(customers).encode()) == 939342707
        assert zlib.crc32(repr(events).encode()) == 2600817976
        assert datagen.event_row(3, 5) == (
            3,
            datetime(2026, 11, 30, 23, 55),
            6253.75,
            5,
            87,
            "utilities",
        )

    def test_the_events_of_an_entity_go_back_a_minute_each_from_the_newest(self):
        events = list(datagen.event_rows(7, 8))

        assert len(events) == datagen.EVENTS_PER_ENTITY == 10_000
        assert events == sorted(events, key=lambda event: event[:2])
        assert events[-1][1] == datagen.NEWEST
        assert events[0][1] == datagen.NEWEST - timedelta(minutes=9_999)
        assert all(len(event[5]) <= 16 and event[2] * 4 == int(event[2] * 4) for event in events)
        for n in (1, 50, 10_000):
            assert sum(event[1] >= datagen.bound(n) for event in events) == n

    def test_the_loaders_get_the_rows_in_key_order(self):
        assert [row[0] for row in datagen.customer_rows(5, 8)] == [5, 6, 7]
        assert next(datagen.event_rows(2, 3)) == datagen.event_row(2, 9_999)

    def test_a_projection_has_the_types_in_the_proportion_of_the_row(self):
        def kinds(columns):
            return [
                sum(name.startswith(prefix) for name in columns) for prefix in ("f_d", "f_i", "f_s")
            ]

        assert {c: kinds(columns) for c, columns in datagen.COLUMNS.items()} == {
            4: [2, 1, 1],
            16: [10, 4, 2],
            64: [40, 16, 8],
        }
        for columns in datagen.COLUMNS.values():
            assert sorted(columns, key=datagen.FEATURES.index) == list(columns)

    def test_the_expected_replies(self):
        row = datagen.customer_row(42)
        events = [datagen.event_row(9, j) for j in range(100)]
        amounts = [event[2] for event in events]

        assert datagen.expected_vectors([42, 3], ["f_i00", "f_d01"]) == [
            (row[41], row[2]),
            (datagen.customer_row(3)[41], datagen.customer_row(3)[2]),
        ]
        assert datagen.expected_latest(9, 3) == [
            (event[1], event[2], event[3], event[5]) for event in events[:3]
        ]
        assert datagen.expected_aggregate(9, 100) == (
            100,
            sum(amounts),
            min(amounts),
            max(amounts),
            sum(amounts) / 100,
            sum(event[3] for event in events),
        )

    def test_the_expected_replies_of_the_filters(self):
        events = [datagen.event_row(9, j) for j in range(datagen.EVENTS_PER_ENTITY)]
        tenth = [event for event in events[:1000] if event[4] < 500]
        amounts = [event[2] for event in tenth]

        assert datagen.MERCHANT_BELOW == {1: 50, 10: 500, 50: 2500}
        assert 60 < len(tenth) < 140
        assert datagen.expected_filter_aggregate(9, 1000, 10) == (
            len(tenth),
            sum(amounts),
            min(amounts),
            max(amounts),
            sum(amounts) / len(tenth),
            sum(event[3] for event in tenth),
        )
        assert datagen.expected_filter_aggregate(9, 1, 1) == (0, 0.0, None, None, None, 0)
        half = [(event[1], event[2], event[3], event[5]) for event in events if event[4] < 2500]
        assert datagen.expected_filter_latest(9, 50) == half[:100]
        assert datagen.expected_filter_latest(9, 10, n=3) == [
            (event[1], event[2], event[3], event[5]) for event in tenth[:3]
        ]
        # An entity has about a hundred events of one percent of the merchants.
        few = [event for event in events if event[4] < 50]
        assert len(datagen.expected_filter_latest(9, 1, n=10_000)) == len(few) < 200

    def test_where_a_reply_differs(self):
        expected = datagen.expected_latest(1, 3)

        assert datagen.difference([list(row) for row in expected], expected) is None
        assert datagen.difference(expected[::-1], expected).startswith("at 0: at 0: got")
        assert datagen.difference(expected[:2], expected) == "got 2 values where 3 were expected"
        assert datagen.difference((2, 0.1 + 0.2), (2.0, 0.3)) is None
        assert datagen.difference((2, 0.31), (2, 0.3)) == "at 1: got 0.31 where 0.3 was expected"
        assert datagen.difference(None, (1,)) == "got a NoneType where 1 values were expected"


class TestRequests:
    def test_the_parameter_sets_of_the_workloads(self):
        assert {name: len(sets) for name, sets in driver.WORKLOADS.items()} == {
            "vector": 1,
            "batch": 4,
            "projection": 6,
            "latest": 4,
            "aggregate": 6,
            "filter_aggregate": 6,
            "filter_latest": 3,
            "insert": 3,
        }
        assert driver.select(["filter_aggregate", "filter_latest"], ["n=1000", "pct=10"]) == {
            "filter_aggregate": [{"n": 1000, "pct": 10}],
            "filter_latest": [{"pct": 10}],
        }
        assert driver.select(["latest", "vector"], ["n=50", "n=500"]) == {
            "latest": [{"n": 50}, {"n": 500}],
            "vector": [{}],
        }
        assert driver.select(["projection"], ["c=4", "b=100"]) == {
            "projection": [{"c": 4, "b": 100}]
        }
        with pytest.raises(ValueError, match="no workload 'scan'"):
            driver.select(["scan"], [])

    def test_keys_are_drawn_from_the_generator_and_distinct_in_a_batch(self):
        keys, columns = driver.draw("batch", {"b": 500}, random.Random(1))
        again, _ = driver.draw("batch", {"b": 500}, random.Random(1))

        assert keys == again and len(set(keys)) == 500 and columns == datagen.FEATURES
        assert all(0 <= key < datagen.CUSTOMERS for key in keys)
        assert (
            driver.draw("projection", {"c": 4, "b": 1}, random.Random(1))[1] == datagen.COLUMNS[4]
        )
        key, n = driver.draw("aggregate", {"n": 250}, random.Random(1))
        assert 0 <= key < datagen.ENTITIES and n == 250
        entity = random.Random(1).randrange(datagen.ENTITIES)
        assert driver.draw("filter_aggregate", {"n": 1000, "pct": 10}, random.Random(1)) == (
            entity,
            1000,
            10,
        )
        assert driver.draw("filter_latest", {"pct": 50}, random.Random(1)) == (entity, 50, 100)

    def test_a_reply_of_another_size_is_an_error(self):
        assert driver.rows_of("batch", ([1, 2], ["f_d00"]), [(0.5,), (1.5,)]) == 2
        assert driver.rows_of("latest", (1, 3), [(), (), ()]) == 3
        assert driver.rows_of("aggregate", (1, 50), (50, 1.0, 1.0, 1.0, 1.0, 7)) == 1
        with pytest.raises(ValueError, match="1 rows, not 2"):
            driver.rows_of("batch", ([1, 2], ["f_d00"]), [(0.5,)])
        with pytest.raises(ValueError, match="over 10000 rows, not 50"):
            driver.rows_of("aggregate", (1, 50), (10_000, 1.0, 1.0, 1.0, 1.0, 7))

    def test_a_filtered_reply_may_be_smaller_but_not_larger(self):
        assert driver.rows_of("filter_aggregate", (1, 1000, 10), (97, 1.0, 1.0, 1.0, 1.0, 7)) == 1
        assert driver.rows_of("filter_aggregate", (1, 1000, 1), (0, 0.0, None, None, None, 0)) == 1
        assert driver.rows_of("filter_latest", (1, 1, 100), [()] * 93) == 93
        assert driver.rows_of("filter_latest", (1, 50, 100), [()] * 100) == 100
        with pytest.raises(ValueError, match="over 1001 rows of 1000"):
            driver.rows_of("filter_aggregate", (1, 1000, 50), (1001, 1.0, 1.0, 1.0, 1.0, 7))
        with pytest.raises(ValueError, match="101 rows, more than 100"):
            driver.rows_of("filter_latest", (1, 50, 100), [()] * 101)

    def test_the_fake_backend_gives_the_expected_first_reply_of_every_workload(self, systems):
        for workload, sets in driver.WORKLOADS.items():
            assert driver.first_reply("fake", workload, sets[-1]) is None

    def test_a_first_reply_in_another_order_is_told(self, systems):
        assert "at 0: at 0: got" in driver.first_reply("reversed", "batch", {"b": 3})


class TestStatistics:
    def test_throughput_and_percentiles(self):
        measured = driver.summary([n / 1000 for n in range(100, 0, -1)], seconds=4.0)

        assert measured == {
            "requests": 100,
            "rps": 25.0,
            "mean_ms": 50.5,
            "p50_ms": 50.0,
            "p95_ms": 95.0,
            "p99_ms": 99.0,
            "max_ms": 100.0,
        }
        assert driver.summary([0.002], seconds=1.0)["p99_ms"] == 2.0
        assert driver.summary([], seconds=1.0) == {
            "requests": 0,
            "rps": 0.0,
            "mean_ms": None,
            "p50_ms": None,
            "p95_ms": None,
            "p99_ms": None,
            "max_ms": None,
        }

    def test_workers_are_spread_over_the_processes(self):
        assert driver.spread(1, 32) == [1]
        assert driver.spread(32, 32) == [1] * 32
        assert driver.spread(256, 32) == [8] * 32
        assert driver.spread(5, 2) == [3, 2]

    def test_a_ramp_is_flat_after_two_levels_that_gain_under_five_percent(self):
        assert not driver.flat([100.0, 104.0])
        assert driver.flat([100.0, 104.0, 103.0])
        assert driver.flat([100.0, 200.0, 205.0, 209.0])
        assert not driver.flat([100.0, 200.0, 205.0, 230.0])
        # The gain is over the best level, not over the level before.
        assert driver.flat([100.0, 200.0, 150.0, 190.0])
        assert not driver.flat([100.0, 200.0, 150.0, 211.0])


class TestLevels:
    def test_a_level_counts_the_requests_of_its_measured_seconds(self, systems):
        line = driver.run_level(level("fake", "batch", b=50), workers=3, max_processes=2)

        assert set(line) == LINE
        assert (line["system"], line["workload"], line["params"]) == ("fake", "batch", {"b": 50})
        assert (line["workers"], line["processes"], line["seconds"]) == (3, 2, 0.4)
        assert line["errors"] == 0 and line["rows"] == 50 * line["requests"]
        # Three workers that each wait 5 ms for a reply.
        assert 0.4 * 600 * 0.4 < line["requests"] <= 0.4 * 600
        assert line["rps"] == pytest.approx(line["requests"] / 0.4, abs=0.05)
        assert 5 <= line["p50_ms"] <= line["p95_ms"] <= line["p99_ms"] <= line["max_ms"]
        assert 0 <= line["client_cpu"] < 2
        assert datetime.fromisoformat(line["started"]).utcoffset() == timedelta(0)

    def test_a_ramp_stops_when_more_workers_gain_nothing(self, systems, monkeypatch):
        monkeypatch.setenv("FSBENCH_FAKE_LIMIT", "1")
        lines = []

        clean = driver.ramp(level("fake", "aggregate", n=50), (1, 2, 4, 8, 16), 1, lines.append)

        assert clean and [line["workers"] for line in lines] == [1, 2, 4]
        assert all(line["rows"] == line["requests"] > 0 for line in lines)

    def test_failed_requests_are_counted_and_end_the_ramp(self, systems, capsys):
        lines = []

        clean = driver.ramp(level("flaky"), (2, 4), 2, lines.append)

        assert not clean and len(lines) == 1
        assert lines[0]["requests"] == 0 and lines[0]["errors"] > 2 and lines[0]["p50_ms"] is None
        assert "store.example.com" in capsys.readouterr().err
        assert "example" not in json.dumps(lines)

    def test_a_level_whose_workers_cannot_connect_is_not_measured(self, systems):
        with pytest.raises(driver.LevelError, match="ConnectionError: cannot reach"):
            driver.run_level(level("unreachable"), workers=2)

    def test_the_lines_of_a_run_are_written_as_json(self, systems, tmp_path, capsys):
        out = tmp_path / "results" / "fake.jsonl"
        arguments = ["--warmup", "0.1", "--seconds", "0.3", "--levels", "1", "--out", str(out)]

        status = driver.main(
            ["--system", "fake", "--workloads", "vector,aggregate", *arguments, "--params", "n=50"]
        )
        lines = [json.loads(text) for text in out.read_text(encoding="utf-8").splitlines()]

        assert status == 0 and [set(line) for line in lines] == [LINE, LINE]
        assert [(line["workload"], line["params"]) for line in lines] == [
            ("vector", {}),
            ("aggregate", {"n": 50}),
        ]
        assert "aggregate {'n': 50} 1 workers in 1 processes" in capsys.readouterr().out

    def test_a_workload_that_cannot_be_run_gets_a_line_that_says_so(
        self, systems, tmp_path, capsys
    ):
        lines = []
        selected = {"batch": [{"b": 50}], "latest": [{"n": 50}], "aggregate": [{"n": 50}]}

        clean = driver.run("reversed", selected, [1], lines.append, warmup=0.1, seconds=0.2)
        unreachable = driver.run("unreachable", {"vector": [{}]}, [1], lines.append)

        assert not clean and not unreachable
        assert [(line["workload"], line.get("failed"), line["errors"]) for line in lines] == [
            ("batch", "first reply differs", 1),
            ("latest", "unsupported", 0),
            ("aggregate", None, 0),
            ("vector", "ConnectionError", 1),
        ]
        assert lines[0]["workers"] == 0 and "example" not in json.dumps(lines)
        assert "this store keeps no order" in capsys.readouterr().err

    def test_a_backend_without_the_filter_methods_runs_the_other_workloads(self, systems, capsys):
        lines = []
        selected = {"filter_aggregate": [{"n": 1000, "pct": 1}], "filter_latest": [{"pct": 1}]}

        clean = driver.run(
            "older", {**selected, "latest": [{"n": 50}]}, [1], lines.append, warmup=0.1, seconds=0.2
        )

        assert clean
        assert [(line["workload"], line.get("failed"), line["errors"]) for line in lines] == [
            ("filter_aggregate", "unsupported", 0),
            ("filter_latest", "unsupported", 0),
            ("latest", None, 0),
        ]
        assert "the backend has no method filter_latest" in capsys.readouterr().err

    def test_the_filter_workloads_are_measured_like_the_others(self, systems):
        aggregate = driver.run_level(level("fake", "filter_aggregate", n=1000, pct=10), workers=2)
        latest = driver.run_level(level("fake", "filter_latest", pct=50), workers=2)

        assert set(aggregate) == set(latest) == LINE
        assert aggregate["params"] == {"n": 1000, "pct": 10} and latest["params"] == {"pct": 50}
        assert aggregate["errors"] == 0 and aggregate["rows"] == aggregate["requests"] > 0
        assert latest["errors"] == 0 and latest["rows"] == 100 * latest["requests"] > 0


def test_a_backend_learns_the_number_of_its_worker():
    assert backend.worker() == 0
    backend.set_worker(5)
    assert backend.worker() == 5
    backend.set_worker(0)
    assert backend.load("fake").name == "fake"


def test_a_rondb_worker_connects_to_the_host_and_port_of_its_number(tmp_path, monkeypatch):
    asked = []
    monkeypatch.setattr(
        backend_rondb.hops, "connect", lambda host, *_, port, **__: asked.append((host, port))
    )
    password = tmp_path / "password"
    password.write_text("secret")
    monkeypatch.setenv("FSBENCH_RONDB_HOSTS", "one.example.com:4416,two.example.com")
    monkeypatch.setenv("FSBENCH_RONDB_USER", "reader")
    monkeypatch.setenv("FSBENCH_RONDB_PASSWORD_FILE", str(password))
    for worker in range(3):
        backend_rondb.connect(worker)
    assert asked == [("one.example.com", 4416), ("two.example.com", 4406)] + asked[:1]


def test_a_fleet_measures_a_level_as_one(tmp_path):
    out = tmp_path / "fleet.jsonl"
    script = pathlib.Path(driver.__file__).with_name("fleet.py")
    client = f"{sys.executable} {script} --serve"
    ended = subprocess.run(
        [sys.executable, str(script), "--system", "fake", "--workloads", "vector"]
        + ["--levels", "1,5", "--processes", "2", "--warmup", "0.1", "--seconds", "0.4"]
        + ["--out", str(out), "--client", client, "--client", client],
        timeout=60,
        check=False,
    )
    one, five = (json.loads(line) for line in out.read_text().splitlines())
    assert ended.returncode == 0
    assert (one["workers"], one["clients"], one["processes"]) == (1, 1, 1)
    assert (five["workers"], five["clients"], five["processes"]) == (5, 2, 4)
    assert five["errors"] == 0
    assert five["requests"] > one["requests"] > 0
    assert one["p50_ms"] <= one["p99_ms"] <= one["max_ms"]


def report_line(workload, workers, rps=100.0, errors=0, **more):
    line = {"workload": workload, "params": {}, "workers": workers, "errors": errors}
    return line | {"rps": rps, "p99_ms": 2.0 if rps else None} | more


def write_results(folder, name, *lines):
    (folder / name).write_text("".join(json.dumps(line) + "\n" for line in lines))


@pytest.fixture
def results(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "RESULTS", tmp_path)
    return tmp_path


def test_the_report_shows_failed_levels_and_leaves_them_out_of_the_peak(results, capsys):
    failed = {"params": {}, "workers": 0, "errors": 1, "failed": "ConnectionError"}
    write_results(
        results,
        "one.jsonl",
        report_line("vector", 1),
        report_line("vector", 32, rps=900.0, errors=3),
        report_line("vector", 64, rps=0.0, errors=7),
        failed | {"workload": "vector", "workers": 128},
        failed | {"workload": "batch"},
    )
    write_results(results, "two.jsonl", report_line("latest", 1, rps=50.0))

    assert report.main(["--levels", "1,32,64", "one.jsonl", "two.jsonl"]) == 0

    assert capsys.readouterr().out.splitlines()[2:] == [
        "| vector | one | 2.0 (100) | 2.0 (900), 3 errors | failed | 100 |",
        "| batch | one |  |  |  | failed |",
        "| latest | two | 2.0 (50) |  |  | 50 |",
        "",
        "Levels that failed or had errors:",
        "",
        "- vector, one, 32 clients: 3 errors",
        "- vector, one, 64 clients: 7 errors",
        "- vector, one, 128 clients: failed: ConnectionError",
        "- batch, one: failed: ConnectionError",
    ]


def test_the_report_keeps_layouts_apart_and_refuses_a_level_measured_twice(results, capsys):
    lines = [report_line("vector", 1, layout="a"), report_line("vector", 1, 200.0, layout="b")]
    write_results(results, "layouts.jsonl", *lines)
    write_results(results, "twice.jsonl", *lines, lines[0])

    assert report.main(["--levels", "1", "layouts.jsonl"]) == 0
    assert capsys.readouterr().out.splitlines()[2:] == [
        "| vector | layouts a | 2.0 (100) | 100 |",
        "| vector | layouts b | 2.0 (200) | 200 |",
    ]
    with pytest.raises(SystemExit):
        report.main(["twice.jsonl"])
    assert "twice.jsonl has vector with 1 clients twice" in capsys.readouterr().err
