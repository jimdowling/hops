# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""Runs the workloads of the feature store benchmark against one system and writes what it
measured as JSON lines, one object per level of concurrency.

    python driver.py --system rondb
    python driver.py --system fake --workloads latest,aggregate --params n=50 --seconds 2

The system is the module `backend_<name>` beside this file, which reads where its store is
from the environment. The workloads, by id and parameters:

    vector      the 64 features of one customer
    batch       the 64 features of b customers in one request
    projection  c of the 64 features of b customers
    latest      the newest n events of one entity
    aggregate   count, sum, min, max and avg over the newest n events of one entity
    filter_aggregate
                the same over those of the newest n events that a filter on a column
                outside the key keeps: pct percent of them
    filter_latest
                the newest 100 events of one entity that such a filter keeps

A level is a closed loop: each worker thread has a backend of its own, sends a request with
keys drawn at random, waits for the whole reply and sends the next. The workers are spread
over at most `--processes` processes. After a warm-up, every request that completes within
the measured seconds counts. A workload is run at rising numbers of workers until two levels
in a row gain less than 5% over the best throughput before them, or a level has an error.

Before a workload is run, one reply is compared with the rows `datagen` expects. A workload
whose reply differs, or that the system cannot run, gets one line with `failed` and no
levels. `client_cpu` is the processor time of the driver's processes in the measured seconds,
in cores.
"""

from __future__ import annotations

import argparse
import array
import json
import math
import multiprocessing
import pathlib
import queue
import random
import sys
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import backend as backends
import datagen

WORKLOADS: dict[str, tuple[dict[str, int], ...]] = {
    "vector": ({},),
    "batch": tuple({"b": b} for b in (50, 100, 250, 500)),
    "projection": tuple({"c": c, "b": b} for c in (4, 16, 64) for b in (1, 100)),
    "latest": tuple({"n": n} for n in (50, 100, 250, 500)),
    "aggregate": tuple({"n": n} for n in (50, 100, 250, 500, 1000, 10000)),
    "filter_aggregate": tuple({"n": n, "pct": pct} for n in (1000, 10000) for pct in (1, 10, 50)),
    "filter_latest": tuple({"pct": pct} for pct in (1, 10, 50)),
    "insert": tuple({"b": b} for b in (1, 10, 100)),
}
FILTER_LATEST = 100
RAMP = (1, 2, 4, 8, 16, 32, 64, 128, 256)
MAX_PROCESSES = 32
WARMUP = 5.0
SECONDS = 15.0
GAIN = 0.05

SEED = 20261225
# Seconds for the workers of a level to connect, and for a level to report after its end.
SETUP_TIMEOUT = 300.0
REPORT_TIMEOUT = 120.0


@dataclass(frozen=True)
class Level:
    """What the workers of one level run."""

    system: str
    workload: str
    params: tuple[tuple[str, int], ...]
    warmup: float
    seconds: float


class LevelError(Exception):
    """A level could not be measured: a worker failed before the warm-up, or a process of
    the driver did not report."""


def draw(workload: str, params: Mapping[str, int], rng: random.Random) -> tuple[Any, ...]:
    """The arguments of one request of a workload, with keys drawn from `rng`."""
    if workload in ("latest", "aggregate"):
        return rng.randrange(datagen.ENTITIES), params["n"]
    if workload == "filter_aggregate":
        return rng.randrange(datagen.ENTITIES), params["n"], params["pct"]
    if workload == "filter_latest":
        return rng.randrange(datagen.ENTITIES), params["pct"], FILTER_LATEST
    b = params.get("b", 1)
    if workload == "insert":
        return (datagen.new_events(rng, b),)
    if b == 1:
        keys = [rng.randrange(datagen.CUSTOMERS)]
    else:
        keys = rng.sample(range(datagen.CUSTOMERS), b)
    return keys, datagen.COLUMNS[params.get("c", 64)]


EVENT_WORKLOADS = ("latest", "aggregate", "filter_aggregate", "filter_latest")


def method(system: Any, workload: str) -> Callable[..., Any]:
    """The method of a backend that serves a workload. Raises `Unsupported` for a backend
    without it."""
    name = workload if workload in (*EVENT_WORKLOADS, "insert") else "vectors"
    send = getattr(system, name, None)
    if send is None:
        raise backends.Unsupported(f"the backend has no method {name}")
    return send


def expected(workload: str, arguments: tuple[Any, ...]) -> Any:
    if workload == "insert":
        return len(arguments[0])
    if workload in EVENT_WORKLOADS:
        return getattr(datagen, f"expected_{workload}")(*arguments)
    return datagen.expected_vectors(*arguments)


def rows_of(workload: str, arguments: tuple[Any, ...], reply: Any) -> int:
    """The rows a reply holds. Raises ValueError for a reply of another size than the
    request asked for, or of more rows than a filtered request can have, which is all that
    is checked of the replies of a level."""
    if workload == "aggregate":
        if reply[0] != arguments[1]:
            raise ValueError(f"an aggregate over {reply[0]} rows, not {arguments[1]}")
        return 1
    if workload == "filter_aggregate":
        if not 0 <= reply[0] <= arguments[1]:
            raise ValueError(f"an aggregate over {reply[0]} rows of {arguments[1]}")
        return 1
    if workload == "insert":
        if reply != len(arguments[0]):
            raise ValueError(f"{reply} rows stored, not {len(arguments[0])}")
        return reply
    if workload == "filter_latest":
        if len(reply) > arguments[2]:
            raise ValueError(f"{len(reply)} rows, more than {arguments[2]}")
        return len(reply)
    wanted = arguments[1] if workload == "latest" else len(arguments[0])
    if len(reply) != wanted:
        raise ValueError(f"{len(reply)} rows, not {wanted}")
    return wanted


def first_reply(system: str, workload: str, params: Mapping[str, int]) -> str | None:
    """Sends one request and says where its reply differs from the rows `datagen` expects,
    None when it does not. Raises what the backend raises."""
    arguments = draw(workload, params, random.Random(SEED))
    served = backends.load(system)()
    try:
        reply = method(served, workload)(*arguments)
    finally:
        served.close()
    return datagen.difference(reply, expected(workload, arguments))


def _work(
    level: Level,
    number: int,
    primed: queue.SimpleQueue[BaseException | None],
    go: threading.Event,
    origin: list[float],
    done: list[Any],
) -> None:
    """One worker thread. Puts None into `primed` once its backend has answered a first
    request, or what was raised; then, after `go`, sends requests from `origin[0]` on the
    clock of `time.perf_counter` until the level ends, and appends its counts to `done`."""
    backends.set_worker(number)
    rng = random.Random(SEED * 1_000_003 + number)
    params = dict(level.params)
    workload = level.workload
    served = None
    try:
        served = backends.load(level.system)()
        send = method(served, workload)
        arguments = draw(workload, params, rng)
        rows_of(workload, arguments, send(*arguments))
    # Whatever the client of a backend raises is what the level reports.
    except BaseException as error:  # noqa: BLE001
        primed.put(error)
        if served is not None:
            served.close()
        return
    primed.put(None)
    go.wait()
    latencies = array.array("d")
    rows = errors = 0
    failure = ""
    if origin:
        begin = origin[0] + level.warmup
        end = begin + level.seconds
        clock = time.perf_counter
        while True:
            arguments = draw(workload, params, rng)
            sent = clock()
            if sent >= end:
                break
            try:
                size = rows_of(workload, arguments, send(*arguments))
            except Exception as error:  # noqa: BLE001
                errors += 1
                failure = failure or f"{type(error).__name__}: {error}"
                time.sleep(0.01)
                continue
            answered = clock()
            if begin <= answered < end:
                latencies.append(answered - sent)
                rows += size
    served.close()
    done.append((latencies, rows, errors, failure))


def _process(
    level: Level,
    first: int,
    threads: int,
    results: Any,
    go: Any,
    start_at: Any,
) -> None:
    """One process of a level, with the workers `first` to `first + threads - 1`. Reports
    `("ready", error text or None)` when its workers are connected, waits for `go`, and
    reports `("done", latencies, rows, errors, cpu seconds, first error)`. `start_at` is
    the wall-clock time the warm-up starts at, or 0 when the level is given up."""
    primed: queue.SimpleQueue[BaseException | None] = queue.SimpleQueue()
    released = threading.Event()
    origin: list[float] = []
    done: list[Any] = []
    workers = [
        threading.Thread(
            target=_work,
            args=(level, first + offset, primed, released, origin, done),
            daemon=True,
        )
        for offset in range(threads)
    ]
    for worker in workers:
        worker.start()
    failures = [error for error in (primed.get() for _ in workers) if error is not None]
    if failures:
        results.put(("ready", f"{type(failures[0]).__name__}: {failures[0]}"))
    else:
        results.put(("ready", None))
    go.wait()
    if not failures and start_at.value:
        origin.append(time.perf_counter() + (start_at.value - time.time()))
    released.set()
    if not origin:
        for worker in workers:
            worker.join()
        return
    begin = origin[0] + level.warmup
    time.sleep(max(0.0, begin - time.perf_counter()))
    cpu = time.process_time()
    time.sleep(max(0.0, begin + level.seconds - time.perf_counter()))
    cpu = time.process_time() - cpu
    for worker in workers:
        worker.join()
    latencies = array.array("d")
    rows = errors = 0
    failure = ""
    for part, part_rows, part_errors, part_failure in done:
        latencies.extend(part)
        rows += part_rows
        errors += part_errors
        failure = failure or part_failure
    results.put(("done", latencies.tobytes(), rows, errors, cpu, failure))


def summary(latencies: Sequence[float], seconds: float) -> dict[str, Any]:
    """Throughput and latency of the requests that took `latencies` seconds each within
    `seconds`. A percentile is the smallest latency that at least that share of the
    requests stayed within. Latencies are None when there was no request."""
    ordered = sorted(latencies)
    count = len(ordered)

    def at(share: float) -> float | None:
        if not count:
            return None
        return round(ordered[max(0, math.ceil(share * count) - 1)] * 1000, 3)

    return {
        "requests": count,
        "rps": round(count / seconds, 1),
        "mean_ms": round(math.fsum(ordered) / count * 1000, 3) if count else None,
        "p50_ms": at(0.50),
        "p95_ms": at(0.95),
        "p99_ms": at(0.99),
        "max_ms": at(1.0),
    }


def spread(workers: int, max_processes: int) -> list[int]:
    """The threads of each process for a level of `workers`."""
    processes = min(workers, max_processes)
    share, extra = divmod(workers, processes)
    return [share + (position < extra) for position in range(processes)]


@dataclass(frozen=True)
class Measured:
    """What the workers of one machine did within the measured seconds of a level."""

    latencies: array.array[float]
    rows: int
    errors: int
    cpu: float
    processes: int
    started: datetime
    failure: str


def _soon() -> float:
    return time.time() + 0.2


def measure(
    level: Level,
    workers: int,
    max_processes: int = MAX_PROCESSES,
    first: int = 0,
    agree: Callable[[], float] = _soon,
) -> Measured:
    """Runs the workers `first` to `first + workers - 1` of a level. Once all are connected,
    `agree` gives the wall-clock time their warm-up starts at. Raises `LevelError` when the
    level could not be measured."""
    # Not forked: a backend may have started threads in this process for the first reply.
    context = multiprocessing.get_context("spawn")
    results = context.Queue()
    go = context.Event()
    start_at = context.Value("d", 0.0)
    threads = spread(workers, max_processes)
    children = []
    for count in threads:
        child = context.Process(
            target=_process, args=(level, first, count, results, go, start_at), daemon=True
        )
        child.start()
        children.append(child)
        first += count

    def report(timeout: float) -> tuple[Any, ...]:
        try:
            return results.get(timeout=timeout)
        except queue.Empty:
            for child in children:
                child.kill()
            raise LevelError(f"a process of the driver did not report in {timeout:g} s") from None

    failures = [text for _, text in (report(SETUP_TIMEOUT) for _ in children) if text]
    if failures:
        go.set()
        for child in children:
            child.join()
        raise LevelError(f"a worker failed before the warm-up: {failures[0]}")
    start_at.value = agree()
    lead = max(0.0, start_at.value - time.time())
    started = datetime.fromtimestamp(start_at.value + level.warmup, timezone.utc)
    go.set()

    latencies = array.array("d")
    rows = errors = 0
    cpu = 0.0
    failure = ""
    for _ in children:
        _, part, part_rows, part_errors, part_cpu, part_failure = report(
            lead + level.warmup + level.seconds + REPORT_TIMEOUT
        )
        latencies.frombytes(part)
        rows += part_rows
        errors += part_errors
        cpu += part_cpu
        failure = failure or part_failure
    for child in children:
        child.join()
    return Measured(latencies, rows, errors, cpu, len(threads), started, failure)


def result(level: Level, workers: int, parts: Sequence[Measured]) -> dict[str, Any]:
    """The line of a level whose workers ran on one machine or on several at the same time.
    The percentiles are those of all requests together."""
    latencies = array.array("d")
    for part in parts:
        latencies.extend(part.latencies)
    rows = sum(part.rows for part in parts)
    measured = summary(latencies, level.seconds)
    return {
        "system": level.system,
        "workload": level.workload,
        "params": dict(level.params),
        "workers": workers,
        "processes": sum(part.processes for part in parts),
        "seconds": level.seconds,
        "requests": measured["requests"],
        "rows": rows,
        "errors": sum(part.errors for part in parts),
        "rps": measured["rps"],
        "rows_per_s": round(rows / level.seconds, 1),
        "mean_ms": measured["mean_ms"],
        "p50_ms": measured["p50_ms"],
        "p95_ms": measured["p95_ms"],
        "p99_ms": measured["p99_ms"],
        "max_ms": measured["max_ms"],
        "client_cpu": round(sum(part.cpu for part in parts) / level.seconds, 2),
        "started": min(part.started for part in parts).isoformat(timespec="seconds"),
    }


def run_level(level: Level, workers: int, max_processes: int = MAX_PROCESSES) -> dict[str, Any]:
    """Runs one level on this machine and returns its line of the results. Raises
    `LevelError` when it could not be measured; requests that fail during it are counted in
    `errors`, and the first of them is printed to standard error."""
    part = measure(level, workers, max_processes)
    if part.failure:
        print(f"    first error of {part.errors}: {part.failure}", file=sys.stderr)
    return result(level, workers, [part])


def flat(rates: Sequence[float]) -> bool:
    """Whether a ramp with these throughputs, level by level, is over: each of its last two
    levels gained less than `GAIN` over the best throughput before it."""
    if len(rates) < 3:
        return False
    return all(
        rates[position] < max(rates[:position]) * (1 + GAIN)
        for position in (len(rates) - 2, len(rates) - 1)
    )


def ramp(
    level: Level,
    levels: Iterable[int],
    max_processes: int,
    emit: Callable[[dict[str, Any]], None],
    stop: bool = True,
) -> bool:
    """Runs a workload at each number of workers until the ramp is flat, and gives every
    line to `emit`. Returns whether every level ran without an error."""
    rates: list[float] = []
    for workers in levels:
        try:
            line = run_level(level, workers, max_processes)
        except LevelError as error:
            print(f"    {workers} workers: {error}", file=sys.stderr)
            emit(_failed(level, type(error).__name__, errors=1) | {"workers": workers})
            return False
        emit(line)
        if line["errors"]:
            return False
        rates.append(line["rps"])
        if stop and flat(rates):
            break
    return True


def _failed(level: Level, reason: str, errors: int) -> dict[str, Any]:
    """The line of a workload that was not measured. `reason` holds no text of an error,
    which can name a server."""
    return {
        "system": level.system,
        "workload": level.workload,
        "params": dict(level.params),
        "workers": 0,
        "errors": errors,
        "failed": reason,
        "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def run(
    system: str,
    selected: Mapping[str, Sequence[Mapping[str, int]]],
    levels: Sequence[int],
    emit: Callable[[dict[str, Any]], None],
    *,
    max_processes: int = MAX_PROCESSES,
    warmup: float = WARMUP,
    seconds: float = SECONDS,
    stop: bool = True,
) -> bool:
    """Checks and ramps every selected workload. Returns whether all of them were measured
    without an error."""
    clean = True
    for workload, parameter_sets in selected.items():
        for params in parameter_sets:
            level = Level(system, workload, tuple(params.items()), warmup, seconds)
            try:
                differs = first_reply(system, workload, params)
            except backends.Unsupported as error:
                print(f"{workload} {dict(params)}: not run: {error}", file=sys.stderr)
                emit(_failed(level, "unsupported", errors=0))
                continue
            except Exception as error:  # noqa: BLE001
                print(
                    f"{workload} {dict(params)}: {type(error).__name__}: {error}", file=sys.stderr
                )
                emit(_failed(level, type(error).__name__, errors=1))
                clean = False
                continue
            if differs is not None:
                print(f"{workload} {dict(params)}: the first reply {differs}", file=sys.stderr)
                emit(_failed(level, "first reply differs", errors=1))
                clean = False
                continue
            clean = ramp(level, levels, max_processes, emit, stop) and clean
    return clean


def select(workloads: Sequence[str], params: Sequence[str]) -> dict[str, list[dict[str, int]]]:
    """The parameter sets to run: of the named workloads, those that have, for each
    parameter given as `name=value`, one of the values given for it."""
    wanted: dict[str, set[int]] = {}
    for text in params:
        name, _, value = text.partition("=")
        wanted.setdefault(name, set()).add(int(value))
    selected = {}
    for workload in workloads:
        if workload not in WORKLOADS:
            raise ValueError(f"no workload {workload!r}: there are {', '.join(WORKLOADS)}")
        selected[workload] = [
            dict(each)
            for each in WORKLOADS[workload]
            if all(name not in each or each[name] in values for name, values in wanted.items())
        ]
    return selected


def _print(line: Mapping[str, Any]) -> None:
    what = f"{line['workload']} {line['params']}"
    if "failed" in line:
        print(f"{what}: {line['failed']}")
        return
    print(
        f"{what} {line['workers']} workers in {line['processes']} processes: "
        f"{line['rps']:,.0f} requests/s, {line['rows_per_s']:,.0f} rows/s, "
        f"p50 {line['p50_ms']} ms, p99 {line['p99_ms']} ms, "
        f"{line['errors']} errors, client {line['client_cpu']} cores"
    )


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.partition("\n\n")[0])
    parser.add_argument("--system", required=True, help="the module backend_<system>")
    parser.add_argument("--workloads", default=",".join(WORKLOADS), help="ids, with commas")
    parser.add_argument("--params", default="", help="such as n=50,n=100 or b=100,c=4")
    parser.add_argument("--levels", default=",".join(map(str, RAMP)), help="workers per level")
    parser.add_argument("--processes", type=int, default=MAX_PROCESSES, help="at most")
    parser.add_argument("--warmup", type=float, default=WARMUP, help="seconds")
    parser.add_argument("--seconds", type=float, default=SECONDS, help="measured per level")
    parser.add_argument("--every-level", action="store_true", help="do not stop a flat ramp")
    parser.add_argument("--out", help="default: results/<system>.jsonl beside this file")
    given = parser.parse_args(arguments)

    sys.stdout.reconfigure(line_buffering=True)
    selected = select(given.workloads.split(","), [p for p in given.params.split(",") if p])
    out = pathlib.Path(
        given.out or pathlib.Path(__file__).parent / "results" / f"{given.system}.jsonl"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as file:

        def emit(line: dict[str, Any]) -> None:
            file.write(json.dumps(line) + "\n")
            file.flush()
            _print(line)

        clean = run(
            given.system,
            selected,
            [int(workers) for workers in given.levels.split(",")],
            emit,
            max_processes=given.processes,
            warmup=given.warmup,
            seconds=given.seconds,
            stop=not given.every_level,
        )
    return 0 if clean else 1


if __name__ == "__main__":
    sys.exit(main())
