# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""Runs levels of the benchmark from several client machines at the same time.

    python fleet.py --system rondb --workloads vector --levels 384,768 --out big.jsonl \\
        --client "ssh client-1 bench/run.sh" --client "ssh client-2 bench/run.sh"

Each `--client` is a command that starts `python fleet.py --serve` on one machine, with the
environment its backend needs. The coordinator deals the workers of a level out to the
clients, lets them all start at one wall-clock time, and computes the percentiles from the
latencies of every request. The clocks of the clients have to agree to well within the
warm-up."""

from __future__ import annotations

import argparse
import array
import base64
import json
import shlex
import subprocess
import sys
import time
from collections.abc import Sequence
from datetime import datetime
from typing import Any

import driver

LEAD = 1.0


def say(message: dict[str, Any]) -> None:
    print(json.dumps(message), flush=True)


def serve() -> None:
    """Measures the levels that standard input asks for, one JSON object per line, until it
    ends. For each: `ready` or `failed`, then, once told the start, what was measured."""

    def agree() -> float:
        say({"ready": True})
        return float(json.loads(sys.stdin.readline())["start"])

    for line in iter(sys.stdin.readline, ""):
        asked = json.loads(line)
        level = driver.Level(
            asked["system"],
            asked["workload"],
            tuple(asked["params"].items()),
            asked["warmup"],
            asked["seconds"],
        )
        try:
            if asked["check"]:
                differs = driver.first_reply(level.system, level.workload, asked["params"])
                if differs:
                    raise driver.LevelError(f"the first reply differs: {differs}")
            part = driver.measure(
                level, asked["workers"], asked["processes"], asked["first"], agree
            )
        except Exception as error:  # noqa: BLE001
            say({"failed": f"{type(error).__name__}: {error}"})
            continue
        say(
            {
                "latencies": base64.b64encode(part.latencies.tobytes()).decode(),
                "rows": part.rows,
                "errors": part.errors,
                "cpu": part.cpu,
                "processes": part.processes,
                "started": part.started.isoformat(),
                "failure": part.failure,
            }
        )


class Client:
    def __init__(self, command: str) -> None:
        self._process = subprocess.Popen(
            shlex.split(command), stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
        )

    def tell(self, message: dict[str, Any]) -> None:
        assert self._process.stdin is not None
        self._process.stdin.write(json.dumps(message) + "\n")
        self._process.stdin.flush()

    def hear(self) -> dict[str, Any]:
        assert self._process.stdout is not None
        line = self._process.stdout.readline()
        if not line:
            raise driver.LevelError("a client ended")
        message = json.loads(line)
        if "failed" in message:
            raise driver.LevelError(message["failed"])
        return message

    def close(self) -> None:
        assert self._process.stdin is not None
        self._process.stdin.close()
        self._process.wait(timeout=30)


def run_level(
    clients: Sequence[Client], level: driver.Level, workers: int, processes: int, check: bool
) -> dict[str, Any]:
    """The line of one level with `workers` over all clients, at most `processes` on each."""
    first = 0
    busy = []
    for client, share in zip(clients, driver.spread(workers, len(clients)), strict=False):
        client.tell(
            {
                "system": level.system,
                "workload": level.workload,
                "params": dict(level.params),
                "warmup": level.warmup,
                "seconds": level.seconds,
                "workers": share,
                "first": first,
                "processes": processes,
                "check": check,
            }
        )
        busy.append(client)
        first += share
    for client in busy:
        client.hear()
    start = time.time() + LEAD
    for client in busy:
        client.tell({"start": start})
    parts = []
    for client in busy:
        told = client.hear()
        latencies = array.array("d")
        latencies.frombytes(base64.b64decode(told["latencies"]))
        if told["failure"]:
            print(f"    first error of {told['errors']}: {told['failure']}", file=sys.stderr)
        parts.append(
            driver.Measured(
                latencies,
                told["rows"],
                told["errors"],
                told["cpu"],
                told["processes"],
                datetime.fromisoformat(told["started"]),
                told["failure"],
            )
        )
    return driver.result(level, workers, parts) | {"clients": len(busy)}


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Runs benchmark levels from several machines.")
    parser.add_argument("--serve", action="store_true", help="be a client")
    parser.add_argument("--client", action="append", default=[], help="command of a client")
    parser.add_argument("--system")
    parser.add_argument("--workloads", default=",".join(driver.WORKLOADS))
    parser.add_argument("--params", help="only parameter sets that hold these, as JSON")
    parser.add_argument("--levels", default="24,96,192,384,768,1536")
    parser.add_argument("--processes", type=int, default=driver.MAX_PROCESSES)
    parser.add_argument("--warmup", type=float, default=driver.WARMUP)
    parser.add_argument("--seconds", type=float, default=driver.SECONDS)
    parser.add_argument("--out")
    options = parser.parse_args(arguments)
    if options.serve:
        serve()
        return 0
    if not options.client or not options.system:
        parser.error("--system and at least one --client are needed")
    wanted = json.loads(options.params) if options.params else {}
    clients = [Client(command) for command in options.client]
    clean = True
    for workload in options.workloads.split(","):
        for params in driver.WORKLOADS[workload]:
            if any(params.get(name) != value for name, value in wanted.items()):
                continue
            level = driver.Level(
                options.system, workload, tuple(params.items()), options.warmup, options.seconds
            )
            rates: list[float] = []
            for workers in (int(text) for text in options.levels.split(",")):
                line = run_level(clients, level, workers, options.processes, check=not rates)
                print(
                    f"{workload} {dict(params)} {workers}: {line['rps']:,.0f}/s"
                    f" p50 {line['p50_ms']} p99 {line['p99_ms']} ms"
                    f" errors {line['errors']} client cpu {line['client_cpu']}",
                    file=sys.stderr,
                    flush=True,
                )
                if options.out:
                    with open(options.out, "a", encoding="utf-8") as out:
                        out.write(json.dumps(line) + "\n")
                clean = clean and not line["errors"]
                rates.append(line["rps"])
                if line["errors"] or driver.flat(rates):
                    break
    for client in clients:
        client.close()
    return 0 if clean else 1


if __name__ == "__main__":
    sys.exit(main())
