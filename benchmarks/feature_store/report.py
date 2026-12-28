# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""Prints the measured levels in `results/` as a table.

    python report.py --levels 8,32,128 rondb_aws98.jsonl lakebase_aws.jsonl

Each cell is the 99th percentile of the latency in ms and, in brackets, the requests per
second. The last column is the highest throughput of any level without an error. Levels
that failed or had errors are listed below the table, whether `--levels` names them or not.
A file with several thread layouts gets a row for each. A file that holds a level twice is
refused."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from collections.abc import Sequence
from typing import Any

RESULTS = pathlib.Path(__file__).with_name("results")
Levels = dict[int, dict[str, Any]]
Workloads = dict[str, Levels]


def read(name: str) -> dict[str, Workloads]:
    """The levels of a result file by system, which is the name of the file and the layout
    if its lines have one, and by workload with its parameters. A workload that was not
    started has its failure as level 0. Raises ValueError for a level that is there twice."""
    systems: dict[str, Workloads] = {}
    for line in (RESULTS / name).read_text(encoding="utf-8").splitlines():
        level = json.loads(line)
        system = " ".join([name.removesuffix(".jsonl"), *filter(None, [level.get("layout")])])
        params = [f"{key}={value}" for key, value in level["params"].items()]
        workload = " ".join([level["workload"], *params])
        levels = systems.setdefault(system, {}).setdefault(workload, {})
        if level["workers"] in levels:
            raise ValueError(f"{name} has {workload} with {level['workers']} clients twice")
        levels[level["workers"]] = level
    return systems


def problem(level: dict[str, Any]) -> str | None:
    """What went wrong in a level, None if nothing did."""
    if "failed" in level:
        return f"failed: {level['failed']}"
    return f"{level['errors']} errors" if level["errors"] else None


def number(value: float) -> str:
    return f"{value:,.0f}" if value >= 100 else f"{value:.1f}"


def cell(level: dict[str, Any] | None) -> str:
    if level is None:
        return ""
    if "failed" in level or level["p99_ms"] is None:
        return "failed"
    text = f"{number(level['p99_ms'])} ({level['rps']:,.0f})"
    return f"{text}, {level['errors']} errors" if level["errors"] else text


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.partition("\n\n")[0])
    parser.add_argument("files", nargs="+")
    parser.add_argument("--levels", default="1,32,128,256")
    parser.add_argument("--workloads", help="with commas; all if not given")
    given = parser.parse_args(arguments)
    levels = [int(text) for text in given.levels.split(",")]
    systems: dict[str, Workloads] = {}
    try:
        for name in given.files:
            systems |= read(name)
    except ValueError as error:
        parser.error(str(error))
    # Of every file, in the order they are first seen.
    workloads = dict.fromkeys(workload for found in systems.values() for workload in found)
    heads = [f"{level} client{'s' * (level > 1)}" for level in levels]
    print("| Workload | System | " + " | ".join(heads) + " | Peak requests/s |")
    print("|---" * (len(levels) + 3) + "|")
    problems = []
    for workload in workloads:
        if given.workloads and workload.split()[0] not in given.workloads.split(","):
            continue
        for system, found in systems.items():
            runs = found.get(workload)
            if not runs:
                continue
            cells = [cell(runs.get(level)) for level in levels]
            peak = max((run["rps"] for run in runs.values() if not problem(run)), default=None)
            cells.append("failed" if peak is None else f"{peak:,.0f}")
            print(f"| {workload} | {system} | {' | '.join(cells)} |")
            for workers, run in runs.items():
                if text := problem(run):
                    where = f", {workers} clients" if workers else ""
                    problems.append(f"- {workload}, {system}{where}: {text}")
    if problems:
        print("\nLevels that failed or had errors:\n\n" + "\n".join(problems))
    return 0


if __name__ == "__main__":
    sys.exit(main())
