# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""Prints the tables of README.md from the measured levels in `results/`.

    python report.py --levels 8,32,128 rondb_aws98.jsonl lakebase_aws.jsonl

Each cell is the 99th percentile of the latency in ms and, in brackets, the requests per
second. The last column is the highest throughput of any level."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from collections.abc import Sequence
from typing import Any

RESULTS = pathlib.Path(__file__).with_name("results")
Levels = dict[int, dict[str, Any]]


def read(name: str) -> dict[tuple[str, str], Levels]:
    """The levels of a result file by workload and parameters."""
    found: dict[tuple[str, str], Levels] = {}
    for line in (RESULTS / name).read_text().splitlines():
        level = json.loads(line)
        if "failed" in level:
            continue
        params = " ".join(f"{key}={value}" for key, value in level["params"].items())
        found.setdefault((level["workload"], params), {})[level["workers"]] = level
    return found


def number(value: float) -> str:
    return f"{value:,.0f}" if value >= 100 else f"{value:.1f}"


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.partition("\n\n")[0])
    parser.add_argument("files", nargs="+")
    parser.add_argument("--levels", default="1,32,128,256")
    parser.add_argument("--workloads", help="with commas; all if not given")
    given = parser.parse_args(arguments)
    levels = [int(text) for text in given.levels.split(",")]
    systems = {name.removesuffix(".jsonl"): read(name) for name in given.files}
    heads = [f"{level} client{'s' * (level > 1)}" for level in levels]
    print("| Workload | System | " + " | ".join(heads) + " | Peak requests/s |")
    print("|---" * (len(levels) + 3) + "|")
    for key in next(iter(systems.values())):
        if given.workloads and key[0] not in given.workloads.split(","):
            continue
        for name, found in systems.items():
            runs = found.get(key)
            if not runs:
                continue
            cells = [
                f"{number(runs[level]['p99_ms'])} ({runs[level]['rps']:,.0f})"
                if level in runs
                else ""
                for level in levels
            ]
            peak = max(run["rps"] for run in runs.values())
            print(f"| {' '.join(key).strip()} | {name} | {' | '.join(cells)} | {peak:,.0f} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
