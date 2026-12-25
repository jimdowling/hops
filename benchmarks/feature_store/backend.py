# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""What the benchmark driver asks of a system under test.

A system is a module `backend_<name>` beside this one with a class `Backend` that has the
methods below. `load(name)` gives that class.
"""

from __future__ import annotations

import importlib
import threading
from collections.abc import Mapping, Sequence
from typing import Any, Protocol


class Unsupported(Exception):
    """Raised by a backend for a workload its system cannot run. The driver reports the
    workload as not run and goes on with the next."""


class Backend(Protocol):
    """One instance per worker thread. The constructor takes no arguments, opens the
    connection and prepares what it can; it reads its settings from `os.environ`.

    A method returns when the whole reply is decoded into Python values: `int`, `float`,
    `str`, and `datetime` in UTC without a zone.

    A backend may be without `filter_aggregate`, `filter_latest` and `insert`: the driver then
    reports their workloads as not run.
    """

    name: str

    def vectors(self, keys: Sequence[int], columns: Sequence[str]) -> list[tuple[Any, ...]]:
        """The named columns of each key, one tuple per key in the order of `keys`. The
        keys of a call are distinct."""

    def latest(self, key: int, n: int) -> list[tuple[Any, ...]]:
        """`(ts, amount, quantity, category)` of the newest `n` events, newest first."""

    def aggregate(self, key: int, n: int) -> tuple[Any, ...]:
        """`(count, sum_amount, min_amount, max_amount, avg_amount, sum_quantity)` over the
        newest `n` events: those with `ts >= datagen.bound(n)`."""

    def filter_aggregate(self, key: int, n: int, pct: int) -> tuple[Any, ...]:
        """As `aggregate`, over those of the newest `n` events whose `merchant_id` is below
        `datagen.MERCHANT_BELOW[pct]`. The store reads the `n` events by the index of the
        key and filters them itself. When none is left, the count and the sums are 0 and
        the minimum, maximum and average None."""

    def filter_latest(self, key: int, pct: int, n: int = 100) -> list[tuple[Any, ...]]:
        """`(ts, amount, quantity, category)` of the newest `n` events whose `merchant_id`
        is below `datagen.MERCHANT_BELOW[pct]`, newest first, filtered by the store. Fewer
        than `n` when the entity has fewer."""

    def insert(self, rows: Sequence[Mapping[str, Any]]) -> int:
        """Stores new events, as `datagen.new_events` makes them, and returns how many. They
        go to a table of their own, which the other workloads do not read."""

    def close(self) -> None: ...


_worker = threading.local()


def set_worker(number: int) -> None:
    """Called by the driver in a worker thread before it makes the thread's backend."""
    _worker.number = number


def worker() -> int:
    """The number of the calling worker thread among all workers of a level, from 0: what a
    backend with several servers spreads its connections by. 0 outside a level."""
    return getattr(_worker, "number", 0)


def load(name: str) -> type[Backend]:
    """The class `Backend` of the module `backend_<name>`."""
    return importlib.import_module(f"backend_{name}").Backend
