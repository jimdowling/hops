# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""A system that answers from `datagen` in the calling thread, to try the driver without a
store: `driver.py --system fake`.

`FSBENCH_FAKE_MS` is the time a request takes, 1 if unset. `FSBENCH_FAKE_LIMIT`, if set, is
the number of requests under way at once in a process beyond which they queue, so that a
ramp stops gaining.
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Mapping, Sequence
from typing import Any

import datagen

_limit = int(os.environ.get("FSBENCH_FAKE_LIMIT", "0"))
_slots = threading.BoundedSemaphore(_limit) if _limit else None


class Backend:
    name = "fake"

    def __init__(self) -> None:
        self._seconds = float(os.environ.get("FSBENCH_FAKE_MS", "1")) / 1000

    def _serve(self) -> None:
        if _slots is None:
            time.sleep(self._seconds)
        else:
            with _slots:
                time.sleep(self._seconds)

    def vectors(self, keys: Sequence[int], columns: Sequence[str]) -> list[tuple[Any, ...]]:
        self._serve()
        return datagen.expected_vectors(keys, columns)

    def latest(self, key: int, n: int) -> list[tuple[Any, ...]]:
        self._serve()
        return datagen.expected_latest(key, n)

    def aggregate(self, key: int, n: int) -> tuple[Any, ...]:
        self._serve()
        return datagen.expected_aggregate(key, n)

    def filter_aggregate(self, key: int, n: int, pct: int) -> tuple[Any, ...]:
        self._serve()
        return datagen.expected_filter_aggregate(key, n, pct)

    def filter_latest(self, key: int, pct: int, n: int = 100) -> list[tuple[Any, ...]]:
        self._serve()
        return datagen.expected_filter_latest(key, pct, n)

    def insert(self, rows: Sequence[Mapping[str, Any]]) -> int:
        self._serve()
        return len(rows)

    def close(self) -> None:
        pass
