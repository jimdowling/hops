# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""Lakebase Postgres, read over the Postgres protocol with psycopg 3.

Every request of the benchmark is one prepared statement that reads by the primary key
index: the features of one customer or of `= ANY` of a batch, the newest `n` events with
`ORDER BY ts DESC LIMIT`, and the aggregates over the events from `datagen.bound(n)` on.
The filter workloads add `merchant_id < $n` to the last two, a column outside the index,
which Postgres evaluates on each row of the index range. Parameters and results are in the
binary format.

The tables are those `load_lakebase.py` creates, in the search path of the user. Where the
store is comes from the environment:

    FSBENCH_PG_HOST, FSBENCH_PG_PORT    the direct host of the compute; 5432 if unset
    FSBENCH_PG_DATABASE
    FSBENCH_PG_USER, FSBENCH_PG_PASSWORD
                                        a role and its password, or the OAuth token of an
                                        identity, which is checked only at the login
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any

import datagen
import psycopg
from psycopg.types.numeric import Int8BinaryDumper

KEY = datagen.KEY
LATEST = (
    f"SELECT {', '.join(datagen.LATEST_COLUMNS)} FROM events"
    f" WHERE {KEY} = %b ORDER BY ts DESC LIMIT %b"
)
AGGREGATE = (
    "SELECT count(*), sum(amount), min(amount), max(amount), avg(amount), sum(quantity)"
    f" FROM events WHERE {KEY} = %b AND ts >= %b"
)
FILTER_AGGREGATE = AGGREGATE + " AND merchant_id < %b"
FILTER_LATEST = (
    f"SELECT {', '.join(datagen.LATEST_COLUMNS)} FROM events"
    f" WHERE {KEY} = %b AND merchant_id < %b ORDER BY ts DESC LIMIT %b"
)


def connect() -> psycopg.Connection[tuple[Any, ...]]:
    """A connection to the database of the environment, in autocommit, over TLS."""
    connection = psycopg.connect(
        host=os.environ["FSBENCH_PG_HOST"],
        port=int(os.environ.get("FSBENCH_PG_PORT", "5432")),
        dbname=os.environ["FSBENCH_PG_DATABASE"],
        user=os.environ["FSBENCH_PG_USER"],
        password=os.environ["FSBENCH_PG_PASSWORD"],
        sslmode="require",
        autocommit=True,
    )
    # psycopg sends an int as the smallest integer type that holds it, and a statement is
    # prepared once per parameter type: as bigint, every key runs the same statement.
    connection.adapters.register_dumper(int, Int8BinaryDumper)
    return connection


class Backend:
    name = "lakebase"

    def __init__(self) -> None:
        self._connection = connect()
        # Left to choose, Postgres plans `latest` and `aggregate` again at every execution,
        # which takes as long as reading 50 events. The plan is the same either way.
        self._connection.execute("SET plan_cache_mode = force_generic_plan")
        self._cursor = self._connection.cursor(binary=True)
        self._vectors: dict[tuple[str, ...], tuple[str, str]] = {}

    def vectors(self, keys: Sequence[int], columns: Sequence[str]) -> list[tuple[Any, ...]]:
        columns = tuple(columns)
        statements = self._vectors.get(columns)
        if statements is None:
            names = ", ".join(columns)
            statements = (
                f"SELECT {names} FROM customer_features WHERE {KEY} = %b",
                f"SELECT {KEY}, {names} FROM customer_features WHERE {KEY} = ANY(%b)",
            )
            self._vectors[columns] = statements
        one, many = statements
        if len(keys) == 1:
            return self._cursor.execute(one, (keys[0],), prepare=True).fetchall()
        rows = self._cursor.execute(many, (list(keys),), prepare=True).fetchall()
        found = {row[0]: row[1:] for row in rows}
        return [found[key] for key in keys]

    def latest(self, key: int, n: int) -> list[tuple[Any, ...]]:
        return self._cursor.execute(LATEST, (key, n), prepare=True).fetchall()

    def aggregate(self, key: int, n: int) -> tuple[Any, ...]:
        [found] = self._cursor.execute(AGGREGATE, (key, datagen.bound(n)), prepare=True)
        return found

    def filter_aggregate(self, key: int, n: int, pct: int) -> tuple[Any, ...]:
        arguments = (key, datagen.bound(n), datagen.MERCHANT_BELOW[pct])
        [found] = self._cursor.execute(FILTER_AGGREGATE, arguments, prepare=True)
        # Postgres sums no rows to NULL.
        return found if found[0] else (0, 0.0, None, None, None, 0)

    def filter_latest(self, key: int, pct: int, n: int = 100) -> list[tuple[Any, ...]]:
        arguments = (key, datagen.MERCHANT_BELOW[pct], n)
        return self._cursor.execute(FILTER_LATEST, arguments, prepare=True).fetchall()

    def close(self) -> None:
        self._connection.close()
