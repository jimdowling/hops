# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""RonDB, read through its REST server with feature views of `hops`.

Every request of the benchmark is one read of a feature view: `get_feature_vector` or
`get_feature_vectors` of a view over `customer_features` with the columns asked for, of a
view that collects the newest `n` events, or of a view that aggregates the events from
`datagen.bound(n)` on. The filtered workloads are the same two views with a filter on
`merchant_id` in their query. The collect and the aggregate are RonSQL statements that the
REST server runs, with the filter in them; the vectors are reads by primary key.

The tables are those `load_rondb.py` creates. Where the store is comes from the environment:

    FSBENCH_RONDB_HOSTS          REST servers, with commas, each a host or host:port; the
                                 workers are dealt out to them
    FSBENCH_RONDB_PORT           of a host without a port, 4406 if unset
    FSBENCH_RONDB_DATABASE       fsbench if unset
    FSBENCH_RONDB_USER, FSBENCH_RONDB_PASSWORD_FILE
                                 a MySQL user, and a file that holds its password
    FSBENCH_RONDB_INGEST         the table `insert` writes, fsbench_write.events if unset
    FSBENCH_RONDB_CA_FILE        the certificate authority of the servers, if a private one
"""

from __future__ import annotations

import os
import pathlib
from collections.abc import Mapping, Sequence
from typing import Any

import backend
import datagen

import hops

KEY = datagen.KEY
MYSQL_TYPES = {"timestamp(3)": "datetime(3)"}
INGEST = {**datagen.EVENT_COLUMNS, "event_id": "bigint"}
AGGREGATES = {"*": ["count"], "amount": ["sum", "min", "max", "avg"], "quantity": ["sum"]}
AGGREGATE_ORDER = (
    "count",
    "amount_sum",
    "amount_min",
    "amount_max",
    "amount_avg",
    "quantity_sum",
)


def connect(worker: int = 0) -> hops.Connection:
    """A connection to the REST server of a worker, as the environment describes it."""
    hosts = os.environ["FSBENCH_RONDB_HOSTS"].split(",")
    host, _, port = hosts[worker % len(hosts)].partition(":")
    return hops.connect(
        host,
        os.environ["FSBENCH_RONDB_USER"],
        pathlib.Path(os.environ["FSBENCH_RONDB_PASSWORD_FILE"]).read_text().strip(),
        os.environ.get("FSBENCH_RONDB_DATABASE", "fsbench"),
        port=int(port or os.environ.get("FSBENCH_RONDB_PORT", "4406")),
        ca_file=os.environ.get("FSBENCH_RONDB_CA_FILE"),
    )


def tables(connection: hops.Connection) -> tuple[hops.Table, hops.Table]:
    """`customer_features` and `events`, declared from `datagen`: nothing is asked of the
    server."""

    def declared(columns: dict[str, str]) -> dict[str, str]:
        return {name: MYSQL_TYPES.get(kind, kind) for name, kind in columns.items()}

    customers = connection.table(
        "customer_features", schema=declared(datagen.CUSTOMER_COLUMNS), primary_key=[KEY]
    )
    events = connection.table(
        "events",
        schema=declared(datagen.EVENT_COLUMNS),
        primary_key=list(datagen.EVENT_KEY),
        event_time="ts",
    )
    return customers, events


class Backend:
    name = "rondb"

    def __init__(self) -> None:
        self._connection = connect(backend.worker())
        self._customers, self._events = tables(self._connection)
        self._ingest: hops.Table | None = None
        self._vectors: dict[tuple[str, ...], hops.FeatureView] = {}
        self._latest: dict[tuple[int, int | None], hops.FeatureView] = {}
        self._aggregate: dict[tuple[int, int | None], tuple[hops.FeatureView, list[int]]] = {}

    def vectors(self, keys: Sequence[int], columns: Sequence[str]) -> list[tuple[Any, ...]]:
        columns = tuple(columns)
        view = self._vectors.get(columns)
        if view is None:
            view = self._connection.create_feature_view(
                f"customer_features_{len(columns)}", self._customers.select(list(columns)), 1
            )
            self._vectors[columns] = view
        if len(keys) == 1:
            return [tuple(view.get_feature_vector({KEY: keys[0]}))]
        return [tuple(vector) for vector in view.get_feature_vectors([{KEY: key} for key in keys])]

    def _newest(self, key: int, n: int, pct: int | None) -> list[tuple[Any, ...]]:
        """The newest `n` events of an entity, of those under the filter of `pct` if given."""
        view = self._latest.get((n, pct))
        if view is None:
            events = self._events
            query = events.select(["amount", "quantity", "category"])
            if pct is not None:
                query = query.filter(events.merchant_id < datagen.MERCHANT_BELOW[pct])
            name = f"latest_events_{n}" if pct is None else f"latest_events_{n}_below_{pct}"
            view = self._connection.create_feature_view(name, query.collect(n), 1)
            self._latest[n, pct] = view
        [newest] = view.get_feature_vector({KEY: key})
        return [
            (event["ts"], event["amount"], event["quantity"], event["category"]) for event in newest
        ]

    def _folded(self, key: int, n: int, pct: int | None) -> tuple[Any, ...]:
        """The aggregates of the newest `n` events of an entity, of those under the filter of
        `pct` if given."""
        prepared = self._aggregate.get((n, pct))
        if prepared is None:
            events = self._events
            kept = events.ts >= datagen.bound(n)
            if pct is not None:
                kept = kept & (events.merchant_id < datagen.MERCHANT_BELOW[pct])
            name = f"newest_events_{n}" if pct is None else f"newest_events_{n}_below_{pct}"
            view = self._connection.create_feature_view(
                name, events.select([]).filter(kept).aggregate(AGGREGATES), 1
            )
            names = [feature.name for feature in view.vector_features]
            prepared = view, [names.index(name) for name in AGGREGATE_ORDER]
            self._aggregate[n, pct] = prepared
        view, order = prepared
        vector = view.get_feature_vector({KEY: key})
        return tuple(vector[position] for position in order)

    def latest(self, key: int, n: int) -> list[tuple[Any, ...]]:
        return self._newest(key, n, None)

    def aggregate(self, key: int, n: int) -> tuple[Any, ...]:
        return self._folded(key, n, None)

    def filter_aggregate(self, key: int, n: int, pct: int) -> tuple[Any, ...]:
        reply = self._folded(key, n, pct)
        # RonSQL sums no rows to NULL, where the benchmark expects 0.
        return reply if reply[0] else (0, 0.0, None, None, None, 0)

    def filter_latest(self, key: int, pct: int, n: int = 100) -> list[tuple[Any, ...]]:
        return self._newest(key, n, pct)

    def insert(self, rows: Sequence[Mapping[str, Any]]) -> int:
        if self._ingest is None:
            self._ingest = self._connection.table(
                os.environ.get("FSBENCH_RONDB_INGEST", "fsbench_write.events"),
                schema={name: MYSQL_TYPES.get(kind, kind) for name, kind in INGEST.items()},
                primary_key=[*datagen.EVENT_KEY, "event_id"],
            )
        return self._ingest.insert(rows)

    def close(self) -> None:
        self._connection.close()
