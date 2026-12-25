# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""Creates and fills the tables of the benchmark in RonDB.

    python load_rondb.py ddl | mysql                  the database and its tables
    python load_rondb.py load [--tables events] [--processes 16]

`ddl` prints the statements for a MySQL server of the cluster. `load` writes the rows of
`datagen` through the REST server with `hops`, from several processes, and then counts
them. It writes with `upsert`, so it can be run again after it was interrupted. The server
and the MySQL user, who needs SELECT, INSERT and UPDATE on the tables, come from the
environment as `backend_rondb` reads it.

`events` is partitioned by its primary key, RonDB's default, so that the events of an
entity are spread over the partitions and an aggregate scans them in parallel. With
`ddl --one-partition` the events of an entity are in one partition, which a transaction
over several tables with the same partition key finds on one node, and one thread scans.
"""

from __future__ import annotations

import argparse
import multiprocessing
import os
import sys
import time
from collections.abc import Iterable, Sequence
from typing import Any

import backend_rondb
import datagen
import pyarrow as pa

import hops

DDL_TYPES = {
    "bigint": "BIGINT",
    "double": "DOUBLE",
    "int": "INT",
    "timestamp(3)": "DATETIME(3)",
    "varchar(16)": "VARCHAR(16)",
    "varchar(32)": "VARCHAR(32)",
}
ARROW_TYPES = {
    "bigint": pa.int64(),
    "double": pa.float64(),
    "int": pa.int32(),
    "timestamp(3)": pa.timestamp("us"),
    "varchar(16)": pa.string(),
    "varchar(32)": pa.string(),
}
# `events` is a word of RonSQL, so the names are quoted.
COUNTS = {
    "customer_features": "SELECT COUNT(*) AS n FROM `customer_features`;",
    "events": "SELECT COUNT(*) AS n FROM `events`;",
}
# Rows of one call of a worker: of customers so many, of events those of one entity.
CUSTOMER_CHUNK = 5_000
ATTEMPTS = 8

_tables: dict[str, hops.Table] = {}


def ddl(database: str, one_partition: bool = False) -> str:
    def table(name: str, columns: dict[str, str], key: Sequence[str], more: str = "") -> str:
        lines = [f"    {column} {DDL_TYPES[kind]} NOT NULL" for column, kind in columns.items()]
        lines.append(f"    PRIMARY KEY ({', '.join(key)})")
        body = ",\n".join(lines)
        return f"CREATE TABLE IF NOT EXISTS {database}.{name} (\n{body}\n) ENGINE=NDB{more};"

    return "\n".join(
        [
            f"CREATE DATABASE IF NOT EXISTS {database};",
            table("customer_features", datagen.CUSTOMER_COLUMNS, [datagen.KEY]),
            table(
                "events",
                datagen.EVENT_COLUMNS,
                datagen.EVENT_KEY,
                f" PARTITION BY KEY ({datagen.KEY})" if one_partition else "",
            ),
        ]
    )


def _batch(rows: Iterable[tuple[Any, ...]], columns: dict[str, str]) -> pa.RecordBatch:
    values = zip(*rows)
    arrays = [pa.array(column, ARROW_TYPES[kind]) for column, kind in zip(values, columns.values())]
    return pa.RecordBatch.from_arrays(arrays, names=list(columns))


def _connect() -> None:
    connection = backend_rondb.connect(os.getpid())
    customers, events = backend_rondb.tables(connection)
    _tables.update(customer_features=customers, events=events)


def _write(task: tuple[str, int, int]) -> int:
    """Writes the rows of a task, `(table, start, stop)`: customers by row, events by
    entity. An upsert that failed is sent again, since it writes the same values."""
    name, start, stop = task
    if name == "events":
        batch = _batch(datagen.event_rows(start, stop), datagen.EVENT_COLUMNS)
    else:
        batch = _batch(datagen.customer_rows(start, stop), datagen.CUSTOMER_COLUMNS)
    for attempt in range(ATTEMPTS):
        try:
            return _tables[name].upsert(batch)
        except hops.AuthError:
            raise
        except hops.RonDBError:
            if attempt == ATTEMPTS - 1:
                raise
            time.sleep(0.2 * 2**attempt)
    return 0


def tasks(name: str, customers: int, entities: int) -> list[tuple[str, int, int]]:
    if name == "events":
        return [(name, entity, entity + 1) for entity in range(entities)]
    return [
        (name, start, min(start + CUSTOMER_CHUNK, customers))
        for start in range(0, customers, CUSTOMER_CHUNK)
    ]


def load(names: Sequence[str], processes: int, customers: int, entities: int) -> bool:
    """Loads the named tables and counts their rows. Returns whether every count is the
    number of rows written."""
    complete = True
    with multiprocessing.get_context("spawn").Pool(processes, initializer=_connect) as pool:
        for name in names:
            work = tasks(name, customers, entities)
            started = reported = time.monotonic()
            written = 0
            for count in pool.imap_unordered(_write, work):
                written += count
                if time.monotonic() - reported >= 10:
                    reported = time.monotonic()
                    rate = written / (reported - started)
                    print(f"    {name}: {written:,} rows, {rate:,.0f} rows/s")
            seconds = time.monotonic() - started
            print(f"{name}: {written:,} rows in {seconds:,.0f} s, {written / seconds:,.0f} rows/s")
            connection = backend_rondb.connect()
            [found] = connection.query(COUNTS[name], timeout=300)
            connection.close()
            wanted = entities * datagen.EVENTS_PER_ENTITY if name == "events" else customers
            if found["n"] != wanted or written != wanted:
                print(f"{name}: the table holds {found['n']:,} rows, not {wanted:,}")
                complete = False
    return complete


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.partition("\n\n")[0])
    parser.add_argument("command", choices=("ddl", "load"))
    parser.add_argument("--tables", default=",".join(COUNTS), help="with commas")
    parser.add_argument("--processes", type=int, default=16)
    parser.add_argument("--customers", type=int, default=datagen.CUSTOMERS, help="rows to load")
    parser.add_argument("--entities", type=int, default=datagen.ENTITIES, help="with events")
    parser.add_argument(
        "--one-partition", action="store_true", help="keep the events of an entity together"
    )
    given = parser.parse_args(arguments)
    if given.command == "ddl":
        print(ddl(os.environ.get("FSBENCH_RONDB_DATABASE", "fsbench"), given.one_partition))
        return 0
    names = given.tables.split(",")
    if not set(names) <= set(COUNTS):
        parser.error(f"the tables are {', '.join(COUNTS)}")
    sys.stdout.reconfigure(line_buffering=True)
    complete = load(names, given.processes, given.customers, given.entities)
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
