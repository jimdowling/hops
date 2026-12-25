# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""Creates and fills the tables of the benchmark in Lakebase Postgres.

    python load_lakebase.py ddl                       prints the tables
    python load_lakebase.py load [--tables events] [--processes 16]
    python load_lakebase.py prewarm

`load` creates the tables if they are missing, empties those it loads, writes the rows of
`datagen` with COPY in the binary format from several connections, counts them, and runs
VACUUM (FREEZE, ANALYZE), so that no read of the benchmark has a hint bit to write.
`prewarm` reads the tables and their primary key indexes into the cache of the compute with
`pg_prewarm` and prints their sizes: a compute that restarted has an empty cache. The
database comes from the environment as `backend_lakebase` reads it; the user needs CREATE on
the schema and on the database.

The tables have the primary key as their only index and the collation of the database.
"""

from __future__ import annotations

import argparse
import multiprocessing
import sys
import time
from collections.abc import Sequence
from typing import Any

import backend_lakebase
import datagen
import psycopg

DDL_TYPES = {
    "bigint": "BIGINT",
    "double": "DOUBLE PRECISION",
    "int": "INTEGER",
    "timestamp(3)": "TIMESTAMP(3)",
    "varchar(16)": "VARCHAR(16)",
    "varchar(32)": "VARCHAR(32)",
}
COPY_TYPES = {
    "bigint": "int8",
    "double": "float8",
    "int": "int4",
    "timestamp(3)": "timestamp",
    "varchar(16)": "varchar",
    "varchar(32)": "varchar",
}
TABLES = {
    "customer_features": (datagen.CUSTOMER_COLUMNS, (datagen.KEY,)),
    "events": (datagen.EVENT_COLUMNS, datagen.EVENT_KEY),
}
# Rows of one COPY: of customers so many, of events those of so many entities.
CUSTOMER_CHUNK = 10_000
ENTITY_CHUNK = 20

_connections: list[psycopg.Connection[tuple[Any, ...]]] = []


def ddl() -> list[str]:
    statements = []
    for name, (columns, key) in TABLES.items():
        lines = [f"    {column} {DDL_TYPES[kind]} NOT NULL" for column, kind in columns.items()]
        lines.append(f"    PRIMARY KEY ({', '.join(key)})")
        body = ",\n".join(lines)
        statements.append(f"CREATE TABLE IF NOT EXISTS {name} (\n{body}\n)")
    return statements


def _connect() -> None:
    _connections.append(backend_lakebase.connect())


def _write(task: tuple[str, int, int]) -> int:
    """Copies the rows of a task, `(table, start, stop)`, into the table: customers by row,
    events by entity. Returns the number of rows."""
    name, start, stop = task
    columns, _ = TABLES[name]
    if name == "events":
        rows = datagen.event_rows(start, stop)
    else:
        rows = datagen.customer_rows(start, stop)
    written = 0
    statement = f"COPY {name} ({', '.join(columns)}) FROM STDIN (FORMAT BINARY)"
    with _connections[0].cursor() as cursor, cursor.copy(statement) as copy:
        copy.set_types([COPY_TYPES[kind] for kind in columns.values()])
        for row in rows:
            copy.write_row(row)
            written += 1
    return written


def tasks(name: str, customers: int, entities: int) -> list[tuple[str, int, int]]:
    if name == "events":
        size, total = ENTITY_CHUNK, entities
    else:
        size, total = CUSTOMER_CHUNK, customers
    return [(name, start, min(start + size, total)) for start in range(0, total, size)]


def sizes(connection: psycopg.Connection[tuple[Any, ...]], names: Sequence[str]) -> None:
    for name in names:
        table, index = connection.execute(
            "SELECT pg_size_pretty(pg_table_size(%s::regclass)),"
            " pg_size_pretty(pg_indexes_size(%s::regclass))",
            (name, name),
        ).fetchone()
        print(f"{name}: table {table}, index {index}")


def load(names: Sequence[str], processes: int, customers: int, entities: int) -> bool:
    """Loads the named tables and counts their rows. Returns whether every count is the
    number of rows written."""
    complete = True
    connection = backend_lakebase.connect()
    for statement in ddl():
        connection.execute(statement)
    with multiprocessing.get_context("spawn").Pool(processes, initializer=_connect) as pool:
        for name in names:
            connection.execute(f"TRUNCATE {name}")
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
            started = time.monotonic()
            connection.execute(f"VACUUM (FREEZE, ANALYZE) {name}")
            print(f"{name}: vacuumed and analyzed in {time.monotonic() - started:,.0f} s")
            [found] = connection.execute(f"SELECT count(*) FROM {name}").fetchone()
            wanted = entities * datagen.EVENTS_PER_ENTITY if name == "events" else customers
            if found != wanted or written != wanted:
                print(f"{name}: the table holds {found:,} rows, not {wanted:,}")
                complete = False
    sizes(connection, names)
    connection.close()
    return complete


def prewarm(names: Sequence[str]) -> None:
    connection = backend_lakebase.connect()
    connection.execute("CREATE EXTENSION IF NOT EXISTS pg_prewarm")
    for name in names:
        started = time.monotonic()
        table, index = connection.execute(
            "SELECT pg_prewarm(%s::regclass), pg_prewarm(%s::regclass)", (name, f"{name}_pkey")
        ).fetchone()
        seconds = time.monotonic() - started
        print(f"{name}: read {table:,} table and {index:,} index pages in {seconds:,.0f} s")
    sizes(connection, names)
    connection.close()


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.partition("\n\n")[0])
    parser.add_argument("command", choices=("ddl", "load", "prewarm"))
    parser.add_argument("--tables", default=",".join(TABLES), help="with commas")
    parser.add_argument("--processes", type=int, default=16)
    parser.add_argument("--customers", type=int, default=datagen.CUSTOMERS, help="rows to load")
    parser.add_argument("--entities", type=int, default=datagen.ENTITIES, help="with events")
    given = parser.parse_args(arguments)
    if given.command == "ddl":
        print(";\n".join(ddl()) + ";")
        return 0
    names = given.tables.split(",")
    if not set(names) <= set(TABLES):
        parser.error(f"the tables are {', '.join(TABLES)}")
    sys.stdout.reconfigure(line_buffering=True)
    if given.command == "prewarm":
        prewarm(names)
        return 0
    complete = load(names, given.processes, given.customers, given.entities)
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
