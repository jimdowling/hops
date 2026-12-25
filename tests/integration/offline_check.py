# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""Reads tables lakeSync wrote through `hops.offline` and compares them with
the same snapshot read row by row.

Not part of the unit tests: it needs an Iceberg REST catalog with such tables
and their object store. It reads only. It is told where they are by the
environment:

    HOPS_CHECK_CATALOG_URI, HOPS_CHECK_WAREHOUSE
    HOPS_CHECK_CLIENT_ID_FILE, HOPS_CHECK_CLIENT_SECRET_FILE
                                 files that hold the catalog's OAuth2 client credentials
    HOPS_CHECK_OAUTH2_SCOPE      optional
    HOPS_CHECK_ACCESS_DELEGATION optional, `none` for a catalog that hands out no credentials
    HOPS_CHECK_S3_ENDPOINT       optional, with its scheme
    HOPS_CHECK_S3_ACCESS_KEY_FILE, HOPS_CHECK_S3_SECRET_KEY_FILE
    HOPS_CHECK_S3_REGION, HOPS_CHECK_S3_URL_STYLE
                                 optional
    HOPS_CHECK_OFFLINE_TABLES    the tables, as `database.table:key` separated by commas,
                                 the columns of a key separated by `+`

For each table it prints the mode, the snapshot and the number of rows, and
fails when the rows `hops` returns are not the rows the table holds: for a
mirror-mode table its rows, for an append-mode table the last change of each
key unless that is a delete, worked out here in Python.

    python tests/integration/offline_check.py
"""

import os
import pathlib
import re
import sys

import hops
from hops.offline import CATALOG
from hops.resolve import resolve
from hops.sql.source import CHECKPOINT, DELETE, LAKESYNC_COLUMNS, OPERATION, SEQUENCE

# The RonDB type a column of each DuckDB type is declared as.
DECLARED = {
    "BIGINT": "bigint",
    "INTEGER": "int",
    "DOUBLE": "double",
    "FLOAT": "float",
    "VARCHAR": "varchar(255)",
    "DATE": "date",
    "TIMESTAMP": "datetime(6)",
    "TIMESTAMP WITH TIME ZONE": "timestamp(6)",
    "BLOB": "varbinary(255)",
    "BOOLEAN": "boolean",
}


def secret(name):
    path = os.environ.get(name)
    return None if path is None else pathlib.Path(path).read_text().strip()


def declared_type(kind):
    if re.fullmatch(r"DECIMAL\(\d+,\d+\)", kind):
        return kind.lower()
    return DECLARED.get(kind)


def sortable(rows):
    return sorted(
        (tuple(row.values()) for row in rows),
        key=lambda row: tuple((value is None, str(value)) for value in row),
    )


def check(lake, name, key):
    database, table_name = name.split(".")
    described = lake.execute(f'DESCRIBE "{CATALOG}"."{database}"."{table_name}"').to_pylist()
    columns = {
        row["column_name"]: declared_type(row["column_type"])
        for row in described
        if row["column_name"] not in LAKESYNC_COLUMNS and declared_type(row["column_type"])
    }
    table = hops.Table.declare(database, table_name, columns, key)
    relation = lake.relation(table)
    returned = lake.read(resolve(table.select_all()))

    quoted = ".".join(f'"{part}"' for part in relation.parts)
    at = "" if relation.snapshot is None else f" AT (VERSION => {relation.snapshot})"
    # A table without a snapshot is read as no rows, whatever it holds by now.
    raw = [] if relation.empty else lake.execute(f"SELECT * FROM {quoted}{at}").to_pylist()
    if relation.mode == "append":
        last = {}
        for row in sorted(raw, key=lambda row: (row[CHECKPOINT], row[SEQUENCE])):
            last[tuple(row[column] for column in key)] = row
        raw = [row for row in last.values() if row[OPERATION] != DELETE]
    expected = [{column: row[column] for column in columns} for row in raw]

    same = sortable(returned.to_pylist()) == sortable(expected)
    print(
        f"{name}: {relation.mode}, snapshot {relation.snapshot}, "
        f"{returned.num_rows} rows, {'as expected' if same else 'NOT the rows of the table'}"
    )
    return same


def main():
    lake = hops.offline(
        os.environ["HOPS_CHECK_CATALOG_URI"],
        os.environ["HOPS_CHECK_WAREHOUSE"],
        client_id=secret("HOPS_CHECK_CLIENT_ID_FILE"),
        client_secret=secret("HOPS_CHECK_CLIENT_SECRET_FILE"),
        oauth2_scope=os.environ.get("HOPS_CHECK_OAUTH2_SCOPE"),
        access_delegation_mode=os.environ.get("HOPS_CHECK_ACCESS_DELEGATION"),
        s3_endpoint=os.environ.get("HOPS_CHECK_S3_ENDPOINT"),
        s3_access_key=secret("HOPS_CHECK_S3_ACCESS_KEY_FILE"),
        s3_secret_key=secret("HOPS_CHECK_S3_SECRET_KEY_FILE"),
        s3_region=os.environ.get("HOPS_CHECK_S3_REGION"),
        s3_url_style=os.environ.get("HOPS_CHECK_S3_URL_STYLE"),
    )
    results = []
    for entry in os.environ["HOPS_CHECK_OFFLINE_TABLES"].split(","):
        name, _, key = entry.partition(":")
        results.append(check(lake, name.strip(), key.strip().split("+")))
    lake.close()
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
