# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""The connection to RonDB's REST server."""

from __future__ import annotations

import importlib
import json
import warnings
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import pyarrow as pa

from hops._table_io import _arrow, column_spec
from hops.errors import AuthError, RonDBError
from hops.schema import ColumnType, TableSchema
from hops.table import Table

if TYPE_CHECKING:
    from typing_extensions import Self

API_VERSION = "0.1.0"


def connect(
    host: str,
    user: str | None = None,
    password: str | None = None,
    database: str | None = None,
    *,
    port: int = 4406,
    ca_file: str | None = None,
    verify: bool = True,
    timeout: float = 30.0,
    batch_size: int = 256,
) -> Connection:
    """Connects to a RonDB REST server.

    `user` and `password` are those of a MySQL user of the cluster, for a server that runs in
    MySQL authentication mode; what the connection may read and write is what that user's
    grants allow. Without them no login is sent, which only a server without authentication
    accepts.

    The connection is always TLS, and the password travels with every request. The server's
    certificate is verified against the certificate authorities in `ca_file`, a PEM file, or
    against the Mozilla root certificates built into the library. A self-signed certificate
    can be its own authority in `ca_file` unless it is marked as a CA, as `openssl req -x509`
    marks it by default: that is refused as a server's certificate. `verify=False` turns the
    verification off.

    `timeout`, in seconds, bounds each request from connecting to the last byte of its reply.
    A call with many rows is sent `batch_size` rows at a time.

    Nothing is sent until the first operation: call `ping()` to check the address, and any
    table operation to check the login.
    """
    return Connection(host, user, password, database, port, ca_file, verify, timeout, batch_size)


class Connection:
    """A pool of connections to one REST server under one login. Safe to share between
    threads."""

    def __init__(
        self,
        host: str,
        user: str | None,
        password: str | None,
        database: str | None,
        port: int,
        ca_file: str | None,
        verify: bool,
        timeout: float,
        batch_size: int,
    ):
        if not host:
            raise ValueError("host is empty")
        if user is None and password is not None:
            raise ValueError("a password without a user")
        if user is not None and (not user or password is None):
            raise ValueError("user is empty" if not user else "a user without a password")
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        ca_pem = None
        if ca_file is not None:
            with open(ca_file, "rb") as file:
                ca_pem = file.read()
        if not verify:
            warnings.warn(
                "the server's certificate is not verified: the login can go to another server",
                stacklevel=3,
            )
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        self.database = database
        # Imported here so that the rest of the library works without the compiled extension.
        self._native = importlib.import_module("hops._native")
        self._client = self._native.Client(
            f"https://{host}:{port}/{API_VERSION}",
            user,
            password,
            ca_pem,
            verify,
            float(timeout),
            batch_size,
        )

    def close(self) -> None:
        """Closes the connections. Operations raise RuntimeError afterwards."""
        self._client = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @property
    def _rest(self) -> Any:
        if self._client is None:
            raise RuntimeError("the connection is closed")
        return self._client

    def table(
        self,
        name: str,
        *,
        database: str | None = None,
        event_time: str | None = None,
        schema: TableSchema | Mapping[str, str | ColumnType] | None = None,
        primary_key: Sequence[str] | None = None,
    ) -> Table:
        """A table of the cluster.

        `name` is `table`, in `database` or else the connection's database, or
        `database.table`. `event_time` names the column that says when a row's values became
        true.

        Without `schema`, the table's definition is read from the server. That needs SELECT on
        every column of the table and a server with the schema call. AuthError is raised when
        the table does not exist or the user lacks the privilege, which the server does not
        tell apart, and RonDBError when the server has no such call.

        With `schema`, nothing is asked: it is a `TableSchema`, or the columns as a mapping of
        name to DDL type (`{"id": "bigint", "price": "decimal(10,2)"}`) in table order, with
        `primary_key` naming the key columns. A declaration may name only the columns that are
        used. For a ring buffer table or its indexes, pass a `TableSchema.declare(...)`.
        """
        prefix, _, table = name.rpartition(".")
        if prefix and database and prefix != database:
            raise ValueError(f"table {name!r} is not in database {database!r}")
        database = database or prefix or self.database
        if not database:
            raise ValueError(f"no database given for table {name!r}")
        if isinstance(schema, TableSchema):
            if primary_key is not None:
                raise ValueError("primary_key belongs to the TableSchema that is given")
            if (schema.database, schema.table) != (database, table):
                raise ValueError(
                    f"the schema is of {schema.database}.{schema.table}, not {database}.{table}"
                )
        elif schema is not None:
            if not primary_key:
                raise ValueError("a schema given as columns needs primary_key")
            schema = TableSchema.declare(database, table, schema, primary_key)
        else:
            if primary_key is not None:
                raise ValueError("primary_key goes with a schema given as columns")
            declare = "declare the table's columns with schema= and primary_key="
            try:
                text = self._rest.schema(database, table)
            except AuthError as error:
                raise AuthError(
                    error.status,
                    f"{error.message}. Reading the schema of {database}.{table} needs the table "
                    f"to exist and SELECT on all its columns; without that, {declare}",
                ) from None
            if text is None:
                raise RonDBError(404, f"this REST server has no schema call: {declare}")
            definition = json.loads(text)
            if not definition.get("primaryKey"):
                raise ValueError(
                    f"{database}.{table} has no primary key: hops needs a table with a primary key"
                )
            schema = TableSchema.from_json(definition)
        return Table(schema, connection=self, event_time=event_time)

    def query(
        self,
        sql: str,
        database: str | None = None,
        *,
        arrow: bool = False,
        types: Mapping[str, str | ColumnType] | None = None,
    ) -> Any:
        """Runs a RonSQL statement, a SELECT with aggregates, and returns its rows as a list of
        dicts, or with `arrow` as a pyarrow Table.

        A RonSQL result names no types. `types` maps result columns to theirs, as DDL text or
        `ColumnType`, for the values that need one to be read exactly: a decimal as `Decimal`,
        a date as `date`, a binary as `bytes`. A column without a type is read by its JSON: an
        integer as int, a number with a fraction as float, text as str. RonSQL prints an AVG
        and a DECIMAL as a number with a fixed count of decimals.
        """
        database = database or self.database
        if not database:
            raise ValueError("no database given for the query")
        specs = None
        if types is not None:
            specs = [
                column_spec(name, kind if isinstance(kind, ColumnType) else ColumnType.parse(kind))
                for name, kind in types.items()
            ]
        found = self._rest.ronsql(database, sql, specs, arrow)
        return pa.Table.from_batches([found]) if arrow else found

    def ping(self) -> None:
        """Raises unless the server answers."""
        self._rest.ping()

    def _batch_read(
        self, operations: Sequence[tuple[Table, Mapping[str, Any], Sequence[str] | None]]
    ) -> list[dict[str, Any] | None]:
        """Reads rows of one or several tables by primary key, in one request per `batch_size`
        keys.

        An operation is `(table, key, columns)`: a `Table`, which names the database and the
        table and gives the column types; the key as a mapping that holds every primary key
        column; and the columns to read, none of them a key column, or None for the whole row.

        Returns one entry per operation, in the order given: the row as a dict of the columns
        read, or None when there is no such row. Raises as `Table.get_many` does: the request
        fails as a whole when the user may not read one of the tables or columns.
        """
        groups: dict[tuple[int, tuple[str, ...] | None], tuple[Table, list[int], list]] = {}
        for position, (table, key, columns) in enumerate(operations):
            wanted = None if columns is None else tuple(columns)
            _, positions, keys = groups.setdefault((id(table), wanted), (table, [], []))
            positions.append(position)
            keys.append(key)
        if not groups:
            return []
        parts = [
            (
                table._handle(self._native),
                _arrow(keys, table.schema)[0][0],
                None if wanted is None else list(wanted),
            )
            for (_, wanted), (table, _, keys) in groups.items()
        ]
        rows: list[dict[str, Any] | None] = [None] * len(operations)
        for (_, positions, _), found in zip(groups.values(), self._rest.read(parts)):
            for position, row in zip(positions, found):
                rows[position] = row
        return rows
