# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""A RonDB table: its schema, reads and writes of its rows, and the start of queries on it."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from hops._table_io import TableIO
from hops._table_query import TableQuery
from hops.schema import ColumnType, Index, Ring, TableSchema

if TYPE_CHECKING:
    from hops.connection import Connection


class Table(TableIO, TableQuery):
    """A table of a RonDB database.

    Get one from `Connection.table`, which reads the schema from the server, or
    from `Table.declare`, which takes it from code and needs no connection until
    rows are read or written.

    `event_time` names the column that says when a row's values became true. It
    is not part of the table definition in RonDB, so it is always given here; a
    table without it cannot take part in a point-in-time join.
    """

    def __init__(
        self,
        schema: TableSchema,
        *,
        connection: Connection | None = None,
        event_time: str | None = None,
    ):
        if event_time is not None and not schema.has_column(event_time):
            raise ValueError(
                f"{schema.database}.{schema.table} has no column {event_time!r} for the event time"
            )
        self._connection = connection
        self._schema = schema
        self._event_time = event_time

    @classmethod
    def declare(
        cls,
        database: str,
        name: str,
        columns: Mapping[str, str | ColumnType],
        primary_key: Sequence[str],
        *,
        event_time: str | None = None,
        not_null: Sequence[str] = (),
        indexes: Sequence[Index] | None = None,
        ttl_seconds: int | None = None,
        ttl_column: str | None = None,
        ring: Ring | None = None,
        connection: Connection | None = None,
    ) -> Table:
        schema = TableSchema.declare(
            database,
            name,
            columns,
            primary_key,
            not_null=not_null,
            indexes=indexes,
            ttl_seconds=ttl_seconds,
            ttl_column=ttl_column,
            ring=ring,
        )
        return cls(schema, connection=connection, event_time=event_time)

    @property
    def schema(self) -> TableSchema:
        return self._schema

    @property
    def database(self) -> str:
        return self._schema.database

    @property
    def name(self) -> str:
        return self._schema.table

    @property
    def primary_key(self) -> tuple[str, ...]:
        return self._schema.primary_key

    @property
    def event_time(self) -> str | None:
        return self._event_time

    def __repr__(self) -> str:
        return f"Table({self.database}.{self.name})"
