# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""The native core: the REST client and the conversion between Arrow and the server's JSON.

Every call releases the GIL while it encodes, waits and decodes, and can be interrupted with
Ctrl-C while it waits for a reply. Errors are those of `hops.errors`; rows that cannot be sent
raise ValueError before anything is sent. `timeout` is in seconds and bounds each request of a
call, from connecting to the last byte of the reply; None takes the client's.
"""

from collections.abc import Sequence
from typing import Any, TypeAlias

import pyarrow

# name, kind name of hops.schema, bits, unsigned, precision, scale, character set or ""
ColumnSpec: TypeAlias = tuple[str, str, int, bool, int, int, str]

class Table:
    """A table's name, columns and primary key: what converting its rows needs."""

    def __init__(
        self,
        database: str,
        name: str,
        columns: Sequence[ColumnSpec],
        primary_key: Sequence[str],
    ) -> None: ...

class Client:
    """Connections to one REST server, kept open between calls. Safe to share between threads."""

    def __init__(
        self,
        base_url: str,
        user: str | None,
        password: str | None,
        ca_pem: bytes | None,
        verify: bool,
        timeout: float,
        batch_rows: int,
        batch_bytes: int = 524288,
        max_idle: int = 8,
        max_request_bytes: int = 1048576,
    ) -> None:
        """`base_url` ends with the API version, as `https://host:4406/0.1.0`. Without `user`
        no login is sent; with one, the address is `https` or on this machine. `ca_pem`
        replaces the built-in Mozilla root certificates. A batch request holds at most
        `batch_rows` rows and about `batch_bytes` bytes, and a row that alone makes a request
        above `max_request_bytes`, the server's `MaxHttpReqSize`, raises ValueError."""

    def reopened(self) -> Client:
        """A client with the same settings and no connection, for a forked child process."""

    def ping(self, timeout: float | None = None) -> None: ...
    def schema(self, database: str, table: str, timeout: float | None = None) -> str | None:
        """The table as the JSON text `TableSchema.from_json` reads, or None from a server
        without the schema call."""

    def write(
        self,
        table: Table,
        operation: str,
        batch: pyarrow.RecordBatch,
        key: Sequence[str] | None = None,
        null_is_error: bool = False,
        timeout: float | None = None,
    ) -> int:
        """Writes the rows of `batch` with `operation`: `insert`, `upsert`, `update` or
        `append`. The columns of `key`, by default the primary key, address a row; every other
        column of the batch is written. A null cell is left out of its row, or raises ValueError
        with `null_is_error`. Returns the number of rows sent."""

    def delete(
        self, table: Table, keys: pyarrow.RecordBatch, timeout: float | None = None
    ) -> int: ...
    def get(
        self,
        table: Table,
        key: pyarrow.RecordBatch,
        columns: Sequence[str] | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any] | None:
        """The row whose primary key is the one row of `key`, or None."""

    def read(
        self,
        parts: Sequence[tuple[Table, pyarrow.RecordBatch, Sequence[str] | None]],
        arrow: bool = False,
        timeout: float | None = None,
    ) -> list[list[dict[str, Any] | None]] | list[pyarrow.RecordBatch]:
        """Reads rows by primary key from one table or several. Each part is `(table, keys,
        columns)`. Returns one entry per part: a list with a dict or None per key, or with
        `arrow` a RecordBatch with a row per key, all null for a key without a row."""

    def read_values(
        self,
        table: Table,
        keys: Sequence[tuple[int | str, ...]] | pyarrow.RecordBatch,
        columns: Sequence[str],
        timeout: float | None = None,
    ) -> list[list[Any] | None]:
        """Reads rows of one table by primary key. `keys` are the rows of a RecordBatch, or
        tuples with the values of a primary key of integer and string columns. Returns per key
        the values of `columns` in that order, or None."""

    def read_values_of(
        self,
        parts: Sequence[
            tuple[Table, Sequence[tuple[int | str, ...]] | pyarrow.RecordBatch, Sequence[str]]
        ],
        timeout: float | None = None,
    ) -> list[list[list[Any] | None]]:
        """`read_values` of several tables in the requests of one read: for each part, `(table,
        keys, columns)`, what `read_values` returns."""

    def scan(
        self,
        table: Table,
        body: str,
        columns: Sequence[str] | None = None,
        arrow: bool = False,
        timeout: float | None = None,
    ) -> list[dict[str, Any]] | pyarrow.RecordBatch:
        """`body` is the JSON of the scan request; `columns` names the columns it reads, in the
        order wanted for a RecordBatch."""

    def ronsql(
        self,
        database: str,
        query: str,
        types: Sequence[ColumnSpec] | None = None,
        arrow: bool = False,
        timeout: float | None = None,
    ) -> list[dict[str, Any]] | pyarrow.RecordBatch:
        """Runs a SELECT. A result column that `types` does not name is read by the shape of
        its values."""
