# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""Reads and writes of a table's rows: the part of `hops.table.Table` that talks to the server.

Rows are given as a dict, a list of dicts, a pandas or polars DataFrame, or a pyarrow Table or
RecordBatch. They cross to the native core as Arrow, which converts each column by its type in
the table's schema.

The REST server cannot write NULL. A column that a row does not hold is not written: a new row
gets the column's default, a stored row keeps its value. `insert` and `append` treat a None or
null value that way. `update` and `upsert` refuse it, because the stored row would keep a value
where the caller asked for NULL.
"""

from __future__ import annotations

import base64
import datetime
import decimal
import json
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import pyarrow as pa

from hops.errors import RonDBError, UnavailableError

if TYPE_CHECKING:
    from hops.schema import ColumnType, TableSchema

RETURN_TYPES = ("rows", "arrow", "pandas", "polars")


def column_spec(name: str, column_type: ColumnType) -> tuple[str, str, int, bool, int, int, str]:
    """A column as the native core takes it."""
    return (
        name,
        column_type.kind,
        column_type.bits,
        column_type.unsigned,
        column_type.precision,
        column_type.scale,
        column_type.charset,
    )


class TableIO:
    """Row operations of a table. Each needs the MySQL privilege of its kind on the columns it
    names, and SELECT on the key columns it finds a row by.

    A call with many rows is sent as several requests of at most `batch_size` rows. A request
    is one transaction only if the server is set up that way (`REST.UseSingleTransaction`).
    Otherwise each row is written on its own: when one fails, the other rows of its request
    are written, and later requests are not sent. For a row that is missing in an update or a
    delete, the error's `failed` lists the position and status of each such row. A row that
    exists in an insert fails its request as a whole, with an empty `failed`. A row that
    cannot be sent raises ValueError before anything is sent.

    UnavailableError means that nothing of the call was written. When rows of the call are
    written or may be, the same failure is a plain RonDBError with that status: when earlier
    requests of the call were answered, when some rows of a request are written, or when the
    server turns away a request of several rows, which it may do at any of them. Sending the
    whole call again would write those rows twice. UnknownOutcomeError is also raised for a reply to a write
    that does not say what became of each row.
    """

    def insert(self, rows: Any) -> int:
        """Inserts rows and returns how many were sent. Raises ConflictError if one exists.

        A row holds every primary key column and at least one other. A None or null value is
        left out of its row, so the column gets its default."""
        return self._write("insert", rows)

    def upsert(self, rows: Any) -> int:
        """Inserts rows, overwriting the given columns of rows that exist. A None or null value
        raises ValueError."""
        return self._write("upsert", rows)

    def update(self, rows: Any) -> int:
        """Sets the given columns of existing rows. Raises NotFoundError if one does not exist,
        and ValueError for a None or null value."""
        return self._write("update", rows)

    def append(self, rows: Any) -> int:
        """Appends rows to a ring buffer table, each in the next slot of its ring; the oldest
        row of a full ring is overwritten.

        A row holds the ring's key, which is the primary key without the slot column, and the
        columns to store, never the slot or the bookkeeping column. On a ring with a TTL it
        holds every other column. Each row is its own transaction, in the order given. An
        append is not idempotent: after an UnknownOutcomeError, read the ring before appending
        again."""
        ring = self._schema.ring
        if ring is None:
            raise ValueError(
                f"{self.database}.{self.name} is not known as a ring buffer table: "
                "its schema names no ring"
            )
        reserved = (ring.slot_column, ring.meta_column)
        key = [column for column in self.primary_key if column != ring.slot_column]
        return self._write("append", rows, key=key, reserved=reserved)

    def delete(self, keys: Any) -> int:
        """Deletes the rows with the given primary keys and returns how many were sent. Raises
        NotFoundError if one does not exist. Columns other than the key's are ignored."""
        client, handle = self._io()
        batches, _ = _arrow(keys, self._schema, only=self.primary_key)
        return _each(batches, lambda batch: client.delete(handle, batch))

    def get(self, key: Mapping[str, Any], columns: Sequence[str] | None = None) -> dict | None:
        """Reads one row by its primary key. Returns None if there is none.

        `columns` limits what is read and must not name key columns, which the caller has
        already. Without it the whole row is read, which needs SELECT on every column."""
        if not isinstance(key, Mapping):
            raise TypeError("a key is a dict of the primary key columns")
        client, handle = self._io()
        batches, _ = _arrow(key, self._schema, only=self.primary_key)
        return client.get(handle, batches[0], _names(columns))

    def get_many(
        self, keys: Any, columns: Sequence[str] | None = None, *, return_type: str = "rows"
    ) -> Any:
        """Reads rows by their primary keys, in one request per `batch_size` keys.

        Returns one entry per key, in order: as `rows` a list with the row or None, otherwise
        an Arrow table or a DataFrame in which a key without a row is a row of nulls. A pandas
        DataFrame has integer columns of pandas' nullable types, such as `Int64`."""
        _check(return_type)
        client, handle = self._io()
        batches, _ = _arrow(keys, self._schema, only=self.primary_key)
        if not batches:
            key = list(self.primary_key)
            batches = [pa.RecordBatch.from_arrays([pa.nulls(0)] * len(key), names=key)]
        arrow = return_type != "rows"
        found = [client.read([(handle, batch, _names(columns))], arrow)[0] for batch in batches]
        if arrow:
            return _returned(found, return_type)
        return [row for rows in found for row in rows]

    def scan(
        self,
        columns: Sequence[str] | None = None,
        *,
        limit: int = 1000,
        filters: Mapping[str, Any] | None = None,
        index: Mapping[str, Any] | None = None,
        return_type: str = "rows",
        timeout: float | None = None,
    ) -> Any:
        """Reads up to `limit` rows, whole or only `columns`.

        `filters` and `index` are the REST server's scan filter and index range objects, passed
        on as they are; a date, datetime, Decimal or bytes value in them is written as the
        server reads it. Needs SELECT on the returned, filter and index columns. `timeout`,
        in seconds, bounds the request in place of the connection's timeout."""
        _check(return_type)
        client, handle = self._io()
        text = scan_body(columns, limit, filters, index)
        if return_type == "rows":
            return client.scan(handle, text, _names(columns), False, timeout)
        found = client.scan(handle, text, _names(columns), True, timeout)
        return _returned([found], return_type)

    def _io(self) -> tuple[Any, Any]:
        """The native client and this table as the native core takes it."""
        connection = self._connection
        if connection is None:
            raise RuntimeError(
                f"{self.database}.{self.name} was declared without a connection: get the table "
                "from Connection.table, or pass connection= to Table.declare, to read or write "
                "its rows"
            )
        return connection._rest, self._handle(connection._native)

    def _handle(self, native: Any) -> Any:
        handle = getattr(self, "_native_table", None)
        if handle is None:
            schema = self._schema
            columns = [column_spec(column.name, column.type) for column in schema.columns]
            handle = native.Table(schema.database, schema.table, columns, list(schema.primary_key))
            self._native_table = handle
        return handle

    def _write(
        self,
        operation: str,
        rows: Any,
        key: Sequence[str] | None = None,
        reserved: Sequence[str] = (),
    ) -> int:
        client, handle = self._io()
        keeps_stored = operation in ("update", "upsert")
        batches, from_dicts = _arrow(rows, self._schema, refuse_none=keeps_stored)
        for batch in batches:
            for column in reserved:
                if column in batch.schema.names:
                    raise ValueError(
                        f"column {column!r} is the ring's own: a row to append holds the key "
                        "and the columns to store"
                    )
        # In dicts an absent column is told from None above; in a frame a null is all there is.
        null_is_error = keeps_stored and not from_dicts
        return _each(
            batches, lambda batch: client.write(handle, operation, batch, key, null_is_error)
        )


def scan_body(
    columns: Sequence[str] | None,
    limit: int,
    filters: Mapping[str, Any] | None,
    index: Mapping[str, Any] | None,
) -> str:
    """The body of a scan request."""
    body: dict[str, Any] = {"limit": limit}
    if columns is not None:
        body["readColumns"] = [{"column": column} for column in columns]
    if filters is not None:
        body["filters"] = filters
    if index is not None:
        body["index"] = index
    return json.dumps(body, default=_json_value)


def _check(return_type: str) -> None:
    if return_type not in RETURN_TYPES:
        raise ValueError(f"return_type is one of {', '.join(RETURN_TYPES)}, not {return_type!r}")


def _names(columns: Sequence[str] | None) -> list[str] | None:
    if isinstance(columns, str):
        raise TypeError("columns is a list of column names, not one name")
    if columns is None:
        return None
    names = list(columns)
    for name in names:
        if names.count(name) > 1:
            raise ValueError(f"column {name!r} is named twice among the columns to read")
    return names


def _arrow(
    rows: Any,
    schema: TableSchema,
    refuse_none: bool = False,
    only: Sequence[str] | None = None,
) -> tuple[list[pa.RecordBatch], bool]:
    """Rows in any accepted form as record batches, and whether they were given as dicts.

    A frame or an Arrow table keeps its types. The values of dicts get the Arrow type of their
    column in `schema`. With `refuse_none`, a None in a dict row raises ValueError. With
    `only`, what dicts hold for other columns is not looked at."""
    if isinstance(rows, pa.RecordBatch):
        return [rows], False
    if isinstance(rows, pa.Table):
        return rows.combine_chunks().to_batches(), False
    if type(rows).__module__.partition(".")[0] == "pandas":
        return _arrow(pa.Table.from_pandas(rows, preserve_index=False), schema)
    if hasattr(rows, "__arrow_c_stream__"):
        return _arrow(pa.table(rows), schema)
    rows = [rows] if isinstance(rows, Mapping) else list(rows)
    names: dict[str, None] = {}
    for position, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise TypeError(
                "rows are a dict, a list of dicts, a pandas or polars DataFrame, or a pyarrow "
                "Table or RecordBatch"
            )
        for name, value in row.items():
            if only is not None and name not in only:
                continue
            if refuse_none and value is None:
                raise ValueError(
                    f"row {position}, column {name!r} is None: the REST server cannot write "
                    "NULL. Leave the column out of the row to keep what is stored."
                )
            names[name] = None
    if not rows:
        return [], True
    arrays = []
    for name in names:
        values = [row.get(name) for row in rows]
        column_type = schema.column(name).type if schema.has_column(name) else None
        arrays.append(_array(name, values, column_type))
    return [pa.RecordBatch.from_arrays(arrays, names=list(names))], True


def _array(name: str, values: list[Any], column_type: ColumnType | None) -> pa.Array:
    """Python values of one column as an Arrow array of the column's type.

    The column's type is used when every value is of the Python type that goes with it, so
    that the largest unsigned integer, a Decimal of fewer digits or a datetime with a zone is
    taken as the column means it. Other values get the type pyarrow infers, and the native
    core says whether the column can take them: a typed conversion would cut a float to an
    integer and a datetime to a date without a word."""
    typed = None if column_type is None else _arrow_type(column_type)
    if typed is not None:
        arrow_type, classes = typed
        fitting = all(
            value is None
            or (isinstance(value, classes) and not _is_time_for_a_date(value, arrow_type))
            for value in values
        )
        if fitting:
            try:
                return pa.array(values, type=arrow_type)
            except (pa.ArrowInvalid, pa.ArrowTypeError, OverflowError):
                pass
    try:
        return pa.array(values)
    except OverflowError as error:
        raise ValueError(f"column {name!r}: {error}") from error
    except (pa.ArrowInvalid, pa.ArrowTypeError) as error:
        raise TypeError(f"column {name!r}: {error}") from error


def _is_time_for_a_date(value: Any, arrow_type: pa.DataType) -> bool:
    # A datetime is a date to isinstance.
    return arrow_type == pa.date32() and isinstance(value, datetime.datetime)


def _arrow_type(column_type: ColumnType) -> tuple[pa.DataType, tuple[type, ...]] | None:
    """The Arrow type for Python values of a column, and the Python classes it is used for."""
    kind = column_type.kind
    if kind in ("integer", "year"):
        widest = pa.uint64() if column_type.unsigned and column_type.bits == 64 else pa.int64()
        return widest, (int,)
    if kind in ("float", "double"):
        return pa.float64(), (float, int)
    if kind == "decimal":
        precision, scale = column_type.precision, column_type.scale
        wide = pa.decimal128 if precision <= 38 else pa.decimal256
        return wide(precision, scale), (decimal.Decimal, int)
    if kind in ("string", "text"):
        return pa.string(), (str,)
    if kind in ("binary", "blob"):
        return pa.binary(), (bytes, bytearray)
    if kind == "date":
        return pa.date32(), (datetime.date,)
    if kind == "datetime":
        return pa.timestamp("us"), (datetime.datetime,)
    if kind == "timestamp":
        return pa.timestamp("us", tz="UTC"), (datetime.datetime,)
    if kind == "time":
        return pa.time64("us"), (datetime.time,)
    if kind == "boolean":
        return pa.bool_(), (bool,)
    return None


def _each(batches: list[pa.RecordBatch], send: Callable[[pa.RecordBatch], int]) -> int:
    """Sends batches one after the other and returns the rows sent. Positions of failed rows
    count from the first row of the first batch."""
    sent = 0
    for batch in batches:
        try:
            sent += send(batch)
        except RonDBError as error:
            error.failed = [(sent + position, status) for position, status in error.failed]
            if sent and type(error) is UnavailableError:
                # UnavailableError says that trying again is safe, which it is not for a call
                # of which rows are written.
                raise RonDBError(
                    error.status,
                    f"{error.message} (the {sent} rows of the batches before it were sent and "
                    "answered)",
                ) from error
            raise
    return sent


def nullable_integers() -> dict[pa.DataType, Any]:
    """The pandas type for each Arrow integer type. pandas' own integer columns have no
    place for a missing value and become floats beside one, which do not hold every 64-bit
    integer."""
    import pandas

    return {
        pa.int8(): pandas.Int8Dtype(),
        pa.int16(): pandas.Int16Dtype(),
        pa.int32(): pandas.Int32Dtype(),
        pa.int64(): pandas.Int64Dtype(),
        pa.uint8(): pandas.UInt8Dtype(),
        pa.uint16(): pandas.UInt16Dtype(),
        pa.uint32(): pandas.UInt32Dtype(),
        pa.uint64(): pandas.UInt64Dtype(),
    }


def _returned(batches: list[pa.RecordBatch], return_type: str) -> Any:
    table = pa.Table.from_batches(batches)
    if return_type == "arrow":
        return table
    if return_type == "pandas":
        return table.to_pandas(types_mapper=nullable_integers().get)
    import polars

    return polars.from_arrow(table)


def _json_value(value: Any) -> Any:
    """A value of a scan filter or index bound as the server reads it from JSON."""
    if isinstance(value, datetime.datetime):
        if value.tzinfo is not None:
            value = value.astimezone(datetime.timezone.utc).replace(tzinfo=None)
        return value.isoformat(sep=" ", timespec="microseconds")
    if isinstance(value, datetime.date):
        return value.isoformat()
    if isinstance(value, datetime.time):
        return value.isoformat(timespec="microseconds")
    if isinstance(value, decimal.Decimal):
        return str(value)
    if isinstance(value, (bytes, bytearray)):
        return base64.b64encode(value).decode("ascii")
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"a scan cannot compare with a {type(value).__name__}")
