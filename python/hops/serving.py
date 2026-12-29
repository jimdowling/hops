# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""The serving plan of a feature view: how its feature vectors are read online.

`compile_plan` decides, once per view, which request gives each feature:

- A table whose features are columns is read by primary key. All such tables
  of a read go into one request, or one per `batch_size` rows, sent at once.
- A collected or aggregated table is read with a RonSQL statement of its own.
- The tables joined under a joined table are read with RonSQL statements that
  start from the row of that table and follow the joins.

A key comes from the caller's entry. A table joined on a column of the root
table that is not part of the root's key can also take its key from the root's
row: the tables and statements that need it are then read in a second round of
requests, after the root. The requests of a round are sent at the same time: by
the calling thread and by a pool of `MAX_PARALLEL` threads that all reads of
the process share.

Filters apply where rows are folded: to the rows a collect or an aggregate
reads. A read by primary key returns the row of its key whatever the filter of
the query says, as in Hopsworks.

Ported from hopsworks-api's vector server (hsfs/core/vector_server.py, commit
4567ae8fab), which does the same with statements it gets from the backend and a
REST call that reads a whole feature view.
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from functools import cached_property
from operator import itemgetter
from typing import TYPE_CHECKING, Any

from hops import errors
from hops.sql import ronsql
from hops.sql.literals import base_type, check_column_range, coerce_value, plain_value
from hops.sql.model import (
    AGGREGATE,
    COLLECT,
    COLUMN,
    ResolvedFeature,
    ResolvedNode,
    ResolvedQuery,
    ServingKey,
    columns_read,
    flatten,
)

if TYPE_CHECKING:
    from hops.schema import ColumnType
    from hops.sql.ronsql import Template
    from hops.table import Table

Key = tuple[Any, ...]

# The most requests that the threads of the pool have under way at once, over
# every read of the process. A request was measured at about a millisecond,
# nearly all of it waiting for the server. Sent one after the other, the six
# requests of one vector took 7.5 ms and a batch with a collect over 200
# entities 223 ms; sent at once, 4 ms and 30 to 50 ms.
#
# One less than the fewest idle connections a client keeps open (`pool_size`
# of `hops.connect`), since the calling thread sends as well: a request beyond
# them opens a connection, with its TLS handshake, that is closed when it is
# done. With 8 threads and 8 idle connections a batch of 8 entities with a
# collect took 45 ms, with 7 it takes 2 ms.
MAX_PARALLEL = 7
_pool: ThreadPoolExecutor | None = None
_pool_lock = threading.Lock()


def _forget_pool() -> None:
    global _pool, _pool_lock
    _pool = None
    # The lock is copied as it was: held for good, if a thread held it at the fork.
    _pool_lock = threading.Lock()


# The threads of a pool do not exist in a forked child. Windows has no fork.
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_forget_pool)


def _at_once(calls: Sequence[Callable[[], Any]]) -> list[Any]:
    """The results of `calls`, in their order.

    The calling thread makes the calls in turn and the pool takes those it
    gets to first, so a read is not held up by other reads that keep the pool
    busy. An exception of one call is raised here; calls that are under way
    then finish unseen.
    """
    global _pool
    if len(calls) < 2:
        return [call() for call in calls]
    with _pool_lock:
        if _pool is None:
            _pool = ThreadPoolExecutor(MAX_PARALLEL, thread_name_prefix="hops-serving")
        pool = _pool
    futures = [pool.submit(call) for call in calls[1:]]
    try:
        results = [calls[0]()]
        for call, future in zip(calls[1:], futures):
            # A call the pool has not started is made here instead.
            results.append(call() if future.cancel() else future.result())
    except BaseException:
        for future in futures:
            future.cancel()
        raise
    return results


@dataclass(frozen=True)
class KeySource:
    """Where a read takes the value of one key column, whose type is `type`.

    `entry` is the name the caller's entry gives it under. `follow` is the
    column of the root table's row that holds it when the entry does not, None
    when only the entry can give it.
    """

    column: str
    type: ColumnType
    entry: str
    follow: str | None = None

    @cached_property
    def integers(self) -> range:
        """The integers an integer column holds, none for any other column."""
        if self.type.kind != "integer" or not self.type.bits:
            return range(0)
        if self.type.unsigned:
            return range(2**self.type.bits)
        return range(-(2 ** (self.type.bits - 1)), 2 ** (self.type.bits - 1))


@dataclass(frozen=True)
class PointRead:
    """A table read by primary key.

    `outputs` pairs each feature with the column it is. `key_outputs` pairs a
    feature that is a key column with its position in `keys`: its value is the
    key's, whether or not the row exists. `columns` are the columns to read,
    none of them a key column. A table that gives only key columns is not
    read. `follow` are the columns of the root table that other reads take
    keys from, whether or not they are among `columns`.
    """

    node_id: int
    table: Table
    keys: tuple[KeySource, ...]
    columns: tuple[str, ...]
    outputs: tuple[tuple[str, str], ...]
    key_outputs: tuple[tuple[str, int], ...]
    follow: tuple[str, ...] = ()

    @cached_property
    def features(self) -> tuple[str, ...]:
        return (*(name for name, _ in self.key_outputs), *(name for name, _ in self.outputs))

    @cached_property
    def _named_as_read(self) -> frozenset[str] | None:
        """The columns of a row that is, as it is, the features read."""
        if all(name == column for name, column in self.outputs):
            return frozenset(self.columns)
        return None

    def passed_columns(self, passed: Mapping[str, Any]) -> dict[str, Any]:
        """The columns of `follow` that `passed`, values of features by name,
        gives."""
        return {
            column: passed[name]
            for name, column in self.outputs
            if column in self.follow and name in passed
        }

    def fill(self, vector: dict[str, Any], key: Key, row: Mapping[str, Any]) -> None:
        """Puts the features of a row that was found into `vector`, which has
        None for each of them."""
        for name, position in self.key_outputs:
            vector[name] = key[position]
        if row.keys() == self._named_as_read:
            vector.update(row)
        else:
            vector.update((name, row.get(column)) for name, column in self.outputs)

    def vector(self, key: Key, row: Mapping[str, Any] | None) -> dict[str, Any]:
        vector = {name: key[position] for name, position in self.key_outputs}
        if row is not None or not self.columns:
            row = row or {}
            vector.update((name, row.get(column)) for name, column in self.outputs)
        return vector


@dataclass(frozen=True)
class StatementRead:
    """Features read with RonSQL statements.

    `single` are the statements for one entity. `grouped` are the same
    statements over a batch of entities, None when a batch is read entity by
    entity.
    """

    node_id: int
    keys: tuple[KeySource, ...]
    single: tuple[Template, ...]
    grouped: tuple[Template, ...] | None
    key_outputs: tuple[tuple[str, int], ...]

    def statements(
        self, keys: Sequence[Key], now: datetime
    ) -> list[tuple[Key | None, Template, str]]:
        """The statements that read the entities `keys`, each with its
        template and with the entity it is of, None for one over a batch."""
        try:
            if self.grouped is not None and len(keys) > 1:
                values = [key[0] for key in keys]
                return [
                    (None, template, statement)
                    for template in self.grouped
                    for statement in ronsql.bind_batch(template, values, now)
                ]
            return [
                (key, template, ronsql.bind(template, key, now))
                for key in keys
                for template in self.single
            ]
        except errors.LiteralError:
            raise errors.EntryError(_NO_LITERAL) from None


@dataclass(frozen=True)
class AggregateRead(StatementRead):
    """`outputs` holds, for each feature, the result column it is and the
    value it has when the entity has no rows: 0 for a count, None otherwise."""

    outputs: tuple[tuple[str, str, Any], ...]

    @cached_property
    def features(self) -> tuple[str, ...]:
        return (*(name for name, _ in self.key_outputs), *(name for name, _, _ in self.outputs))

    def vector(self, key: Key, rows: list[dict[str, Any]] | None) -> dict[str, Any]:
        row = rows[0] if rows else {}
        vector = {name: key[position] for name, position in self.key_outputs}
        for name, column, empty in self.outputs:
            value = row.get(column)
            vector[name] = empty if value is None else value
        return vector


@dataclass(frozen=True)
class CollectRead(StatementRead):
    """`feature` is the collected feature: the rows as a list of dicts with
    the keys `fields`, sorted by the field `order_by`, newest first unless
    `ascending`."""

    feature: str
    fields: tuple[str, ...]
    order_by: str
    ascending: bool

    @cached_property
    def features(self) -> tuple[str, ...]:
        return (*(name for name, _ in self.key_outputs), self.feature)

    def vector(self, key: Key, rows: list[dict[str, Any]] | None) -> dict[str, Any]:
        vector = {name: key[position] for name, position in self.key_outputs}
        vector[self.feature] = [
            row if tuple(row) == self.fields else {name: row.get(name) for name in self.fields}
            for row in self.ordered(rows or [])
        ]
        return vector

    def ordered(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        # A RonSQL statement gives its rows in no order.
        return sorted(rows, key=itemgetter(self.order_by), reverse=not self.ascending)


@dataclass(frozen=True)
class ChainRead(StatementRead):
    """The features of the tables joined under the table of node `node_id`.
    A statement that finds no row leaves its features out."""

    features: tuple[str, ...]

    def vector(self, key: Key, rows: list[dict[str, Any]] | None) -> dict[str, Any] | None:
        if not rows:
            return None
        vector: dict[str, Any] = {}
        for row in rows:
            vector.update(row)
        return vector


Read = PointRead | AggregateRead | CollectRead | ChainRead


class _Deadline:
    """The moment a read has to be done by: `timeout` seconds after this is
    made, or never for None."""

    def __init__(self, timeout: float | None) -> None:
        self.timeout = timeout
        self._end = None if timeout is None else time.monotonic() + timeout

    def request(self, send: Callable[[float | None], Any]) -> Any:
        """What `send` returns, given the seconds its request may take: the
        time that is left, or None for the connection's own timeout.

        Raises `UnavailableError`, the error of a request without an answer,
        saying that the read ran out of time, when the time is up before the
        request starts, while it waits, or when its answer comes.
        """
        if self._end is None:
            return send(None)
        left = self._end - time.monotonic()
        if left <= 0:
            raise self._expired()
        try:
            answer = send(left)
        except errors.UnavailableError as error:
            if time.monotonic() < self._end:
                raise
            raise self._expired() from error
        if time.monotonic() > self._end:
            raise self._expired()
        return answer

    def _expired(self) -> errors.UnavailableError:
        return errors.UnavailableError(
            0, f"the online read did not finish within its timeout of {self.timeout:g} seconds"
        )


def _run(
    connection: Any, template: Template, statement: str, deadline: _Deadline
) -> list[dict[str, Any]]:
    return deadline.request(
        lambda left: connection.query(
            statement, template.database, types=template.types, timeout=left
        )
    )


def _read_rows(
    connection: Any, operations: Sequence[tuple[Any, ...]], deadline: _Deadline
) -> list[dict[str, Any] | None]:
    return deadline.request(lambda left: connection._batch_read(operations, timeout=left))


# Without the value: it identifies an entity and an error message is logged.
_NO_LITERAL = (
    "the value of a serving key cannot be written in the statement that reads a collected or "
    "aggregated feature: a string with a control character or a backslash, one of more than "
    "1,024 characters, or an integer beyond 9223372036854775807"
)


def _key_value(value: Any, column_type: ColumnType) -> Any:
    """`value` in the one form that the values of a key column are compared
    in: 7 and "7" name one entity of a bigint key, and a time with a zone the
    same instant as one in UTC without. Raises `LiteralError` for a value the
    column cannot hold."""
    feature_type = column_type.feature_type
    if base_type(feature_type) == "binary":
        value = plain_value(value)
        if not isinstance(value, (bytes, bytearray)):
            raise errors.LiteralError(f"not a value of a binary column: {type(value).__name__}")
        return bytes(value)
    # A key is sent as a value of its column. Where it is printed in a statement, the
    # rules for literals are applied there.
    value = coerce_value(value, feature_type, literal=False)
    if column_type.kind == "integer":
        # The feature type of a bigint unsigned is a decimal.
        value = int(value)
    check_column_range(value, column_type)
    return value


def _key(
    sources: Sequence[KeySource], values: Mapping[str, Any], root_row: Mapping[str, Any] | None
) -> Key | None:
    """The key the sources give, None when one of them has no value."""
    key = []
    for source in sources:
        if source.entry in values:
            value, origin = values[source.entry], f"serving key {source.entry!r}"
        elif root_row is not None and source.follow is not None:
            value, origin = root_row.get(source.follow), f"column {source.follow} of the root table"
            if value is None:
                return None
        else:
            return None
        if type(value) is int and value in source.integers:
            key.append(value)
            continue
        try:
            key.append(_key_value(value, source.type))
        except errors.LiteralError:
            if source.entry not in values:
                # What the root row holds is no value of the joined key: no row has it.
                return None
            # Without the value: it identifies an entity and an error message is logged.
            raise errors.EntryError(
                f"the value of {origin} is a {type(value).__name__} that is not a value of a "
                f"{source.type.feature_type} column"
            ) from None
    return tuple(key)


def _given(entry: Any, names: Collection[str]) -> dict[str, Any]:
    """The values of an entry, without those that are None.

    Raises `EntryError` for an entry that is not a dict with a value or that
    has a name which is no serving key. Ported from
    VectorServer._validate_entry of hopsworks-api.
    """
    if not (type(entry) is dict or isinstance(entry, Mapping)) or not entry:
        raise errors.EntryError(
            f"an entry is a dict of serving keys to values; the serving keys are {sorted(names)}"
        )
    for name in entry:
        if name not in names:
            raise errors.EntryError(
                f"{name!r} is not a serving key of the feature view; its serving keys are "
                f"{sorted(names)}"
            )
    return {name: value for name, value in entry.items() if value is not None}


def _missing(names: Sequence[str], at: int, plural: bool) -> errors.MissingFeaturesError:
    return errors.MissingFeaturesError(
        f"no row was found for the features {list(names)}"
        f"{f' of the entry at {at}' if plural else ''}; read with "
        "allow_missing=True to get them as None"
    )


def _in_requests(
    items: Sequence[Any], size: int, send: Callable[[Sequence[Any]], list[Any]]
) -> list[Any]:
    """What `send` returns for `items`, given to it at most `size` at a time and all at once."""
    if len(items) <= size:
        return send(items)
    parts = [items[start : start + size] for start in range(0, len(items), size)]
    results = _at_once([lambda part=part: send(part) for part in parts])
    return [result for part in results for result in part]


def _direct(
    features: Sequence[str], reads: Sequence[Read]
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[tuple[int, int], ...]] | None:
    """For a plan that `ServingPlan.read_values` can read: the columns to read, in the order of
    the features they are, the names of those features, and the place in a vector of each
    feature that is a key column with its position in the key. None for another plan."""
    if len(reads) != 1 or not isinstance(reads[0], PointRead) or not reads[0].columns:
        return None
    column_of = dict(reads[0].outputs)
    position_of = dict(reads[0].key_outputs)
    names = tuple(name for name in features if name in column_of)
    columns = tuple(column_of[name] for name in names)
    if len(set(columns)) < len(columns) or len(names) + len(position_of) != len(features):
        return None
    places = tuple(
        (place, position_of[name]) for place, name in enumerate(features) if name in position_of
    )
    return columns, names, places


@dataclass(frozen=True)
class _DirectPart:
    """One table of a plan that `ServingPlan.read_values` reads: the columns to read, the
    features they are, where the value of each stands in a vector, as a slice when the places
    follow one another, and the place of each feature that is a key column with its position
    in the key."""

    read: PointRead
    columns: tuple[str, ...]
    names: tuple[str, ...]
    places: tuple[int, ...]
    span: slice | None
    key_places: tuple[tuple[int, int], ...]


def _direct_parts(features: Sequence[str], reads: Sequence[Read]) -> tuple[_DirectPart, ...] | None:
    """For a plan of several tables that are all read by primary key: what `read_values`
    reads of each. None for another plan."""
    place_of = {name: place for place, name in enumerate(features)}
    if len(reads) < 2 or len(place_of) < len(features):
        return None
    parts = []
    given = 0
    for read in reads:
        if not isinstance(read, PointRead) or not read.columns:
            return None
        column_of = dict(read.outputs)
        position_of = dict(read.key_outputs)
        names = tuple(name for name in features if name in column_of)
        columns = tuple(column_of[name] for name in names)
        if len(set(columns)) < len(columns) or not names:
            return None
        places = tuple(place_of[name] for name in names)
        consecutive = places == tuple(range(places[0], places[0] + len(places)))
        key_places = tuple(
            (place_of[name], position) for name, position in position_of.items() if name in place_of
        )
        given += len(names) + len(key_places)
        parts.append(
            _DirectPart(
                read,
                columns,
                names,
                places,
                slice(places[0], places[0] + len(places)) if consecutive else None,
                key_places,
            )
        )
    # Every feature is a column or a key of exactly one of the tables.
    return tuple(parts) if given == len(features) else None


class ServingPlan:
    """The reads that give the features of a view, in the order their results
    are merged into a feature vector. Made by `compile_plan`.

    `features` are the names of the features of a vector, in order. A plan
    holds no connection and no state of a read: it can be shared between
    threads.
    """

    def __init__(
        self,
        features: Sequence[str],
        reads: Sequence[Read],
        serving_keys: Sequence[ServingKey],
    ) -> None:
        self.features = tuple(features)
        self.reads = tuple(reads)
        self._names = frozenset(key.required_serving_key for key in serving_keys)
        self._direct = _direct(self.features, self.reads)
        self._direct_parts = _direct_parts(self.features, self.reads)

    def read_values(
        self,
        connection: Any,
        entries: Sequence[Mapping[str, Any]],
        *,
        allow_missing: bool = False,
        timeout: float | None = None,
    ) -> list[list[Any]] | None:
        """What `read` returns for a plan of one table read by primary key, with each vector
        as the list of its values: made as the reply is decoded, without a dict per row.

        None, with nothing sent, for another plan and for entries of which one lacks its key:
        `read` is for those.
        """
        if self._direct_parts is not None:
            return self._read_parts(connection, entries, allow_missing, timeout)
        send = getattr(connection, "_read_values", None)
        if self._direct is None or send is None:
            return None
        [read] = self.reads
        columns, names, key_places = self._direct
        deadline = _Deadline(timeout)
        keys = []
        for entry in entries:
            key = _key(read.keys, _given(entry, self._names), None)
            if key is None:
                return None
            keys.append(key)
        distinct = list(dict.fromkeys(keys))
        vectors = _in_requests(
            distinct,
            connection._batch_size,
            lambda part: deadline.request(
                lambda left: send(read.table, part, columns, timeout=left)
            ),
        )
        if len(distinct) < len(keys):
            found = dict(zip(distinct, vectors))
            # Entries with one key do not share a list.
            vectors = [row and [*row] for row in map(found.__getitem__, keys)]
        if None in vectors:
            if not allow_missing:
                raise _missing(names, vectors.index(None), len(keys) > 1)
            vectors = [[None] * len(columns) if row is None else row for row in vectors]
        if key_places:
            for vector, key in zip(vectors, keys):
                for place, position in key_places:
                    vector.insert(place, key[position])
        return vectors

    def _read_parts(
        self,
        connection: Any,
        entries: Sequence[Mapping[str, Any]],
        allow_missing: bool,
        timeout: float | None,
    ) -> list[list[Any]] | None:
        """`read_values` for a plan of several tables whose keys the entries give: all of
        them in one request, each key once. None, with nothing sent, when an entry leaves a
        key to be taken from a row of another table."""
        send = getattr(connection, "_read_values_of", None)
        parts = self._direct_parts
        if send is None or parts is None:
            return None
        deadline = _Deadline(timeout)
        keys = []
        for at, entry in enumerate(entries):
            given = _given(entry, self._names)
            of_entry = []
            for part in parts:
                key = _key(part.read.keys, given, None)
                if key is None:
                    return None
                of_entry.append(key)
            keys.append((at, of_entry))
        width = len(self.features)
        missing: list[tuple[int, list[str]]] = []

        def read(some: Sequence[tuple[int, list[Key]]]) -> list[list[Any]]:
            asked = [
                (part.read.table, list(dict.fromkeys(of_entry[index] for _, of_entry in some)))
                for index, part in enumerate(parts)
            ]
            found = deadline.request(
                lambda left: send(
                    [
                        (table, distinct, part.columns)
                        for (table, distinct), part in zip(asked, parts)
                    ],
                    timeout=left,
                )
            )
            rows = [dict(zip(distinct, values)) for (_, distinct), values in zip(asked, found)]
            vectors = []
            for at, of_entry in some:
                vector: list[Any] = [None] * width
                lacking: list[str] = []
                for part, key, row_of in zip(parts, of_entry, rows):
                    values = row_of[key]
                    if values is None:
                        lacking.extend(part.names)
                    elif part.span is not None:
                        vector[part.span] = values
                    else:
                        for place, value in zip(part.places, values):
                            vector[place] = value
                    for place, position in part.key_places:
                        vector[place] = key[position]
                if lacking:
                    missing.append((at, lacking))
                vectors.append(vector)
            return vectors

        # A request holds a row of every table for each of its entries.
        vectors = _in_requests(keys, max(1, connection._batch_size // len(parts)), read)
        if missing and not allow_missing:
            at, names = min(missing)
            raise _missing(names, at, len(entries) > 1)
        return vectors

    def read(
        self,
        connection: Any,
        entries: Sequence[Mapping[str, Any]],
        *,
        allow_missing: bool = False,
        timeout: float | None = None,
        passed: Sequence[Mapping[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """Reads one feature vector per entry, as a dict of the plan's features.

        `connection` gives `query` and `_batch_read` of `hops.Connection`,
        both with their `timeout`.
        Aggregation windows of every entry end at one instant, the time of
        the call.

        A feature whose row does not exist is None with `allow_missing`.
        Without it, `MissingFeaturesError` is raised for the first entry with
        such a feature, and `EntryError` before anything is read for an entry
        that lacks a key. An entry that gives some key columns of a table and
        not the others raises `EntryError` in either case. A feature that is a
        key column is the value of the entry's key and never missing, and a
        table that gives the vector only key columns is not read. An aggregate
        of an entity without rows is a count of 0 and None otherwise, and a
        collect an empty list; neither is missing.

        `passed` has for each entry the values of features that the caller
        gives. They replace what is read, and a feature that is passed is
        never missing. A table whose features are all passed for an entry is
        not read for it and needs no key. A table joined on a column of the
        root that is passed is read by the passed value, unless the entry
        gives its key.

        `timeout`, in seconds, bounds the requests of the call: each gets the
        time that is left, and `UnavailableError` is raised when none is or a
        request is not answered in it. A call that sends nothing does not run
        out of time. Without it each request has the timeout of the
        connection.
        """
        deadline = _Deadline(timeout)
        now = datetime.now(timezone.utc)
        given = [
            _given(entry, self._names) if entry or not (passed and passed[at]) else {}
            for at, entry in enumerate(entries)
        ]
        plural = len(given) > 1

        keys: list[list[Key | None]] = []
        later: dict[int, list[int]] = {}

        def given_whole(read: Read, at: int) -> bool:
            return all(name in passed[at] for name in read.features)

        # The root's columns that other reads take keys from, as far as they are passed.
        known: list[dict[str, Any]] = [{} for _ in given]
        if passed and self.reads and isinstance(self.reads[0], PointRead):
            known = [self.reads[0].passed_columns(each) for each in passed]

        for index, read in enumerate(self.reads):
            keys.append([])
            for at, values in enumerate(given):
                # Other reads can take keys from the row of one that has `follow`.
                if (
                    passed
                    and given_whole(read, at)
                    and not (
                        getattr(read, "follow", ())
                        and any(
                            s.follow is not None
                            and s.entry not in values
                            and s.follow not in known[at]
                            for other in self.reads
                            if not given_whole(other, at)
                            for s in other.keys
                        )
                    )
                ):
                    keys[index].append(None)
                    continue
                key = _key(read.keys, values, known[at] or None)
                if key is None:
                    absent = [
                        s for s in read.keys if s.entry not in values and s.follow not in known[at]
                    ]
                    where = f" at {at}" if plural else ""
                    if not absent:
                        # Joined on a value that is passed as None: no row matches it.
                        pass
                    # The root is the first read when another read follows it.
                    elif all(s.follow is not None for s in absent) and keys[0][at] is not None:
                        later.setdefault(index, []).append(at)
                    elif len(absent) < len(read.keys):
                        # Ported from the check of composite keys in
                        # VectorServer._validate_entry of hopsworks-api.
                        raise errors.EntryError(
                            f"the serving keys {[s.entry for s in read.keys]} are the key of one "
                            f"table: give all of them or none. The entry{where} gives "
                            f"{sorted(values)}"
                        )
                    elif not allow_missing and read.features:
                        raise errors.EntryError(
                            f"the entry{where} gives no value for the serving keys "
                            f"{[s.entry for s in absent]}, by which the features "
                            f"{list(read.features)} are read; give them, or read with "
                            "allow_missing=True"
                        )
                keys[index].append(key)

        found = self._fetch(connection, dict(enumerate(keys)), now, deadline, bool(later))
        if later:
            root_rows = found[0]
            second = {}
            for index, deferred in later.items():
                # A key is read once in a read: what the first round found or
                # missed for it stands for every entry that has it.
                asked = {key for key in keys[index] if key is not None}
                for at in deferred:
                    row = root_rows.get(keys[0][at])
                    if row is not None:
                        keys[index][at] = _key(
                            self.reads[index].keys, given[at], {**row, **known[at]}
                        )
                second[index] = [keys[index][at] for at in deferred if keys[index][at] not in asked]
            for index, results in self._fetch(connection, second, now, deadline, False).items():
                found[index].update(results)

        vectors: list[dict[str, Any]] = [dict.fromkeys(self.features) for _ in given]
        missing: list[list[str]] = [[] for _ in given]
        for index, read in enumerate(self.reads):
            results = found.get(index, {})
            for at, key in enumerate(keys[index]):
                if not passed and key in results and isinstance(read, PointRead):
                    read.fill(vectors[at], key, results[key])
                    continue
                vector = None if key is None else read.vector(key, results.get(key))
                for name in read.features:
                    if passed and name in passed[at]:
                        vectors[at][name] = passed[at][name]
                    elif vector is not None and name in vector:
                        vectors[at][name] = vector[name]
                    else:
                        missing[at].append(name)
        if not allow_missing:
            for at, names in enumerate(missing):
                if names:
                    raise _missing(names, at, plural)
        return vectors

    def _fetch(
        self,
        connection: Any,
        work: Mapping[int, Sequence[Key | None]],
        now: datetime,
        deadline: _Deadline,
        following: bool,
    ) -> dict[int, dict[Key, Any]]:
        """One round of requests: for each read of `work`, by its position in
        the plan, what it finds for each key that is not None. With
        `following`, the root's row is read with the columns other reads take
        keys from."""
        found: dict[int, dict[Key, Any]] = {}
        operations = []
        places = []
        statements = []
        for index, keys in work.items():
            read = self.reads[index]
            distinct = list(dict.fromkeys(key for key in keys if key is not None))
            found[index] = {}
            if not isinstance(read, PointRead):
                statements.extend((index, *each) for each in read.statements(distinct, now))
                continue
            columns = read.columns
            if following:
                columns = tuple(dict.fromkeys(columns + read.follow))
            if columns:
                names = read.table.primary_key
                for key in distinct:
                    operations.append((read.table, dict(zip(names, key)), columns))
                    places.append((index, key))
        calls: list[Callable[[], Any]] = []
        if operations:
            calls.append(
                lambda: _in_requests(
                    operations,
                    getattr(connection, "_batch_size", len(operations)),
                    lambda part: _read_rows(connection, part, deadline),
                )
            )
        calls.extend(
            lambda each=each: _run(connection, each[2], each[3], deadline) for each in statements
        )
        results = iter(_at_once(calls))
        if operations:
            for (index, key), row in zip(places, next(results)):
                if row is not None:
                    found[index][key] = row
        for (index, entity, template, _), rows in zip(statements, results):
            source = self.reads[index].keys[0]
            for row in rows:
                key = entity
                if key is None:
                    key = (_key_value(row.pop(template.key_column), source.type),)
                found[index].setdefault(key, []).append(row)
        return found


def compile_plan(
    query: ResolvedQuery,
    serving_keys: Sequence[ServingKey],
    features: Sequence[ResolvedFeature],
    labels: Collection[str] = (),
) -> ServingPlan:
    """The plan that reads `features`, some of the features of `query`, online.

    `serving_keys` are the keys of the view and `labels` the names of its
    labels. A table whose features are all labels has no row yet when a vector
    is read, so no key is taken from it.

    Raises an `UnservableError` when the features cannot be read online: a
    filter on a collected or aggregated table that its statement cannot hold, a
    collect on a table without an ordered index on its entity key and order
    column or ordered by a string that is not compared by code point, a TEXT,
    BLOB or BIT column in a statement, joins under a joined table that mix
    inner and left, cover part of a primary key or cross databases, a key of a
    type without a literal in a statement, or a table whose keys are not
    serving keys.
    """
    served = {feature.name for feature in features}
    label_names = set(labels)
    root = query.root
    root_is_read = not root.is_history and not (
        root.outputs and all(output.name in label_names for output in root.outputs)
    )
    key_of = {(key.node_id, key.feature_name): key for key in serving_keys}
    _check_filters(query)

    reads: list[Read] = []
    for node in (root, *(join.right for join in root.joins)):
        nested = () if node is root else flatten(node)[1:]
        own = [output for output in node.outputs if output.name in served]
        below = any(output.name in served for sub in nested for output in sub.outputs)
        if not own and not below:
            continue
        keys = _key_sources(node, key_of, root_is_read and node is not root)
        key_outputs = tuple(
            (output.name, node.entity_key.index(output.source))
            for output in own
            if output.kind == COLUMN and output.source in node.entity_key
        )
        if any(output.kind != COLUMN for output in own):
            reads.append(_history_read(node, keys, key_outputs, own))
            continue
        if own:
            outputs = tuple(
                (output.name, output.source)
                for output in own
                if output.source not in node.entity_key
            )
            columns = tuple(dict.fromkeys(column for _, column in outputs))
            reads.append(PointRead(node.id, node.table, keys, columns, outputs, key_outputs))
        if below:
            reads.append(_chain_read(node, keys, served))

    follow = tuple(
        dict.fromkeys(
            source.follow for read in reads for source in read.keys if source.follow is not None
        )
    )
    if follow:
        if reads and reads[0].node_id == root.id:
            reads[0] = replace(reads[0], follow=follow)
        else:
            keys = _key_sources(root, key_of, False)
            reads.insert(0, PointRead(root.id, root.table, keys, (), (), (), follow))
    return ServingPlan([feature.name for feature in features], reads, serving_keys)


def _check_filters(query: ResolvedQuery) -> None:
    """Refuses a condition, written on the query of another table, that reads
    a column of a collected or aggregated table: it is neither a filter of the
    rows that table folds nor one of a row that is read by its key.
    Ported from PreparedStatementBuilder.comparesWith and its use."""
    for node in query.nodes:
        for column in columns_read(node.filter):
            other = query.node(column.node_id)
            if other.id != node.id and other.is_history:
                raise errors.OnlineFilterError(
                    f"the filter of table {node.table.name} reads {column.name} of the "
                    f"collected or aggregated table {other.table.name}, which cannot be "
                    "applied to the online collect or aggregation statement; write the "
                    f"condition on the query of {other.table.name}"
                )


def _key_sources(
    node: ResolvedNode, key_of: Mapping[tuple[int, str], ServingKey], follows: bool
) -> tuple[KeySource, ...]:
    sources = []
    for column in node.entity_key:
        key = key_of.get((node.id, column))
        if key is None:
            raise errors.UnservableKeyError(
                f"the key column {column} of table {node.table.name} is not a serving key of "
                "the feature view, which gives none to a table whose own features are all "
                "labels; the features joined under it cannot be read online"
            )
        follow = key.join_on if follows and key.required else None
        kind = node.table.schema.column(column).type
        sources.append(KeySource(column, kind, key.required_serving_key, follow))
    return tuple(sources)


def _exact_groups(column_type: ColumnType) -> bool:
    """Whether the rows of a statement that groups by a column of this type
    can be matched to the entries by the value of the column.

    Not for a FLOAT, which RonSQL prints with six digits: two keys can print
    alike. Not for a string unless its collation tells apart every two strings
    that differ: one that ignores case or accents groups such keys into one
    row, and so does one that pads with spaces (every collation but the
    `_0900_` ones, `utf8mb4_bin` included) for keys that differ in spaces at
    the end. A collation that is not known is taken for one of those.
    """
    if column_type.kind == "float":
        return False
    if column_type.kind not in ("string", "text"):
        return True
    return column_type.collation.lower().endswith("_0900_bin")


def _client_order(column_type: ColumnType) -> bool:
    """Whether sorting the values of a column of this type here gives the
    order of the column's index: not for a string unless it is compared by its
    code points, which a `_bin` collation does."""
    if column_type.kind not in ("string", "text"):
        return True
    return column_type.collation.lower().endswith("_bin")


def _history_read(
    node: ResolvedNode,
    keys: tuple[KeySource, ...],
    key_outputs: tuple[tuple[str, int], ...],
    own: Sequence[ResolvedFeature],
) -> AggregateRead | CollectRead:
    table = node.table
    if node.collect is not None:
        spec = node.collect
        index = (*node.entity_key, spec.order_by.name)
        if table.schema.ordered_index_on(index) is None:
            raise errors.CollectNoOrderedIndexError(
                f"table {table.name} has no ordered index on ({', '.join(index)}), which the "
                "collect needs to find the most recent rows of an entity"
            )
        if not _client_order(table.schema.column(spec.order_by.name).type):
            # The server takes the most recent rows by the collation of the
            # column and gives them in no order; sorted here they would come
            # in another order, and the offline engines pick other rows.
            raise errors.UnservableError(
                f"the collect on table {table.name} orders by the string column "
                f"{spec.order_by.name}, whose collation does not order by code point; order "
                "by a number or a time, or give the column a _bin collation"
            )
        [feature] = [output.name for output in own if output.kind == COLLECT]
        return CollectRead(
            node.id,
            keys,
            (ronsql.collect_statement(node),),
            None,
            key_outputs,
            feature,
            tuple(column.name for column in spec.fields),
            spec.order_by.name,
            spec.ascending,
        )
    for output in own:
        if output.kind != AGGREGATE:
            continue
        spec = node.aggregate.output(output.source)
        if spec.function in ("min", "max") and not _exact_groups(
            table.schema.column(spec.columns[0].name).type
        ):
            raise errors.UnservableError(
                f"{output.source} of table {table.name} is the {spec.function} of a string whose "
                "collation is not known to order by code point: RonSQL compares by the "
                "collation and the offline engines by code point. Give the column a _0900_bin "
                "collation, or leave the feature out of the view"
            )
    grouped = None
    if len(keys) == 1 and _exact_groups(table.schema.column(keys[0].column).type):
        try:
            grouped = (ronsql.aggregate_statement(node, grouped=True),)
        except errors.GroupedStatementError:
            grouped = None
    outputs = tuple(
        (
            output.name,
            output.source,
            0 if node.aggregate.output(output.source).function == "count" else None,
        )
        for output in own
        if output.kind == AGGREGATE
    )
    single = (ronsql.aggregate_statement(node),)
    return AggregateRead(node.id, keys, single, grouped, key_outputs, outputs)


def _chain_read(
    node: ResolvedNode, keys: tuple[KeySource, ...], served: Collection[str]
) -> ChainRead:
    single = ronsql.chain_statements(node, served)
    grouped = None
    if len(keys) == 1 and _exact_groups(node.table.schema.column(keys[0].column).type):
        try:
            grouped = ronsql.chain_statements(node, served, grouped=True)
        except errors.GroupedStatementError:
            grouped = None
    names = tuple(
        output.name for sub in flatten(node)[1:] for output in sub.outputs if output.name in served
    )
    return ChainRead(node.id, keys, single, grouped, (), names)


def scan_rows(
    query: ResolvedQuery,
    serving_keys: Sequence[ServingKey],
    features: Sequence[ResolvedFeature],
    connection: Any,
    entry: Mapping[str, Any],
    limit: int | None = None,
    timeout: float | None = None,
) -> tuple[list[str], list[dict[str, Any]]]:
    """The most recent rows of one entity, and the names of their columns.

    Of a query with one collected table: the rows its collect folds, with the
    columns of the table's primary key and the collected fields under their
    own names, in the order of the collect. `limit` keeps the most recent of
    them. Of a query of one table without joins: the `limit` most recent rows
    of the entity with the columns `features`, newest first; the table's
    primary key has to end in its event time and have an ordered index.

    The entry gives the entity key: the primary key without the order column
    or the event time. Other serving keys in it are ignored.

    `timeout`, in seconds, bounds the request in place of the timeout of the
    connection.

    Raises `FeatureViewError` for any other query, `EntryError` for an entry
    without the entity key, ValueError for a limit that is not a positive
    integer or that the second form lacks, and `UnavailableError` for a read
    that runs out of time.
    Ported from VectorServer._scan_rows_ronsql and _scan_rows_feature_view of
    hopsworks-api.
    """
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
        raise ValueError(f"limit must be a positive integer or None, got {limit!r}")
    deadline = _Deadline(timeout)
    key_of = {(key.node_id, key.feature_name): key for key in serving_keys}
    values = _given(entry, {key.required_serving_key for key in serving_keys})
    root = query.root
    collects = [node for node in query.nodes if node.collect is not None]
    if len(collects) > 1:
        raise errors.FeatureViewError(
            "scan_vectors is ambiguous for a feature view with several collected tables: "
            "read the rows of each table, or the folded features with get_feature_vector"
        )
    if not collects and (len(query.nodes) > 1 or root.is_history):
        raise errors.FeatureViewError(
            "scan_vectors reads a feature view with one collected table, or one of a single "
            "table without joins"
        )
    node = collects[0] if collects else root
    table = node.table
    if collects:
        sources = _key_sources(node, key_of, False)
    else:
        key = table.primary_key
        if len(key) < 2 or key[-1] != table.event_time:
            raise errors.FeatureViewError(
                f"table {table.name} keeps no history per entity: scan_vectors needs a "
                "primary key that ends in the event time, after the entity key columns. "
                f"Found ({', '.join(key)})"
            )
        sources = _key_sources(node, key_of, False)[:-1]
    entity = _key(sources, values, None)
    if entity is None:
        raise errors.EntryError(
            f"scan_vectors needs the serving keys {[source.entry for source in sources]}"
        )

    if collects:
        read = _history_read(node, sources, (), node.outputs)
        template = ronsql.collect_statement(node, limit=limit)
        try:
            statement = ronsql.bind(template, entity)
        except errors.LiteralError:
            raise errors.EntryError(_NO_LITERAL) from None
        rows = _run(connection, template, statement, deadline)
        return list(template.types), read.ordered(rows)

    index = table.schema.ordered_index_on(table.primary_key)
    if index is None:
        raise errors.FeatureViewError(
            f"the primary key of table {table.name} has no ordered index, which scan_vectors "
            "needs to read the rows of an entity in order"
        )
    if limit is None:
        raise ValueError("scan_vectors needs a limit for a feature view without a collect")
    if root.filter is not None:
        raise errors.FeatureViewError(
            "scan_vectors does not apply the filter of a feature view without a collect, so "
            "it would return rows that the filter excludes"
        )
    if not features:
        raise errors.FeatureViewError("the feature view has no features to scan")
    bound = {"values": list(entity), "inclusive": True}
    columns = list(dict.fromkeys(feature.source for feature in features))
    newest_first = {
        "name": index.name,
        "key_columns": list(index.columns),
        "order": "desc",
        "ranges": [{"lower": bound, "upper": bound}],
    }
    rows = deadline.request(
        lambda left: connection._scan_rows(table, columns, limit, newest_first, left)
    )
    names = [feature.name for feature in features]
    return names, [{feature.name: row.get(feature.source) for feature in features} for row in rows]
