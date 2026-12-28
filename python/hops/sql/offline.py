# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""The offline statement of a resolved query, for DuckDB or Spark."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from typing import Any

from hops import errors
from hops.sql import pit, select
from hops.sql.dialect import Dialect, dialect_of
from hops.sql.literals import base_type, coerce_value
from hops.sql.model import (
    AND,
    BoolOp,
    Comparison,
    FilterNode,
    ResolvedQuery,
    columns_read,
    flatten,
)
from hops.sql.naming import Naming
from hops.sql.source import Context, check_text_key

_EPOCH = datetime(1970, 1, 1)
_MILLISECOND = timedelta(milliseconds=1)


def generate(
    query: ResolvedQuery,
    dialect: str | Dialect,
    naming: Naming,
    *,
    now: datetime | None = None,
    start_time: Any = None,
    end_time: Any = None,
    features: Collection[str] | None = None,
) -> str:
    """The statement that reads `query` from the relations `naming` gives.

    `start_time` and `end_time` bound the event time of the root's rows: from
    `start_time` on, before `end_time`. Each is a datetime (without zone: UTC),
    a date, a text of either, or milliseconds since the epoch. An event time
    that is a number holds whole milliseconds, and a bound between two of them
    counts from the next. An event time that is a date is compared with the
    day of the bound, as in Hopsworks.

    `now` is the instant the window of an aggregate is counted back from, as a
    datetime in UTC; the time of the call when None. A statement is valid for
    that instant only.

    `features` names the features to read, in the query's order; all when None.

    A point-in-time query is printed with ASOF joins for a dialect that has
    them and in the rank form otherwise, and in the rank form in every dialect
    when an aggregate with a window or a time-to-live is joined to the root.
    For a collected or aggregated root of such a query, `start_time` selects
    its rows without cutting the history of the first of them.

    Raises `hops.errors.QueryError` for a name that is not a feature, an
    event time bound on a root without event time, a table the naming does not
    know or that is a ring buffer, the point-in-time shapes `hops.sql.pit`
    refuses, a string key whose collation the engines do not have (see
    `hops.sql.source.check_text_key`), an output of a collect or an aggregate that has the name of a
    key column of its table, and a filter that reads columns of another
    table that is collected or aggregated.
    """
    dialect = dialect_of(dialect)
    if features is not None:
        query = _project(query, features)
    _check_history_relations(query)
    _check_text_keys(query)
    history_start = None
    if start_time is not None:
        start = _event_time_bound(query, "GREATER_THAN_OR_EQUAL", start_time)
        if query.root.is_history and query.point_in_time:
            # The start selects the rows of a collected or aggregated root after
            # their windows are computed, so that the first rows keep the events
            # before it. Ported from QueryController.appendEventTimeFilter.
            history_start = start.value
        else:
            query = with_root_filter(query, start)
    if end_time is not None:
        query = with_root_filter(query, _event_time_bound(query, "LESS_THAN", end_time))
    if now is None:
        now = datetime.now(timezone.utc)
    if now.tzinfo is not None:
        now = now.astimezone(timezone.utc).replace(tzinfo=None)
    if not query.point_in_time:
        return select.statement(Context.of(query, dialect, naming, now=now))
    return pit.statement(
        Context.of(
            query,
            dialect,
            naming,
            now=now,
            extra_columns=pit.extra_columns(query, dialect),
            history_start=history_start,
        )
    )


def _check_history_relations(query: ResolvedQuery) -> None:
    """A collect or an aggregate is read through a relation that gives the key
    columns of its table and its outputs, by name. Refuses what cannot be read
    from one: an output with the name of a key column, which the backend
    prints as two columns of one name, and a filter of another table on its
    columns, which are folded before that filter applies."""
    for node in query.history_nodes:
        if node.collect is not None:
            outputs = [node.collect.output_name]
        else:
            outputs = [output.name for output in node.aggregate.outputs]
        keys = {*node.entity_key}
        if query.point_in_time:
            keys.add(node.order_column)
            keys.update(key.left.name for join in node.joins for key in join.on)
        # The engines compare names without case.
        taken = {key.lower() for key in keys}
        for output in outputs:
            if output.lower() in taken:
                raise errors.OutputNameCollisionError(
                    f"the collect or aggregation on table {node.table.name} gives '{output}', "
                    "which is also the name of a key column of that table; an offline "
                    "statement cannot tell the two apart"
                )
    for node in query.nodes:
        for column in columns_read(select.node_filter(node)):
            other = query.node(column.node_id)
            if other.id != node.id and other.is_history:
                raise errors.FilterOnHistoryColumnsError(
                    f"the filter of table {node.table.name} references columns of the "
                    f"collect/aggregate table {other.table.name}, whose rows are collected or "
                    "aggregated before the filter applies. Move the filter onto that table's "
                    "own query"
                )


def _check_text_keys(query: ResolvedQuery) -> None:
    """Refuses the strings the statement groups by or joins on that RonDB
    compares otherwise than the engines."""
    for node in query.nodes:
        for name in node.entity_key if node.is_history else ():
            check_text_key(node.table, name)
        for join in node.joins:
            for key in join.on:
                check_text_key(node.table, key.left.name)
                check_text_key(join.right.table, key.right.name)


def _project(query: ResolvedQuery, names: Collection[str]) -> ResolvedQuery:
    wanted = set(names)
    unknown = wanted - {feature.name for feature in query.features}
    if unknown:
        raise errors.QueryError(f"not features of the query: {sorted(unknown)}")
    kept = tuple(feature for feature in query.features if feature.name in wanted)
    if not kept:
        raise errors.QueryError("the read selects no features")
    return replace(query, features=kept)


def with_root_filter(query: ResolvedQuery, condition: FilterNode) -> ResolvedQuery:
    """Ported from QueryController.appendFilter."""
    current = query.root.filter
    root = replace(
        query.root, filter=condition if current is None else BoolOp(AND, current, condition)
    )
    return replace(query, root=root, nodes=flatten(root))


def _event_time_bound(query: ResolvedQuery, condition: str, bound: Any) -> Comparison:
    """Ported from QueryController.appendEventTimeFilter and
    FilterController.convertToEventTimeFeatureValue: the bound as a value of
    the event time column, a number of milliseconds for a column that is
    neither a timestamp nor a date."""
    column = query.root.event_time
    if column is None:
        raise errors.QueryError(
            f"table {query.root.table.name} declares no event time, so its rows cannot be "
            "bounded by start_time and end_time"
        )
    instant = _instant(bound)
    kind = base_type(column.type)
    if kind == "timestamp":
        value: Any = instant
    elif kind == "date":
        value = instant.date()
    else:
        # Rounded up: a whole millisecond is at or after the bound exactly when
        # it is at or after the next whole one, and before it likewise.
        value = coerce_value(-((_EPOCH - instant) // _MILLISECOND), column.type)
    return Comparison(column, condition, value)


def _instant(value: Any) -> datetime:
    if isinstance(value, bool):
        raise errors.LiteralError(f"{value!r} is not a time")
    if isinstance(value, (int, float)):
        return _EPOCH + timedelta(milliseconds=value)
    if isinstance(value, date) and not isinstance(value, datetime):
        return datetime(value.year, value.month, value.day)
    return coerce_value(value, "timestamp")
