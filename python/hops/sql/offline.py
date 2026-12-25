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
    flatten,
)
from hops.sql.naming import Naming
from hops.sql.source import Context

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
    a date, a text of either, or milliseconds since the epoch.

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
    know or that is a ring buffer, and the point-in-time shapes `hops.sql.pit`
    refuses.
    """
    dialect = dialect_of(dialect)
    if features is not None:
        query = _project(query, features)
    history_start = None
    for condition, bound in (("GREATER_THAN_OR_EQUAL", start_time), ("LESS_THAN", end_time)):
        if bound is None:
            continue
        comparison = _event_time_bound(query, condition, bound)
        if bound is start_time and query.root.is_history and query.point_in_time:
            # The start selects the rows of a collected or aggregated root after
            # their windows are computed, so that the first rows keep the events
            # before it. Ported from QueryController.appendEventTimeFilter.
            history_start = comparison.value
        else:
            query = _with_root_filter(query, comparison)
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


def _project(query: ResolvedQuery, names: Collection[str]) -> ResolvedQuery:
    wanted = set(names)
    unknown = wanted - {feature.name for feature in query.features}
    if unknown:
        raise errors.QueryError(f"not features of the query: {sorted(unknown)}")
    kept = tuple(feature for feature in query.features if feature.name in wanted)
    if not kept:
        raise errors.QueryError("the read selects no features")
    return replace(query, features=kept)


def _with_root_filter(query: ResolvedQuery, condition: FilterNode) -> ResolvedQuery:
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
        value = coerce_value((instant - _EPOCH) // _MILLISECOND, column.type)
    return Comparison(column, condition, value)


def _instant(value: Any) -> datetime:
    if isinstance(value, bool):
        raise errors.LiteralError(f"{value!r} is not a time")
    if isinstance(value, (int, float)):
        return _EPOCH + int(value) * _MILLISECOND
    if isinstance(value, date) and not isinstance(value, datetime):
        return datetime(value.year, value.month, value.day)
    return coerce_value(value, "timestamp")
