# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""The checks on a collect, an aggregate and the shape of the query around them.

Ported from the Hopsworks backend, which runs them when a query is converted
and when a feature view is created. Each rule has its own exception class under
`hops.errors.QueryError`. `hops.resolve.resolve` runs all of them; `validate`
runs them on a tree built by hand.

The backend applies the key layout rules only to a feature group that is online.
Every table here is a RonDB table, and its offline copy is read as the newest
row of each primary key, so the rules always apply: a table keeps the history of
an entity only when the order column is part of its primary key.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from hops import errors
from hops.sql.literals import base_type
from hops.sql.model import (
    AGGREGATE_FUNCTIONS,
    NARY_AGGREGATE_FUNCTIONS,
    ResolvedNode,
    ResolvedQuery,
    columns_read,
    history_filter_parts,
)

if TYPE_CHECKING:
    from hops.table import Table

# The backend reads these two from cluster settings (featurestore_max_collect_n,
# featurestore_max_collect_cells); the values are its defaults. A point-in-time
# read materialises N times the selected features per row, so the cells bound
# the size and not N alone.
MAX_COLLECT_N = 1000
MAX_COLLECT_CELLS = 20000
# 100 years. Generators multiply the window into microseconds; the cap keeps
# that far from overflow.
MAX_AGGREGATE_WINDOW_SECONDS = 100 * 365 * 24 * 3600

_INTEGER_TYPES = ("int", "integer", "bigint", "smallint", "tinyint", "long")
_NUMERIC_TYPES = (*_INTEGER_TYPES, "float", "double", "decimal")
_COMPLEX_TYPES = ("array", "map", "struct", "binary")


def is_integer_type(feature_type: str) -> bool:
    return base_type(feature_type) in _INTEGER_TYPES


def _is_complex(feature_type: str) -> bool:
    return base_type(feature_type) in _COMPLEX_TYPES


def _types(table: Table) -> dict[str, str]:
    return {column.name: column.type.feature_type for column in table.schema.columns}


def check_collect(table: Table, selected: Sequence[str], n: int, order_by: str | None) -> str:
    """Checks a collect of `selected` columns of `table` and returns the order
    column: `order_by`, or the table's event time when that is None. `selected`
    are column names as the user selected them, all columns of the table.
    Raises a `CollectError`. Ported from QueryController.convertCollect."""
    name = table.name
    if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
        raise errors.CollectInvalidNError(f"collect must be a positive integer, got: {n!r}")
    if n > MAX_COLLECT_N:
        raise errors.CollectTooLargeError(
            f"collect={n} exceeds the maximum allowed ({MAX_COLLECT_N})"
        )
    cells = n * max(len(selected), 1)
    if cells > MAX_COLLECT_CELLS:
        raise errors.CollectTooWideError(
            f"collect={n} over {len(selected)} selected features = {cells} collected cells "
            f"per row, exceeding the maximum ({MAX_COLLECT_CELLS})"
        )
    order = order_by if order_by is not None else table.event_time
    if order is None:
        raise errors.CollectNoOrderByError(
            f"collect requires an order_by column, but table {name} has no event time "
            "and none was given"
        )
    if not table.schema.has_column(order):
        raise errors.CollectOrderByNotFoundError(
            f"collect order_by column '{order}' is not a column of table {name}"
        )
    types = _types(table)
    primary = set(table.primary_key)
    values = [column for column in selected if column not in primary and column != order]
    if not values:
        raise errors.CollectNoValueFeaturesError(
            f"collect selects no value features on table {name} (only keys and the order "
            f"column '{order}'): there is nothing to collect. Select at least one value "
            "feature or drop collect."
        )
    for column in values:
        if _is_complex(types.get(column, "")):
            raise errors.CollectComplexTypeError(
                f"collect cannot serve the feature '{column}' of type {types[column]}: its "
                "values would reach the collected rows undecoded. Select scalar features."
            )
    key = table.primary_key
    if len(key) < 2 or key[-1] != order:
        raise errors.CollectKeyLayoutError(
            f"collect requires the order column '{order}' to be the last primary key column "
            f"of table {name}, preceded by the entity key column(s); found primary key "
            f"({', '.join(key)}). Declare the primary key as (entity..., {order})."
        )
    return order


def check_aggregate(
    table: Table,
    selected: Sequence[str],
    aggregate: Mapping[str, Sequence[str]],
    window: int | None,
) -> None:
    """Checks an aggregate on `table`. `aggregate` maps keys to functions as
    `Query.aggregate` normalises them; `window` is in seconds. `selected` are
    the selected column names: one that is neither a key nor the event time has
    to be aggregated. Raises an `AggregateError`.
    Ported from QueryController.convertAggregate, and for the last rule from
    TrainingDatasetController.collectFeatures."""
    name = table.name
    types = _types(table)
    outputs: set[str] = set()
    covered: set[str] = set()
    for key, functions in aggregate.items():
        if not functions:
            raise errors.AggregateNoFunctionsError(f"no aggregation functions given for '{key}'")
        fns = [fn.lower() if isinstance(fn, str) else "" for fn in functions]
        if key == "*":
            for fn in fns:
                if fn != "count":
                    raise errors.AggregateFunctionError(
                        f"the '*' key supports only 'count' (COUNT(*)), got '{fn}'"
                    )
        elif "," in key:
            parts = key.split(",")
            if len(parts) < 2 or any(not part for part in parts):
                raise errors.AggregateKeyError(
                    f"a greatest/least key must list two or more features, got '{key}'"
                )
            for part in parts:
                if part not in types:
                    raise errors.AggregateFeatureNotFoundError(
                        f"aggregate feature '{part}' is not a column of table {name}"
                    )
                # RonSQL computes GREATEST and LEAST over integers only.
                if not is_integer_type(types[part]):
                    raise errors.AggregateOperandTypeError(
                        f"greatest/least operand '{part}' has type '{types[part]}'; "
                        "integer operands only"
                    )
            for fn in fns:
                if fn not in NARY_AGGREGATE_FUNCTIONS:
                    raise errors.AggregateFunctionError(
                        "multi-feature keys support only "
                        f"{', '.join(NARY_AGGREGATE_FUNCTIONS)}, got '{fn}'"
                    )
            covered.update(parts)
        else:
            if key not in types:
                raise errors.AggregateFeatureNotFoundError(
                    f"aggregate feature '{key}' is not a column of table {name}"
                )
            for fn in fns:
                if fn not in AGGREGATE_FUNCTIONS:
                    raise errors.AggregateFunctionError(
                        f"unsupported aggregation function '{fn}' for feature '{key}'; "
                        f"allowed: {', '.join(AGGREGATE_FUNCTIONS)}"
                    )
                if fn in ("sum", "avg") and base_type(types[key]) not in _NUMERIC_TYPES:
                    raise errors.AggregateTypeError(
                        f"{fn.upper()} requires a numeric feature; '{key}' has type '{types[key]}'"
                    )
                if fn in ("min", "max") and _is_complex(types[key]):
                    raise errors.AggregateTypeError(
                        f"{fn.upper()} does not support the type '{types[key]}' of '{key}'"
                    )
            covered.add(key)
        for fn in fns:
            output = aggregate_output_name(key, fn)
            if output in outputs:
                raise errors.AggregateDuplicateOutputError(
                    f"duplicate aggregate output feature '{output}'"
                )
            outputs.add(output)
    event_time = table.event_time
    if window is not None:
        if isinstance(window, bool) or not isinstance(window, int) or window <= 0:
            raise errors.AggregateWindowError(
                f"the aggregation window must be a positive number of seconds, got: {window!r}"
            )
        if window > MAX_AGGREGATE_WINDOW_SECONDS:
            raise errors.AggregateWindowTooLongError(
                f"the aggregation window ({window}s) exceeds the maximum of "
                f"{MAX_AGGREGATE_WINDOW_SECONDS}s (100 years)"
            )
    if event_time is None:
        raise errors.AggregateNoEventTimeError(
            f"an aggregation requires table {name} to declare an event time: without it in "
            "the primary key there is no history per entity to aggregate"
        )
    if window is not None:
        # A date has no bound within a day, and the engines disagree on how
        # they compare one with a time; a number is not a time at all.
        if base_type(types[event_time]) != "timestamp":
            raise errors.AggregateWindowEventTimeTypeError(
                f"a windowed aggregation requires a timestamp event time; '{event_time}' "
                f"has type '{types[event_time]}'"
            )
        ttl = table.schema.ttl_seconds
        if ttl is not None and window > ttl:
            raise errors.AggregateWindowExceedsTtlError(
                f"window={window}s exceeds the time-to-live of table {name}, {ttl}s"
            )
    key_columns = table.primary_key
    if len(key_columns) < 2 or key_columns[-1] != event_time:
        raise errors.AggregateKeyLayoutError(
            f"an aggregation requires the event time '{event_time}' to be the last primary "
            f"key column of table {name}, preceded by the entity key column(s); found "
            f"primary key ({', '.join(key_columns)}). Declare the primary key as "
            f"(entity..., {event_time})."
        )
    for column in selected:
        if column not in key_columns and column != event_time and column not in covered:
            raise errors.AggregateUncoveredFeatureError(
                f"feature '{column}' is selected on an aggregate query but has no "
                "aggregation function; aggregate it or remove it from the selection"
            )


def aggregate_output_name(key: str, function: str) -> str:
    """The unprefixed name of one aggregate output: `<feature>_<function>`,
    `count` for the key `*`, and `<a>_<b>_<function>` for a key of several
    features. Ported from ConstructorController.aggregateOutputName."""
    return "count" if key == "*" else key.replace(",", "_") + "_" + function


def check_shape(query: ResolvedQuery) -> None:
    """Refuses the placements of a collect or an aggregate that no read computes.
    Raises a `PushdownShapeError`.

    Ported from ConstructorController: assertPushdownShapeSupported for every
    query, assertPushdownPitSupported for a point-in-time query and
    assertPushdownPerEntitySupported for the others.
    """
    root = query.root
    for join in root.joins:
        right = join.right
        if right.joins and any(node.is_history for node in _subtree(right)):
            raise errors.NestedHistoryError(
                f"a collect or aggregation under the join of table {right.table.name} is "
                "nested; join the collect or aggregate table directly to the root, without "
                "joins of its own"
            )
        if right.is_history:
            allowed = {*right.entity_key, right.order_column}
            not_exposed = [key.right.name for key in join.on if key.right.name not in allowed]
            if not_exposed:
                raise errors.HistoryJoinKeyError(
                    f"the collect or aggregation on table {right.table.name} is computed "
                    f"per entity and cannot be joined on {', '.join(not_exposed)}, which is "
                    "not part of its primary key"
                )
            if root.event_time is not None:
                for sibling in root.joins:
                    if sibling.right.event_time is None:
                        raise errors.HistorySiblingWithoutEventTimeError(
                            f"table {sibling.right.table.name} has no event time, which turns "
                            "point-in-time joins off for the query, and the collect or "
                            f"aggregation on table {right.table.name} needs them; give every "
                            "joined table an event time"
                        )

    history = query.history_nodes
    for node in history:
        if history_filter_parts(node)[2]:
            raise errors.MixedHistoryFilterError(
                f"the filter combines columns of the collect/aggregate table "
                f"{node.table.name} with columns of another table in one condition; its own "
                "rows are filtered before they are collected or aggregated. Combine the two "
                "with AND"
            )

    if query.point_in_time:
        _check_point_in_time(query, history)
    elif root.is_history:
        # One row per entity has no single value of any other column to join on.
        outside = [
            key.left.name
            for join in root.joins
            for key in join.on
            if key.left.name not in root.entity_key
        ]
        if outside:
            raise errors.HistoryRootJoinKeyError(
                f"table {root.table.name} is collected or aggregated into one row per "
                f"entity, which has no single value of the join key {', '.join(outside)}; "
                "join it on its entity key, or give every table of the query an event time"
            )

    for node in history:
        if not node.is_root and any(
            column.node_id == node.id for column in columns_read(root.filter)
        ):
            raise errors.FilterOnHistoryColumnsError(
                f"the query filter references columns of the collect/aggregate table "
                f"{node.table.name}, whose rows are collected or aggregated before the "
                "filter applies. Move the filter onto that table's own query"
            )


def history_ttl_seconds(node: ResolvedNode) -> int | None:
    """The time-to-live of the rows a collect or an aggregate folds, in
    seconds. None for a node that folds none and for a table without one.
    lakeSync does not copy the deletes of the purger by default, so the
    offline table still holds the rows RonDB has expired, and an offline read
    leaves them out by this bound.
    Ported from QueryController.resolveLookbacksRec."""
    return node.table.schema.ttl_seconds if node.is_history else None


def aggregate_reach_micros(node: ResolvedNode) -> int | None:
    """How far back from the row it is joined to an aggregate reaches in a
    point-in-time query, in microseconds, the bound included: its window or
    its time-to-live, whichever is shorter. None when it aggregates the whole
    history, and for a node that is not an aggregate. A row exactly one
    time-to-live old has expired, so that reach is a microsecond short of it.
    Ported from Query.getAggregateReachMicros."""
    if node.aggregate is None:
        return None
    window = node.aggregate.window_seconds
    reach = None if window is None else window * 1_000_000
    ttl = history_ttl_seconds(node)
    if ttl is None:
        return reach
    alive = ttl * 1_000_000 - 1
    return alive if reach is None else min(reach, alive)


def _check_history_ttl(root: ResolvedNode, history: Sequence[ResolvedNode]) -> None:
    """Ported from ConstructorController.historyTtlIncompatibility and
    timelineOrdinal. The rule on the column of the time-to-live is not the
    backend's, whose feature groups expire by event time only."""
    for node in history:
        name = node.table.name
        ttl = history_ttl_seconds(node)
        if ttl is not None:
            if ttl <= 0:
                raise errors.HistoryTtlEmptyError(
                    f"table {name} has a time-to-live of {ttl} seconds, which leaves its "
                    "history empty for every training row"
                )
            column = node.table.schema.ttl_column
            event_time = None if node.event_time is None else node.event_time.name
            if column is not None and event_time is not None and column != event_time:
                raise errors.HistoryTtlColumnError(
                    f"the time-to-live of table {name} is on column '{column}' and not on "
                    f"its event time '{event_time}'; a point-in-time read cannot tell which "
                    "of its rows had expired at a training row's time"
                )
            for timed in (node, root):
                kind = "" if timed.event_time is None else base_type(timed.event_time.type)
                if kind in ("", "timestamp") or (node.collect is not None and kind == "date"):
                    continue
                raise errors.HistoryTtlEventTimeTypeError(
                    f"the time-to-live of table {name} bounds its history at the event time "
                    f"of each training row, which event-time column "
                    f"'{timed.event_time.name}' of type '{timed.event_time.type}' in table "
                    f"{timed.table.name} does not support"
                )
        if node.is_root or aggregate_reach_micros(node) is None:
            continue
        kind = "" if root.event_time is None else base_type(root.event_time.type)
        if kind not in ("", "timestamp"):
            raise errors.WindowedAggregateEventTimeTypeError(
                f"event-time column '{root.event_time.name}' of table {root.table.name} has "
                f"type '{root.event_time.type}'; point-in-time windowed aggregations "
                "support timestamp event times only"
            )


def _check_point_in_time(query: ResolvedQuery, history: Sequence[ResolvedNode]) -> None:
    root = query.root
    for node in history:
        if node.collect is None:
            continue
        event_time = None if node.event_time is None else node.event_time.name
        if node.collect.order_by.name != event_time:
            raise errors.CollectOrderNotEventTimeError(
                f"collect on table {node.table.name} orders by "
                f"'{node.collect.order_by.name}', but a point-in-time join requires the "
                f"order column to be the table's event time ('{event_time}')"
            )
    for node in history:
        if not node.is_root and history_filter_parts(node)[1]:
            raise errors.HistoryFilterForeignColumnsError(
                f"the filter of the collect/aggregate table {node.table.name} references "
                "columns of another table, which do not exist where its rows are collected "
                "or aggregated. Move those conditions onto the filter of the query"
            )
    if root.is_history:
        for join in root.joins:
            if join.right.joins:
                raise errors.HistoryRootWithNestedJoinsError(
                    f"the collect or aggregation on the root table {root.table.name} "
                    f"cannot be combined with the nested joins of table "
                    f"{join.right.table.name} in a point-in-time query; join those tables "
                    "directly to the root"
                )
        for node in history:
            bounded = node.aggregate is not None and (
                node.aggregate.window_seconds is not None
                or node.table.schema.ttl_seconds is not None
            )
            if bounded and not node.is_root:
                raise errors.WindowedAggregateWithHistoryRootError(
                    f"the aggregation on table {node.table.name}, bounded by a window or a "
                    "time-to-live, cannot be combined with a collect or aggregation on the "
                    "root table in a point-in-time query"
                )
    _check_history_ttl(root, history)


def _subtree(node: ResolvedNode) -> list[ResolvedNode]:
    nodes = [node]
    for join in node.joins:
        nodes.extend(_subtree(join.right))
    return nodes


def validate(query: ResolvedQuery) -> None:
    """Runs every check of this module on a resolved tree. Raises the
    `QueryError` of the first rule that is broken."""
    for node in query.nodes:
        selected = [column.name for column in node.selected]
        if node.collect is not None and node.aggregate is not None:
            raise errors.AggregateWithCollectError(f"table: {node.table.name}")
        if node.collect is not None:
            check_collect(node.table, selected, node.collect.n, node.collect.order_by.name)
        if node.aggregate is not None:
            spec: dict[str, list[str]] = {}
            for output in node.aggregate.outputs:
                spec.setdefault(output.key, []).append(output.function)
            check_aggregate(node.table, selected, spec, node.aggregate.window_seconds)
    check_shape(query)
