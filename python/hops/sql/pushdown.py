# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""Collect and aggregate in a query without a point-in-time join.

A node that collects or aggregates is read through a derived table under the
node's alias that gives one row per entity: the entity key columns and the
folded outputs. The conditions of the node's filter on its own columns apply
inside it, before the rows are ranked or grouped.

Ported from ConstructorController.buildCollectCteNode, collectParentPrune,
buildAggregateCteNode and the output rules of generateSQL.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import timedelta

from hops import errors
from hops.sql import filters
from hops.sql.dialect import Dialect, bare, clauses, free_name
from hops.sql.literals import base_type
from hops.sql.model import (
    AGGREGATE,
    COLLECT,
    AggregateOutput,
    ColumnRef,
    FilterNode,
    ResolvedFeature,
    ResolvedJoin,
    ResolvedNode,
    columns_read,
    conjunction,
    conjuncts,
    history_filter_parts,
)
from hops.sql.source import Context
from hops.validate import history_ttl_seconds

RANK = "hopsworks_collect_rank"
_CAST_FUNCTIONS = ("sum", "avg")


def derived_table(ctx: Context, node: ResolvedNode, join: ResolvedJoin | None = None) -> str:
    """The derived table of a collect or aggregate node under its alias.
    `join` is the join that brings the node in, None for the root."""
    if node.collect is not None:
        return collect_table(ctx, node, join)
    return aggregate_table(ctx, node)


def collect_table(ctx: Context, node: ResolvedNode, join: ResolvedJoin | None) -> str:
    """The newest `n` rows of each entity folded into an array of structs.

    The rows are always ranked newest first; `ascending` only orders the array.
    The order column is the first field of the struct, so sorting the array
    sorts by it.
    """
    dialect = ctx.dialect
    spec = node.collect
    quote = dialect.quote
    keys = [dialect.column(node.alias, key) for key in node.entity_key]
    values = [field.name for field in spec.fields[1:]]
    read = [*node.entity_key, spec.order_by.name, *values]
    rank = bare(free_name(RANK, read))
    newest = (
        f"ROW_NUMBER() OVER (PARTITION BY {', '.join(keys)} "
        f"ORDER BY {ctx.column(spec.order_by)} DESC)"
    )
    select = [*(dialect.column(node.alias, name) for name in read), dialect.alias(newest, rank)]
    more = [bound for bound in (_expiry_bound(ctx, node), _parent_prune(ctx, node, join)) if bound]
    where = _conjoin(_inside_filter(ctx, node, followed=bool(more)), *more)
    ranked = clauses(f"SELECT {', '.join(select)}", f"FROM {ctx.table(node)}", _where(where))

    struct = dialect.struct([(field.name, quote(field.name)) for field in spec.fields])
    folded = dialect.sort_array(dialect.collect_list(struct), spec.ascending)
    entity = ", ".join(quote(key) for key in node.entity_key)
    collapsed = clauses(
        f"SELECT {entity}, {dialect.alias(folded, quote(spec.output_name))}",
        f"FROM {dialect.alias('(' + ranked + ')', quote(node.alias + '_ranked'))}",
        f"WHERE {rank} <= {int(spec.n)}",
        f"GROUP BY {entity}",
    )
    return dialect.alias("(" + collapsed + ")", ctx.alias(node))


def aggregate_table(ctx: Context, node: ResolvedNode) -> str:
    """The aggregates of each entity's rows, cast to their declared types.

    With a window only the rows whose event time is at most that old count; the
    bound is `ctx.now` minus the window, printed as a literal, because the
    online statement is given its bound the same way.
    Raises ValueError when the node has a window and `ctx.now` is None.
    """
    dialect = ctx.dialect
    spec = node.aggregate
    quote = dialect.quote
    read = list(node.entity_key)
    for output in spec.outputs:
        read.extend(column.name for column in output.columns if column.name not in read)
    more = [_expiry_bound(ctx, node)]
    if spec.window_seconds is not None:
        bound = _now(ctx, node) - timedelta(seconds=spec.window_seconds)
        literal = dialect.literal(bound, spec.event_time.type)
        more.append(f"{ctx.column(spec.event_time)} >= {literal}")
    more = [bound for bound in more if bound]
    where = _conjoin(_inside_filter(ctx, node, followed=bool(more)), *more)
    source = clauses(
        f"SELECT {', '.join(dialect.column(node.alias, name) for name in read)}",
        f"FROM {ctx.table(node)}",
        _where(where),
    )

    entity = ", ".join(quote(key) for key in node.entity_key)
    outputs = [
        dialect.alias(
            cast_output(dialect, aggregate_call(dialect, output, _bare_column(dialect)), output),
            quote(output.name),
        )
        for output in spec.outputs
    ]
    aggregated = clauses(
        f"SELECT {', '.join([entity, *outputs])}",
        f"FROM {dialect.alias('(' + source + ')', quote(node.alias + '_src'))}",
        f"GROUP BY {entity}",
    )
    return dialect.alias("(" + aggregated + ")", ctx.alias(node))


def output_expression(ctx: Context, feature: ResolvedFeature) -> str:
    """How the outer select reads an output of a collect or aggregate node. A
    row without a match in a joined node counted no rows and collected none: a
    count reads as 0 and the array as empty, as in online serving."""
    node = ctx.query.node(feature.node_id)
    column = ctx.dialect.column(node.alias, feature.source)
    if node.is_root:
        return column
    if feature.kind == COLLECT:
        return f"COALESCE({column}, {ctx.dialect.empty_array()})"
    if feature.kind == AGGREGATE and node.aggregate.output(feature.source).function == "count":
        return f"COALESCE({column}, 0)"
    return column


def outer_filter(node: ResolvedNode) -> FilterNode | None:
    """The part of a history node's filter the outer statement applies: the
    conditions on other nodes. Those on its own columns are in its derived
    table."""
    return conjunction(history_filter_parts(node)[1])


def aggregate_call(
    dialect: Dialect, output: AggregateOutput, column: Callable[[ColumnRef], str]
) -> str:
    """One aggregate over the rows of a group or of a window frame, without
    its cast. `column` prints an operand.
    Ported from ConstructorController.aggregateCall."""
    if output.key == "*":
        return "COUNT(*)"
    columns = [column(operand) for operand in output.columns]
    if len(columns) > 1:
        return f"MAX({row_extremum(output.function, columns)})"
    return f"{output.function.upper()}({columns[0]})"


def row_extremum(function: str, columns: Sequence[str]) -> str:
    """The greatest or least of the columns of one row, NULL when one of them
    is: Spark and DuckDB skip a NULL operand of GREATEST and LEAST, RonSQL
    gives NULL for the row, which is the value the feature is served with.
    Ported from ConstructorController.rowExtremum."""
    any_null = " OR ".join(f"{column} IS NULL" for column in columns)
    return f"CASE WHEN {any_null} THEN NULL ELSE {function.upper()}({', '.join(columns)}) END"


def cast_output(dialect: Dialect, call: str, output: AggregateOutput) -> str:
    """A count, sum or average cast to the type the output is declared with,
    so that every engine gives the same type. An output without a type, which
    only a tree written by hand has, keeps the engine's.
    Ported from ConstructorController.castAggregateOutput."""
    if output.function == "count":
        return dialect.cast(call, "bigint")
    if output.function in _CAST_FUNCTIONS and output.type:
        return dialect.cast(call, output.type)
    return call


def _bare_column(dialect: Dialect) -> Callable[[ColumnRef], str]:
    return lambda column: dialect.quote(column.name)


def _now(ctx: Context, node: ResolvedNode):
    if ctx.now is None:
        raise ValueError(
            f"the collect or aggregation on table {node.table.name} is bounded by a window or a "
            "time-to-live; the statement needs the time it is counted back from"
        )
    return ctx.now


def _expiry_bound(ctx: Context, node: ResolvedNode) -> str | None:
    """The rows of a table with a time-to-live that RonDB still holds at
    `ctx.now`. The offline table keeps the expired ones.
    Ported from QueryController.boundHistoriesRec, which bounds the event
    time; a RonDB table expires by the column its time-to-live names."""
    ttl = history_ttl_seconds(node)
    if ttl is None:
        return None
    name = node.table.schema.ttl_column or (node.event_time and node.event_time.name)
    if name is None:
        return None
    column = node.column(name)
    bound = _now(ctx, node) - timedelta(seconds=ttl)
    kind = base_type(column.type)
    if kind == "date":
        bound = bound.date()
    elif kind != "timestamp":
        raise errors.QueryError(
            f"the time-to-live of table {node.table.name} is on column '{name}' of type "
            f"{column.type}, which an offline read cannot bound"
        )
    kept = f"{ctx.column(column)} > {ctx.dialect.literal(bound, column.type)}"
    if node.table.schema.column(name).nullable:
        # RonDB never expires a row without a time.
        return f"({ctx.column(column)} IS NULL OR {kept})"
    return kept


def _inside_filter(ctx: Context, node: ResolvedNode, followed: bool) -> str | None:
    """The node's conditions on its own columns. `followed` says another
    condition is added with AND, which an OR has to be parenthesised for."""
    inside = conjunction(history_filter_parts(node)[0])
    if inside is None:
        return None
    return filters.render(inside, ctx.dialect, ctx.column, 0, filters.UNDER_AND if followed else 0)


def _parent_prune(ctx: Context, node: ResolvedNode, join: ResolvedJoin | None) -> str | None:
    """`keys IN (SELECT DISTINCT keys of the parent)`: a joined collect ranks
    only the entities its parent has rows for. Applied when every join column
    is an entity key, so that whole entities are left out and never single rows
    of one, which would change which rows rank newest. Several keys are
    compared as `(a, b) IN (...)`, where the backend prints `ROW(a, b)`."""
    if join is None or any(key.right.name not in node.entity_key for key in join.on):
        return None
    parent = ctx.query.node(join.on[0].left.node_id)
    own = conjunction(
        part
        for part in conjuncts(parent.filter)
        if all(column.node_id == parent.id for column in columns_read(part))
    )
    scan = clauses(
        f"SELECT DISTINCT {', '.join(ctx.column(key.left) for key in join.on)}",
        f"FROM {ctx.table(parent)}",
        _where(None if own is None else filters.render(own, ctx.dialect, ctx.column)),
    )
    probe = ", ".join(ctx.column(key.right) for key in join.on)
    if len(join.on) > 1:
        probe = f"({probe})"
    return f"{probe} IN ({scan})"


def _conjoin(*conditions: str | None) -> str | None:
    given = [condition for condition in conditions if condition]
    return " AND ".join(given) if given else None


def _where(condition: str | None) -> str | None:
    return None if condition is None else f"WHERE {condition}"
