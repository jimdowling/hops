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

from datetime import timedelta

from hops.sql import filters
from hops.sql.dialect import bare, clauses
from hops.sql.model import (
    AGGREGATE,
    COLLECT,
    AggregateOutput,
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
    rank = bare(RANK)
    keys = [dialect.column(node.alias, key) for key in node.entity_key]
    values = [field.name for field in spec.fields[1:]]
    read = [*node.entity_key, spec.order_by.name, *values]
    newest = (
        f"ROW_NUMBER() OVER (PARTITION BY {', '.join(keys)} "
        f"ORDER BY {ctx.column(spec.order_by)} DESC)"
    )
    select = [*(dialect.column(node.alias, name) for name in read), dialect.alias(newest, rank)]
    prune = _parent_prune(ctx, node, join)
    where = _conjoin(_inside_filter(ctx, node, followed=prune is not None), prune)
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
    where = _inside_filter(ctx, node, followed=spec.window_seconds is not None)
    if spec.window_seconds is not None:
        if ctx.now is None:
            raise ValueError(
                f"the aggregation on table {node.table.name} has a window; the statement "
                "needs the time it is counted back from"
            )
        bound = ctx.now - timedelta(seconds=spec.window_seconds)
        literal = dialect.literal(bound, spec.event_time.type)
        where = _conjoin(where, f"{ctx.column(spec.event_time)} >= {literal}")
    source = clauses(
        f"SELECT {', '.join(dialect.column(node.alias, name) for name in read)}",
        f"FROM {ctx.table(node)}",
        _where(where),
    )

    entity = ", ".join(quote(key) for key in node.entity_key)
    outputs = [
        dialect.alias(_aggregate_call(ctx, output), quote(output.name)) for output in spec.outputs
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


def _aggregate_call(ctx: Context, output: AggregateOutput) -> str:
    """Ported from ConstructorController.aggregateCall, rowExtremum and
    castAggregateOutput."""
    dialect = ctx.dialect
    columns = [dialect.quote(column.name) for column in output.columns]
    if output.key == "*":
        call = "COUNT(*)"
    elif len(columns) > 1:
        # Spark and DuckDB skip a NULL operand of GREATEST and LEAST; RonSQL
        # gives NULL for the row, which is the value the feature is served with.
        any_null = " OR ".join(f"{column} IS NULL" for column in columns)
        row = f"{output.function.upper()}({', '.join(columns)})"
        call = f"MAX(CASE WHEN {any_null} THEN NULL ELSE {row} END)"
    else:
        call = f"{output.function.upper()}({columns[0]})"
    if output.function == "count":
        return dialect.cast(call, "bigint")
    if output.function in _CAST_FUNCTIONS:
        return dialect.cast(call, output.type)
    return call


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


def _conjoin(left: str | None, right: str | None) -> str | None:
    if left is None or right is None:
        return left if right is None else right
    return f"{left} AND {right}"


def _where(condition: str | None) -> str | None:
    return None if condition is None else f"WHERE {condition}"
