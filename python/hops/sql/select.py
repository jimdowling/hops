# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""The statement of a query without a point-in-time join.

Ported from ConstructorController.generateSQL, JoinController.buildJoinNode and
FilterController.buildFilterNode. One departure: the limit of the query is part
of the statement, where the backend leaves it to the client.

A clause starts on a new line, as the backend's unparser breaks them.
"""

from __future__ import annotations

from hops.sql import filters, pushdown
from hops.sql.dialect import clauses
from hops.sql.model import COLUMN, FilterNode, ResolvedFeature, ResolvedJoin, ResolvedNode
from hops.sql.source import Context


def statement(ctx: Context) -> str:
    """The SELECT of `ctx.query`, which is not point-in-time."""
    query = ctx.query
    joins = flattened_joins(query.root)
    where = filters.right_nested(
        [node_filter(query.root), *(node_filter(join.right) for join in reversed(joins))]
    )
    return clauses(
        f"SELECT {select_list(ctx)}",
        f"FROM {from_item(ctx, query.root)}",
        *(
            f"{join.type} JOIN {from_item(ctx, join.right, join)} ON {on_condition(ctx, join)}"
            for join in joins
        ),
        where_clause(ctx, where),
        None if query.limit is None else ctx.dialect.limit(query.limit),
    )


def select_list(ctx: Context) -> str:
    return ", ".join(
        ctx.dialect.alias(feature_expression(ctx, feature), ctx.dialect.quote(feature.name))
        for feature in ctx.query.features
    )


def feature_expression(ctx: Context, feature: ResolvedFeature) -> str:
    if feature.kind == COLUMN and not ctx.query.node(feature.node_id).is_history:
        return ctx.dialect.column(ctx.query.node(feature.node_id).alias, feature.source)
    return pushdown.output_expression(ctx, feature)


def flattened_joins(root: ResolvedNode) -> list[ResolvedJoin]:
    """Every join of the tree in the order the statement lists them: the joins
    of the root, then the joins under each of them, a join before the joins
    under it. Ported from ConstructorController.collectNestedJoin."""
    joins = list(root.joins)

    def nested(node: ResolvedNode) -> None:
        for join in node.joins:
            joins.append(join)
            nested(join.right)

    for join in root.joins:
        nested(join.right)
    return joins


def from_item(ctx: Context, node: ResolvedNode, join: ResolvedJoin | None = None) -> str:
    """What the statement reads for a node, under the node's alias."""
    if node.is_history:
        return pushdown.derived_table(ctx, node, join)
    return ctx.table(node)


def on_condition(ctx: Context, join: ResolvedJoin, *more: str) -> str:
    """The key equalities of a join, each side under the alias of its own
    node, followed by `more` conditions."""
    pairs = [f"{ctx.column(key.left)} = {ctx.column(key.right)}" for key in join.on]
    return " AND ".join([*pairs, *more])


def node_filter(node: ResolvedNode) -> FilterNode | None:
    """The filter of a node that the statement applies after the joins. A
    collect or aggregate node applies the conditions on its own columns
    itself."""
    return pushdown.outer_filter(node) if node.is_history else node.filter


def where_clause(ctx: Context, condition: FilterNode | None) -> str | None:
    if condition is None:
        return None
    return "WHERE " + filters.render(condition, ctx.dialect, ctx.column)
