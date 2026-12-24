# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""The statement of a point-in-time query: every row of the root gets, of each
joined table, the row that was newest at the root row's event time.

Two forms. An engine with ASOF joins gets the flat join with each join turned
into an ASOF join (ported from ConstructorController.generateSQL with pitQuery).
Any other engine gets the rank form: one WITH query per join that ranks the
joined rows of each root row by event time and keeps the newest, joined back
together in the body (ported from PitJoinController).

A table joined under a join of the root is compared with the root's event time
too, in both forms.

Only plain nodes are generated here. A collected or aggregated node under a
point-in-time join is refused. Its plans plug in at `_relation`, which gives
what the statement reads for a node (the running window, the timeline of the
labels or the windowed timeline in place of the table), at
`hops.sql.select.feature_expression` for how the outer select reads its
outputs, and at `_RankForm.direct`, whose WITH query needs no rank for a
relation that has one row per root row already.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from hops import errors
from hops.sql import filters
from hops.sql.dialect import Dialect, bare, clauses
from hops.sql.model import (
    INNER,
    LEFT,
    AliasConvention,
    ColumnRef,
    ResolvedJoin,
    ResolvedNode,
    ResolvedQuery,
    columns_read,
)
from hops.sql.select import flattened_joins, on_condition, select_list, where_clause
from hops.sql.source import Context

# Names the Hopsworks clients and the query service know; they stay as they are.
RANK = "pit_rank_hopsworks"
JOIN_QUERY = "right_fg"
NESTED_QUERY = "nested_fg"
KEY_PREFIX = "join_pk_"
TIME_PREFIX = "join_evt_"
# Engines want an alias on a subquery; nothing refers to it.
_SUBQUERY = "NA"


def statement(ctx: Context) -> str:
    """The statement of `ctx.query`, which is point-in-time, in the form the
    dialect's engine reads.

    Raises NotImplementedError for a query with a collected or aggregated node,
    and `hops.errors.QueryError` for a joined table without event time and for
    a filter of a joined table that reads another table's columns.
    """
    check(ctx.query)
    return asof_statement(ctx) if ctx.dialect.asof_join else rank_statement(ctx)


def extra_columns(query: ResolvedQuery) -> dict[int, tuple[str, ...]]:
    """What the rank form reads on top of `hops.sql.source.node_columns`: the
    primary key of the root, which names its rows across the WITH queries."""
    return {query.root.id: query.root.table.primary_key}


def check(query: ResolvedQuery) -> None:
    root = query.root
    for node in query.nodes:
        if node.is_history:
            raise _not_generated(node)
        if node.event_time is None:
            raise errors.QueryError(
                f"table {node.table.name} declares no event time and is part of a "
                "point-in-time query; every table of such a query needs one"
            )
        if node is not root and any(
            column.node_id != node.id for column in columns_read(node.filter)
        ):
            # Its filter applies to its rows before the newest is picked, where
            # no other table is in reach.
            raise errors.QueryError(
                f"the filter of the joined table {node.table.name} reads columns of another "
                "table, which a point-in-time join cannot apply before it picks the row; "
                "move those conditions to the filter of the query"
            )


def _not_generated(node: ResolvedNode) -> NotImplementedError:
    kind = "collect" if node.collect is not None else "aggregation"
    return NotImplementedError(
        f"the {kind} on table {node.table.name} is under a point-in-time join; these "
        "statements are step 11 of the hops plan and are not generated yet"
    )


def _relation(ctx: Context, node: ResolvedNode, join: ResolvedJoin | None = None) -> str:
    """What the statement reads for a node, under the node's alias. `join` is
    the join that brings the node in, None for the root.

    The own filter of a joined table is applied before the join picks the
    newest row: the table is wrapped in a subquery of the same alias. The
    filter of the root is the WHERE of the statement.
    Ported from JoinController.wrapJoinedFgWithFilter.
    """
    if node.is_history:
        raise _not_generated(node)
    table = ctx.table(node)
    if join is None or node.filter is None:
        return table
    inner = clauses("SELECT *", f"FROM {table}", where_clause(ctx, node.filter))
    return ctx.dialect.alias(f"({inner})", bare(node.alias))


def asof_statement(ctx: Context) -> str:
    query = ctx.query
    root = query.root
    root_time = ctx.column(root.event_time)
    joins = [
        f"ASOF {join.type} JOIN {_relation(ctx, join.right, join)} ON "
        + on_condition(ctx, join, f"{root_time} >= {ctx.column(join.right.event_time)}")
        for join in flattened_joins(root)
    ]
    return clauses(
        f"SELECT {select_list(ctx)}",
        f"FROM {_relation(ctx, root)}",
        *joins,
        where_clause(ctx, root.filter),
        None if query.limit is None else ctx.dialect.limit(query.limit),
    )


@dataclass(frozen=True)
class _Column:
    """A column of a WITH query: `expression` under `alias`. `order` places it
    among the columns carried through a chain of nested joins."""

    alias: str
    expression: str
    order: str = ""


class _RankForm:
    def __init__(self, ctx: Context, strict: bool) -> None:
        self.ctx = ctx
        self.strict = strict
        self.dialect = ctx.dialect
        self.query = ctx.query
        self.root = ctx.query.root
        root_filter = self.root.filter
        read = columns_read(root_filter)
        # A filter on the root alone selects the rows to join, inside the WITH
        # queries. Any other filter of the root applies to the joined result,
        # and the WITH queries give it the columns it reads.
        self.pushed = root_filter is not None and all(c.node_id == self.root.id for c in read)
        self.outer_columns: tuple[ColumnRef, ...] = () if self.pushed else read
        self.queries: list[str] = []
        # Which WITH query gives the columns of each node, and under which name.
        self.given_by: dict[int, str] = {}
        self.names: dict[tuple[int, str], str] = {}

    def quoted(self, node: ResolvedNode, name: str) -> str:
        return self.dialect.column(node.alias, name)

    def exposed(self, node: ResolvedNode) -> list[_Column]:
        """The columns a WITH query gives for a node: its features, then the
        columns the outer filter reads that are not among them, under the
        node's prefix."""
        pairs = [(f.source, f.name) for f in self.query.features if f.node_id == node.id]
        sources = {source for source, _ in pairs}
        for column in self.outer_columns:
            if column.node_id == node.id and column.name not in sources:
                sources.add(column.name)
                pairs.append((column.name, (node.prefix or "") + column.name))
        for source, alias in pairs:
            self.names.setdefault((node.id, source), alias)
        return [_Column(alias, self.quoted(node, source), alias) for source, alias in pairs]

    def helpers(self, keys: Iterable[str]) -> list[_Column]:
        """The columns the WITH queries are joined on: `keys` of the root and
        its event time. Ported from PitJoinController.spineJoinFeatures."""
        root = self.root
        columns = [
            _Column(KEY_PREFIX + key, self.quoted(root, key), key) for key in dict.fromkeys(keys)
        ]
        time = root.event_time.name
        columns.append(_Column(TIME_PREFIX + time, self.quoted(root, time), time))
        return columns

    def root_key(self) -> list[str]:
        key = self.root.table.primary_key
        return [name for name in self.root.table.schema.column_names if name in key]

    def select(self, columns: Sequence[_Column]) -> list[str]:
        quote = self.dialect.quote
        return [self.dialect.alias(column.expression, quote(column.alias)) for column in columns]

    def rank(self, partition: Sequence[str], newest: ResolvedNode) -> str:
        over = (
            f"RANK() OVER (PARTITION BY {', '.join(partition)} "
            f"ORDER BY {self.ctx.column(newest.event_time)} DESC)"
        )
        return self.dialect.alias(over, bare(RANK))

    def add(self, name: str, subquery: str) -> None:
        """Ported from PitJoinController.wrapSubQueries."""
        ranked = self.dialect.alias(f"({subquery})", bare(_SUBQUERY))
        newest = clauses("SELECT *", f"FROM {ranked}", f"WHERE {self.dialect.quote(RANK)} = 1")
        self.queries.append(f"{bare(name)} AS ({newest})")

    def root_where(self) -> str | None:
        return where_clause(self.ctx, self.root.filter) if self.pushed else None

    def distinct_root(self, columns: Iterable[str]) -> str:
        """The root reduced to the distinct values of `columns`, so that root
        rows that share them are not multiplied by a WITH query.
        Ported from PitJoinController.generateOverDistinctSpine."""
        root = self.root
        names = ", ".join(self.quoted(root, name) for name in dict.fromkeys(columns))
        distinct = clauses(
            f"SELECT DISTINCT {names}", f"FROM {_relation(self.ctx, root)}", self.root_where()
        )
        return self.dialect.alias(f"({distinct})", self.ctx.alias(root))

    def direct(self, index: int, join: ResolvedJoin, others: Sequence[ResolvedJoin]) -> None:
        """The WITH query of a join of the root to a table without joins of its
        own. The first gives every root row with the root's features; each
        other gives one row per distinct value of its join keys and event time.
        Ported from PitJoinController.generateSubQueries."""
        ctx, root, right = self.ctx, self.root, join.right
        name = f"{JOIN_QUERY}{index}"
        keys = [key.left.name for key in join.on]
        time = root.event_time.name
        right_columns = self.exposed(right)
        if index == 0:
            root_columns = self.exposed(root)
            other_keys = [key.left.name for other in others for key in other.on]
            helpers = self.helpers([*self.root_key(), *other_keys])
            source = _relation(ctx, root)
            where = self.root_where()
        else:
            root_columns = []
            helpers = self.helpers(keys)
            source = self.distinct_root([*keys, time])
            where = None
        if self.query.convention is AliasConvention.PERSISTED:
            # A stored view lists the features of both tables in the view's order.
            order = {feature.name: at for at, feature in enumerate(self.query.features)}
            features = sorted(
                [*root_columns, *right_columns], key=lambda c: order.get(c.alias, len(order))
            )
            columns = [*features, *helpers]
        else:
            columns = [*root_columns, *helpers, *right_columns]
        if self.strict:
            _distinct_columns(columns, True)
        partition = [*(self.quoted(root, key) for key in keys), self.quoted(root, time)]
        newer = f"{self.quoted(root, time)} >= {ctx.column(right.event_time)}"
        self.add(
            name,
            clauses(
                f"SELECT {', '.join([*self.select(columns), self.rank(partition, right)])}",
                f"FROM {source}",
                f"{join.type} JOIN {_relation(ctx, right, join)} ON "
                + on_condition(ctx, join, newer),
                where,
            ),
        )
        self.given_by[right.id] = name
        if index == 0:
            self.given_by[root.id] = name

    def chain(self, join: ResolvedJoin | None, branch: int) -> tuple[str, str]:
        """The WITH queries of a join of the root with the joins under it, one
        query per join, each reading the one before. Without `join` the chain
        runs over every join of the tree and starts from all rows of the root;
        with it, from the distinct join keys of the root. Returns the name of
        the last query and the type the body joins it with.
        Ported from PitJoinController.wrapNestedJoins and generateNestedJoinQueries."""
        ctx, root, dialect = self.ctx, self.root, self.dialect
        whole = join is None
        steps = _joins_under(root) if whole else [join, *_joins_under(join.right)]
        time = root.event_time.name
        if whole:
            carried = [
                *(_key_column(ctx, key.left) for other in root.joins for key in other.on),
                *self.exposed(root),
                *self.helpers(self.root_key()),
            ]
        else:
            carried = self.helpers(key.left.name for key in join.on)
        name = ""
        for level, step in enumerate(steps):
            right = step.right
            previous = name
            last = level == len(steps) - 1
            name = f"{JOIN_QUERY}0" if whole and last else f"{NESTED_QUERY}{level}_{branch}"
            # The keys the joins under `right` are made on travel with the rows.
            foreign = [_key_column(ctx, key.left) for under in right.joins for key in under.on]
            columns = _distinct_columns([*foreign, *carried], self.strict)
            columns.sort(key=lambda column: (column.order, column.alias))
            columns = _distinct_columns([*columns, *self.exposed(right)], self.strict)
            where = None
            if level == 0:
                left_keys = [ctx.column(key.left) for key in step.on]
                left_time = self.quoted(root, time)
                if whole:
                    source = _relation(ctx, root)
                    where = self.root_where()
                else:
                    source = self.distinct_root(_root_columns(columns, root, dialect))
            else:
                source = dialect.quote(previous)
                left_keys = [dialect.column(previous, key.left.name) for key in step.on]
                left_time = dialect.column(previous, TIME_PREFIX + time)
            on = [
                *(f"{left} = {ctx.column(key.right)}" for left, key in zip(left_keys, step.on)),
                f"{left_time} >= {ctx.column(right.event_time)}",
            ]
            select = [*self.select(columns), self.rank([*left_keys, left_time], right)]
            self.add(
                name,
                clauses(
                    f"SELECT {', '.join(select)}",
                    f"FROM {source}",
                    f"{step.type} JOIN {_relation(ctx, right, step)} ON {' AND '.join(on)}",
                    where,
                ),
            )
            carried = [
                _Column(column.alias, dialect.column(name, column.alias), column.alias)
                for column in columns
            ]
        for step in steps:
            self.given_by[step.right.id] = name
        if whole:
            self.given_by[root.id] = name
        # Rows a join of the chain drops are dropped from the result, as in the
        # ASOF form. The backend joins with the type of the last join instead.
        dropped = any(step.type == INNER for step in steps)
        return name, INNER if dropped else LEFT

    def body_column(self, column: ColumnRef) -> str:
        name = self.names[(column.node_id, column.name)]
        return self.dialect.column(self.given_by[column.node_id], name)

    def statement(self) -> str:
        ctx, query, root, dialect = self.ctx, self.query, self.root, self.dialect
        direct = [join for join in root.joins if not join.right.joins]
        first = f"{JOIN_QUERY}0"
        time = TIME_PREFIX + root.event_time.name
        body_joins: list[str] = []

        def joined(name: str, kind: str, keys: Iterable[str]) -> str:
            on = [*(KEY_PREFIX + key for key in dict.fromkeys(keys)), time]
            pairs = [f"{dialect.column(first, key)} = {dialect.column(name, key)}" for key in on]
            return f"{kind} JOIN {bare(name)} ON {' AND '.join(pairs)}"

        if not direct:
            self.chain(None, 0)
        else:
            for index, join in enumerate(direct):
                self.direct(index, join, [other for other in root.joins if other is not join])
                if index:
                    body_joins.append(
                        joined(f"{JOIN_QUERY}{index}", join.type, (k.left.name for k in join.on))
                    )
            for branch, join in enumerate(root.joins):
                if join.right.joins:
                    name, kind = self.chain(join, branch)
                    body_joins.append(joined(name, kind, (k.left.name for k in join.on)))

        features = [
            dialect.alias(
                dialect.column(self.given_by[feature.node_id], feature.name),
                dialect.quote(feature.name),
            )
            for feature in query.features
        ]
        outer = None
        if root.filter is not None and not self.pushed:
            outer = "WHERE " + filters.render(root.filter, dialect, self.body_column)
        body = clauses(f"SELECT {', '.join(features)}", f"FROM {bare(first)}", *body_joins, outer)
        return clauses(
            f"WITH {', '.join(self.queries)} ({body})",
            None if query.limit is None else ctx.dialect.limit(query.limit),
        )


def _joins_under(node: ResolvedNode) -> list[ResolvedJoin]:
    """Every join under `node`, a join before the joins under it."""
    joins: list[ResolvedJoin] = []
    for join in node.joins:
        joins.append(join)
        joins.extend(_joins_under(join.right))
    return joins


def _key_column(ctx: Context, key: ColumnRef) -> _Column:
    """A join key carried through a chain under its own name."""
    return _Column(key.name, ctx.column(key), key.name)


def _distinct_columns(columns: Sequence[_Column], strict: bool) -> list[_Column]:
    """One column per name, the first of each. Two columns of one name have
    to be the same column; when `strict`, a second one that is not raises
    `hops.errors.QueryError`. The backend keeps the first and reads it for
    both."""
    kept: dict[str, _Column] = {}
    for column in columns:
        known = kept.setdefault(column.alias, column)
        if strict and known.expression != column.expression:
            raise errors.QueryError(
                f"a point-in-time join in the rank form would name both {known.expression} "
                f"and {column.expression} {column.alias!r}; give one of the two joins a prefix"
            )
    return list(kept.values())


def _root_columns(columns: Sequence[_Column], root: ResolvedNode, dialect: Dialect) -> list[str]:
    """The columns of the root that `columns` read, in their order."""
    names = {dialect.column(root.alias, name): name for name in root.table.schema.column_names}
    return [names[column.expression] for column in columns if column.expression in names]


def rank_statement(ctx: Context, strict: bool = True) -> str:
    """The rank form. When `strict`, a statement in which two different
    columns of one WITH query would get the same name is refused with
    `hops.errors.QueryError`; otherwise it is printed as the backend prints
    it."""
    return _RankForm(ctx, strict).statement()
