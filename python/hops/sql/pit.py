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

A collected or aggregated table takes one of the plans of
`hops.sql.history`. In the ASOF form it is read through its running window and
the ASOF join picks the event. In the rank form it is read per row of the root
from the timeline of the labels when the join is on its entity key, and
through its running window otherwise. An aggregate with a window or a
time-to-live joined to the root is computed by the windowed timeline, which
only the rank form has: such a query takes the rank form in every dialect.
Its plain joins are then ASOF joins inside their WITH queries where the
engine has them, without a rank.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from hops import errors
from hops.sql import filters, history
from hops.sql.dialect import Dialect, bare, clauses
from hops.sql.model import (
    INNER,
    LEFT,
    AliasConvention,
    ColumnRef,
    FilterNode,
    ResolvedJoin,
    ResolvedNode,
    ResolvedQuery,
    columns_read,
)
from hops.sql.select import flattened_joins, node_filter, on_condition, where_clause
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

    Raises `hops.errors.QueryError` for a joined table without event time, for
    a filter of a joined table that reads another table's columns, and for an
    aggregate with a window or a time-to-live joined on two columns without a
    type that holds the values of both, as a string and a number or a bigint
    and a double.
    """
    check(ctx.query)
    return rank_statement(ctx) if takes_rank_form(ctx.query, ctx.dialect) else asof_statement(ctx)


def takes_rank_form(query: ResolvedQuery, dialect: Dialect) -> bool:
    """Ported from ConstructorController.makePitQueryAsof."""
    return not dialect.asof_join or history.has_windowed_join(query)


def extra_columns(query: ResolvedQuery, dialect: Dialect) -> dict[int, tuple[str, ...]]:
    """What the statement reads on top of `hops.sql.source.node_columns`: in
    the rank form the primary key of the root, which names its rows across the
    WITH queries."""
    if not takes_rank_form(query, dialect):
        return {}
    return {query.root.id: query.root.table.primary_key}


def check(query: ResolvedQuery) -> None:
    root = query.root
    for node in query.nodes:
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
    for join in root.joins:
        if not history.is_windowed(join.right):
            continue
        for key in join.on:
            if not history.partitions_as_it_joins(key.left.type, key.right.type):
                raise errors.QueryError(
                    f"the aggregation on table {join.right.table.name}, bounded by a window "
                    f"or a time-to-live, is joined on '{key.right.name}' of type "
                    f"{key.right.type} to '{key.left.name}' of type {key.left.type}; a "
                    "point-in-time read computes it per value of the key and needs the two "
                    "columns to be both strings or both not, and a type that holds every "
                    "value of both exactly, which a bigint and a double do not have"
                )


def _relation(
    ctx: Context, node: ResolvedNode, join: ResolvedJoin | None = None, per_label: bool = False
) -> str:
    """What the statement reads for a node, under the node's alias. `join` is
    the join that brings the node in, None for the root.

    A collect or an aggregate is read through its running window, or with
    `per_label` from the timeline of the labels; its own filter applies inside
    either. The own filter of a plain joined table is applied before the join
    picks the newest row: the table is wrapped in a subquery of the same
    alias (ported from JoinController.wrapJoinedFgWithFilter). The filter of
    the root is the WHERE of the statement.
    """
    if node.collect is not None:
        if per_label:
            return history.per_label_collect(ctx, node, join)
        return history.running_collect(ctx, node)
    if node.aggregate is not None:
        if per_label:
            return history.per_label_aggregate(ctx, node, join)
        return history.running_aggregate(ctx, node)
    table = ctx.table(node)
    if join is None or node.filter is None:
        return table
    inner = clauses("SELECT *", f"FROM {table}", where_clause(ctx, node.filter))
    return ctx.dialect.alias(f"({inner})", bare(node.alias))


def _where(ctx: Context, condition: FilterNode | None, more: Sequence[str]) -> str | None:
    """The WHERE of `condition` and `more` conditions, which stand together
    after it as the backend groups them."""
    if condition is None:
        return "WHERE " + " AND ".join(more) if more else None
    if not more:
        return where_clause(ctx, condition)
    first = filters.render(condition, ctx.dialect, ctx.column, 0, filters.UNDER_AND)
    rest = more[0] if len(more) == 1 else f"({' AND '.join(more)})"
    return f"WHERE {first} AND {rest}"


def asof_statement(ctx: Context) -> str:
    query, dialect = ctx.query, ctx.dialect
    root = query.root
    root_time = ctx.column(root.event_time)
    joins = [
        f"ASOF {join.type} JOIN {_relation(ctx, join.right, join)} ON "
        + on_condition(ctx, join, f"{root_time} >= {ctx.column(join.right.event_time)}")
        for join in flattened_joins(root)
    ]
    features = [
        dialect.alias(history.feature_expression(ctx, feature), dialect.quote(feature.name))
        for feature in query.features
    ]
    return clauses(
        f"SELECT {', '.join(features)}",
        f"FROM {_relation(ctx, root)}",
        *joins,
        _where(ctx, node_filter(root), history.inner_matches_alive(ctx)),
        None if query.limit is None else dialect.limit(query.limit),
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
        # A filter on the root alone selects the rows to join, inside the WITH
        # queries. Any other filter of the root applies to the joined result,
        # and the WITH queries give it the columns it reads. A collected or
        # aggregated root applies the conditions on its own columns in its
        # relation, and the others are of the second kind.
        self.outer = node_filter(self.root)
        read = columns_read(self.outer)
        self.pushed = (
            not self.root.is_history
            and self.outer is not None
            and all(column.node_id == self.root.id for column in read)
        )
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
        features = [feature for feature in self.query.features if feature.node_id == node.id]
        columns = [
            _Column(feature.name, history.feature_expression(self.ctx, feature), feature.name)
            for feature in features
        ]
        sources = {feature.source for feature in features}
        for feature in features:
            self.names.setdefault((node.id, feature.source), feature.name)
        for column in self.outer_columns:
            if column.node_id == node.id and column.name not in sources:
                sources.add(column.name)
                alias = (node.prefix or "") + column.name
                self.names.setdefault((node.id, column.name), alias)
                columns.append(_Column(alias, self.quoted(node, column.name), alias))
        return columns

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

    def picks_newest(self) -> bool:
        """Whether the engine picks the newest row of a plain join itself, with
        an ASOF join. The join on a range that the rank is taken over pairs
        every row of the root with every older row of its entity, and its
        time grows with the square of the rows that one entity has."""
        return self.dialect.asof_join

    def rank(self, partition: Sequence[str], newest: ResolvedNode) -> str:
        over = (
            f"RANK() OVER (PARTITION BY {', '.join(partition)} "
            f"ORDER BY {self.ctx.column(newest.event_time)} DESC)"
        )
        return self.dialect.alias(over, bare(RANK))

    def add(self, name: str, subquery: str, ranked: bool = True) -> None:
        """A WITH query that keeps the newest of the ranked rows. One that has
        a row per root row already has no rank to filter on.
        Ported from PitJoinController.wrapSubQueries."""
        rows = self.dialect.alias(f"({subquery})", bare(_SUBQUERY))
        newest = f"WHERE {self.dialect.quote(RANK)} = 1" if ranked else None
        self.queries.append(f"{bare(name)} AS ({clauses('SELECT *', f'FROM {rows}', newest)})")

    def root_condition(self) -> str | None:
        """The filter that selects the rows of the root in the WITH queries."""
        if not self.pushed:
            return None
        return filters.render(self.outer, self.dialect, self.ctx.column)

    def root_where(self, more: Sequence[str] = ()) -> str | None:
        return _where(self.ctx, self.outer if self.pushed else None, more)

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
        self.given_by[right.id] = name
        if index == 0:
            self.given_by[root.id] = name
            root_columns = self.exposed(root)
            other_keys = [key.left.name for other in others for key in other.on]
            helpers = self.helpers([*self.root_key(), *other_keys])
        else:
            root_columns = []
            helpers = self.helpers(keys)
        if history.is_windowed(right):
            # Its outputs are computed per root row, with nothing to rank.
            payload = [*(root_columns or self.exposed(root)), *helpers]
            timeline = history.windowed_timeline(
                ctx,
                join,
                [(column.expression, column.alias) for column in payload],
                self.root_condition(),
                None if index == 0 else [column.alias for column in helpers],
            )
            self.add(name, timeline, ranked=False)
            return
        per_label = history.reads_per_label(ctx, join)
        asof = self.picks_newest() and not per_label
        right_columns = self.exposed(right)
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
        select = self.select(columns)
        on = [f"{self.quoted(root, time)} >= {ctx.column(right.event_time)}"]
        if per_label:
            on.append(history.label_time_condition(ctx, join))
        elif not asof:
            partition = [*(self.quoted(root, key) for key in keys), self.quoted(root, time)]
            select.append(self.rank(partition, right))
        # An inner join drops the root rows whose match had expired.
        matched = history.alive(ctx, right) if join.type == INNER else None
        alive = [matched] if matched else []
        if index == 0:
            source = _relation(ctx, root)
            where = self.root_where(alive)
        else:
            source = self.distinct_root([*keys, time])
            where = _where(ctx, None, alive)
        self.add(
            name,
            clauses(
                f"SELECT {', '.join(select)}",
                f"FROM {source}",
                f"{'ASOF ' if asof else ''}{join.type} JOIN "
                f"{_relation(ctx, right, join, per_label)} ON " + on_condition(ctx, join, *on),
                where,
            ),
            ranked=not (per_label or asof),
        )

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
            asof = self.picks_newest()
            select = self.select(columns)
            if not asof:
                select.append(self.rank([*left_keys, left_time], right))
            self.add(
                name,
                clauses(
                    f"SELECT {', '.join(select)}",
                    f"FROM {source}",
                    f"{'ASOF ' if asof else ''}{step.type} JOIN {_relation(ctx, right, step)} "
                    f"ON {' AND '.join(on)}",
                    where,
                ),
                ranked=not asof,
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
                history.joined_output(
                    ctx, feature, dialect.column(self.given_by[feature.node_id], feature.name)
                ),
                dialect.quote(feature.name),
            )
            for feature in query.features
        ]
        outer = None
        if self.outer is not None and not self.pushed:
            outer = "WHERE " + filters.render(self.outer, dialect, self.body_column)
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
