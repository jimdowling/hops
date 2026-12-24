# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""The resolved query: what every SQL generator takes.

`hops.resolve.resolve` builds this tree from a `Query`. Everything in it is
decided: which table each node reads and under which alias, which columns are
selected and what each output is called, the join keys, the filters with their
values as Python values of the column's type, and the specification of a
collect or an aggregate with its output names and types. A generator prints; it
looks nothing up and decides no name.

The objects are plain frozen dataclasses and can be built by hand, which is how
a generator is tested against a tree the resolver would not produce.

Types are Hopsworks feature type strings, as `ColumnType.feature_type` gives
them: `int`, `bigint`, `float`, `double`, `decimal(p,s)`, `string`, `binary`,
`boolean`, `date`, `timestamp`, and `array<struct<name:type,...>>` for a
collected feature.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from hops.table import Table

# Conditions of a comparison, by the names `hops.Filter` uses, with the operator
# every dialect prints for them.
SQL_OPERATORS = {
    "EQUALS": "=",
    "NOT_EQUALS": "<>",
    "GREATER_THAN": ">",
    "GREATER_THAN_OR_EQUAL": ">=",
    "LESS_THAN": "<",
    "LESS_THAN_OR_EQUAL": "<=",
    "LIKE": "LIKE",
}

AGGREGATE_FUNCTIONS = ("count", "sum", "min", "max", "avg")
# Over two or more columns of one row; the result is folded with MAX over the rows.
NARY_AGGREGATE_FUNCTIONS = ("greatest", "least")

INNER = "INNER"
LEFT = "LEFT"
JOIN_TYPES = (INNER, LEFT)

AND = "AND"
OR = "OR"

# `ResolvedFeature.kind`
COLUMN = "column"
COLLECT = "collect"
AGGREGATE = "aggregate"


class AliasConvention(str, Enum):
    """How the nodes of a tree are numbered into the aliases `fg0`, `fg1`, ...

    The backend has two, and its expected statements come in both.
    """

    # A query read on its own: joined nodes are numbered before the node they
    # are joined to, so the root has the highest number.
    AD_HOC = "ad_hoc"
    # The query of a feature view: the root is fg0 and the others follow in the
    # order of `ResolvedNode.id`.
    PERSISTED = "persisted"


@dataclass(frozen=True)
class ColumnRef:
    """A column of the table of one node."""

    node_id: int
    name: str
    type: str


@dataclass(frozen=True)
class Comparison:
    """`column <condition> value`. `condition` is a key of `SQL_OPERATORS`.
    `value` is never None and has the Python type of the column: int, float,
    `Decimal`, str, bool, `date`, or a `datetime` without time zone in UTC. For
    LIKE it is the pattern, a str."""

    column: ColumnRef
    condition: str
    value: Any


@dataclass(frozen=True)
class ColumnComparison:
    """`column <condition> other`, two columns, possibly of two nodes.
    `condition` is a key of `SQL_OPERATORS` other than LIKE."""

    column: ColumnRef
    condition: str
    other: ColumnRef


@dataclass(frozen=True)
class InList:
    """`column IN (values)`. With `or_null` the condition also holds for a NULL
    column: `(column IN (values) OR column IS NULL)`. `values` is not empty and
    holds no None."""

    column: ColumnRef
    values: tuple[Any, ...]
    or_null: bool = False


@dataclass(frozen=True)
class NullTest:
    """`column IS NULL`, or `column IS NOT NULL` when `is_null` is false."""

    column: ColumnRef
    is_null: bool = True


@dataclass(frozen=True)
class BoolOp:
    """`left AND right` or `left OR right`. The tree keeps the grouping the
    user wrote: an OR under an AND needs parentheses when printed."""

    op: str
    left: FilterNode
    right: FilterNode


Condition = Comparison | ColumnComparison | InList | NullTest
FilterNode = Condition | BoolOp


def conjuncts(node: FilterNode | None) -> tuple[FilterNode, ...]:
    """The parts of a filter that are combined with AND at its top. A filter
    holds exactly when each of them holds."""
    if node is None:
        return ()
    if isinstance(node, BoolOp) and node.op == AND:
        return conjuncts(node.left) + conjuncts(node.right)
    return (node,)


def conjunction(parts: Iterable[FilterNode]) -> FilterNode | None:
    """`parts` combined with AND, None when there are none."""
    result: FilterNode | None = None
    for part in parts:
        result = part if result is None else BoolOp(AND, result, part)
    return result


def conditions(node: FilterNode | None) -> tuple[Condition, ...]:
    """Every condition of a filter, left to right."""
    if node is None:
        return ()
    if isinstance(node, BoolOp):
        return conditions(node.left) + conditions(node.right)
    return (node,)


def columns_read(node: FilterNode | None) -> tuple[ColumnRef, ...]:
    """Every column a filter reads, both sides of a column comparison included."""
    columns: list[ColumnRef] = []
    for condition in conditions(node):
        columns.append(condition.column)
        if isinstance(condition, ColumnComparison):
            columns.append(condition.other)
    return tuple(columns)


@dataclass(frozen=True)
class ResolvedFeature:
    """One column of the query's result.

    `name` is the output name, with the prefix of its node. `source` is the name
    inside the node: the column for kind COLUMN, the unprefixed name of the
    collected feature for COLLECT, the unprefixed name of one aggregate output
    for AGGREGATE (`ResolvedNode.aggregate.output(source)` gives its function
    and operands). `primary` says, for a COLUMN, that it is part of the table's
    primary key.
    """

    name: str
    source: str
    type: str
    node_id: int
    kind: str = COLUMN
    primary: bool = False


@dataclass(frozen=True)
class CollectSpec:
    """The most recent `n` rows of each entity, folded into one feature.

    The rows are always taken newest first by `order_by`; `ascending` only says
    in which order the folded array lists them. `fields` are the fields of each
    collected row, the order column first, then the selected value columns.
    `output_name` is `<table>_collect` without prefix, `output_type` its
    `array<struct<...>>` type with the fields in the same order.
    """

    n: int
    order_by: ColumnRef
    ascending: bool
    fields: tuple[ColumnRef, ...]
    output_name: str
    output_type: str


@dataclass(frozen=True)
class AggregateOutput:
    """One aggregate of an entity's rows.

    `key` is the key the user wrote: a column, `*`, or columns separated by
    commas. `columns` are the operands: none for `*`, one for a column, two or
    more for `greatest` and `least`. `name` is the output name without prefix.
    """

    key: str
    function: str
    columns: tuple[ColumnRef, ...]
    name: str
    type: str


@dataclass(frozen=True)
class AggregateSpec:
    """Aggregates of each entity's rows, in the order the user gave them.

    `event_time` is the table's event time column; the resolver always sets
    it. With `window_seconds` only the rows whose event time is at most that old
    are aggregated: counted from the time of the read online and in a query that
    is not point-in-time, from the event time of the row joined to in a
    point-in-time query.
    """

    outputs: tuple[AggregateOutput, ...]
    window_seconds: int | None = None
    event_time: ColumnRef | None = None

    def output(self, name: str) -> AggregateOutput:
        for output in self.outputs:
            if output.name == name:
                return output
        raise KeyError(name)


@dataclass(frozen=True)
class JoinKey:
    """`left = right`: `left` is a column of the node the join hangs on,
    `right` a column of the joined node."""

    left: ColumnRef
    right: ColumnRef


@dataclass(frozen=True)
class ResolvedJoin:
    """A join of `right` onto the node whose `joins` holds this object.

    `type` is one of `JOIN_TYPES`. `on` is never empty and every pair is an
    equality. In a point-in-time query the generator adds the event time
    condition; it is not part of `on`.
    """

    type: str
    on: tuple[JoinKey, ...]
    right: ResolvedNode

    @property
    def prefix(self) -> str | None:
        return self.right.prefix


@dataclass(frozen=True)
class ResolvedNode:
    """One occurrence of a table in the query. A table joined twice is two nodes.

    `id` is 0 for the root; the others are numbered in the order the joins were
    written, a node's own joins before the next join of its parent. It is the
    join index of a persisted feature view. `parent_id` is the node this one is
    joined to, None for the root; a node with `parent_id` 0 is joined directly.

    `prefix` starts the output names of this node's features: the prefix of its
    join, or `<table>_` when the resolver had to add one, or None.

    `selected` is what the user selected on this node, in that order. `outputs`
    is what the node gives the result: for a plain node the selected columns; for
    a collect or an aggregate the selected key columns of the entity and the
    folded outputs. The order column of a collect and the event time of an
    aggregate are never outputs.

    `filter` is the filter written on this node's query. Its conditions can read
    columns of other nodes.

    `entity_key` is the primary key, in key order, without the order column
    when the node is a collect or an aggregate: one result row per value of it.
    """

    id: int
    parent_id: int | None
    alias: str
    table: Table
    prefix: str | None = None
    selected: tuple[ColumnRef, ...] = ()
    outputs: tuple[ResolvedFeature, ...] = ()
    filter: FilterNode | None = None
    joins: tuple[ResolvedJoin, ...] = ()
    collect: CollectSpec | None = None
    aggregate: AggregateSpec | None = None
    entity_key: tuple[str, ...] = ()
    event_time: ColumnRef | None = None

    @property
    def is_root(self) -> bool:
        return self.parent_id is None

    @property
    def is_history(self) -> bool:
        """Whether the node folds the rows of an entity: a collect or an aggregate."""
        return self.collect is not None or self.aggregate is not None

    @property
    def order_column(self) -> str | None:
        """The column that orders the rows a history node folds: the order
        column of a collect, the event time of an aggregate. None otherwise."""
        if self.collect is not None:
            return self.collect.order_by.name
        if self.aggregate is not None and self.aggregate.event_time is not None:
            return self.aggregate.event_time.name
        return None

    @property
    def folded_columns(self) -> frozenset[str]:
        """The columns a history node folds into its outputs, which are
        therefore not columns of the result: a label or a helper column cannot
        be one of them."""
        folded: set[str] = set()
        if self.collect is not None:
            folded.update(field.name for field in self.collect.fields)
        if self.aggregate is not None:
            for output in self.aggregate.outputs:
                folded.update(column.name for column in output.columns)
            if self.aggregate.event_time is not None:
                folded.add(self.aggregate.event_time.name)
        return frozenset(folded)

    def column(self, name: str) -> ColumnRef:
        """A reference to a column of this node's table. KeyError when the
        table has no such column."""
        return ColumnRef(self.id, name, self.table.schema.column(name).type.feature_type)


@dataclass(frozen=True)
class ServingKey:
    """A key an online read of the query needs, or takes from another key.

    `feature_name` is a primary key column of the table of node `node_id`.
    A required key is given by the caller under `prefix + feature_name`. A key
    that is not required takes its value from the root's column `join_on`. For a
    required key that comes from a join, `join_on` names the column of the root
    it is joined on.
    """

    feature_name: str
    node_id: int
    type: str
    required: bool = True
    prefix: str = ""
    join_on: str | None = None

    @property
    def required_serving_key(self) -> str:
        """The name the caller's entry carries the value under."""
        if self.required or self.join_on is None:
            return self.prefix + self.feature_name
        return self.join_on


@dataclass(frozen=True)
class ResolvedQuery:
    """A resolved query.

    `nodes` holds every node of the tree under `root`, at the index of its id.
    `features` are the columns of the result, in order, with distinct names.
    `limit` is the most rows the result may have, None for all.
    `point_in_time` says the joins are as of the root's event time: the query
    has joins, and the root and every table joined directly to it declare an
    event time. `serving_keys` are derived without knowledge of labels; a
    feature view derives them again with `hops.resolve.serving_keys`.
    """

    root: ResolvedNode
    nodes: tuple[ResolvedNode, ...]
    features: tuple[ResolvedFeature, ...]
    limit: int | None = None
    point_in_time: bool = False
    serving_keys: tuple[ServingKey, ...] = ()
    convention: AliasConvention = AliasConvention.AD_HOC

    def node(self, node_id: int) -> ResolvedNode:
        return self.nodes[node_id]

    @property
    def history_nodes(self) -> tuple[ResolvedNode, ...]:
        return tuple(node for node in self.nodes if node.is_history)


def flatten(root: ResolvedNode) -> tuple[ResolvedNode, ...]:
    """Every node under `root`, itself included, in the order of their ids."""
    nodes = [root]
    for join in root.joins:
        nodes.extend(flatten(join.right))
    return tuple(nodes)


def history_filter_parts(
    node: ResolvedNode,
) -> tuple[tuple[FilterNode, ...], tuple[FilterNode, ...], tuple[FilterNode, ...]]:
    """The conjuncts of a history node's filter, in three groups.

    Inside: those that read only the node's own columns; they filter its rows
    before the rows are folded. Outside: those that read only other nodes; they
    filter the result. Mixed: those that read both, which no statement can
    apply; `hops.validate` refuses a query that has one.
    Ported from ConstructorController.filterInsideHistory and filterOutsideHistory.
    """
    inside: list[FilterNode] = []
    outside: list[FilterNode] = []
    mixed: list[FilterNode] = []
    for conjunct in conjuncts(node.filter):
        own = [column.node_id == node.id for column in columns_read(conjunct)]
        if all(own):
            inside.append(conjunct)
        elif not any(own):
            outside.append(conjunct)
        else:
            mixed.append(conjunct)
    return tuple(inside), tuple(outside), tuple(mixed)
