# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""From a `Query` to the resolved tree of `hops.sql.model`.

In Hopsworks the backend does this when it converts a query and when it stores
a feature view; the rules are ported from there and each says where from. A
table takes the place of a feature group.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterator
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from hops import errors, validate
from hops.feature import Feature
from hops.filter import Filter, Logic
from hops.join import check_prefix
from hops.query import Query
from hops.sql.literals import check_column_range, coerce_value, decimal_precision_scale
from hops.sql.model import (
    AGGREGATE,
    AND,
    COLLECT,
    COLUMN,
    OR,
    SQL_OPERATORS,
    AggregateOutput,
    AggregateSpec,
    AliasConvention,
    BoolOp,
    CollectSpec,
    ColumnComparison,
    ColumnRef,
    Comparison,
    FilterNode,
    InList,
    JoinKey,
    NullTest,
    ResolvedFeature,
    ResolvedJoin,
    ResolvedNode,
    ResolvedQuery,
    ServingKey,
    flatten,
)

if TYPE_CHECKING:
    from hops.join import Join
    from hops.table import Table

__all__ = [
    "AliasConvention",
    "aggregate_output_type",
    "collect_output_name",
    "resolve",
    "serving_keys",
]

# From the narrowest.
_INTEGER_TYPES_BY_WIDTH = ("tinyint", "smallint", "int", "integer", "bigint", "long")


@dataclass
class _Draft:
    """A node while it is being resolved."""

    id: int
    parent: _Draft | None
    query: Query
    join: Join | None
    table: Table
    # What the table goes by in derived names.
    name: str = ""
    alias: str = ""
    prefix: str | None = None
    children: list[_Draft] = field(default_factory=list)
    selected: list[str] = field(default_factory=list)
    # `selected` without the order column of a collect or an aggregate.
    kept: list[str] = field(default_factory=list)
    order_column: str | None = None
    collect: CollectSpec | None = None
    aggregate: AggregateSpec | None = None
    keys: list[JoinKey] = field(default_factory=list)
    filter: FilterNode | None = None
    outputs: list[ResolvedFeature] = field(default_factory=list)
    # Outputs that an ad hoc statement lists after the features of every node.
    late: list[ResolvedFeature] = field(default_factory=list)

    @property
    def table_key(self) -> tuple[str, str]:
        return (self.table.database, self.table.name)

    @property
    def is_history(self) -> bool:
        return self.collect is not None or self.aggregate is not None

    def column(self, name: str) -> ColumnRef:
        return ColumnRef(self.id, name, self.table.schema.column(name).type.feature_type)


def resolve(
    query: Query,
    convention: AliasConvention | str = AliasConvention.AD_HOC,
    *,
    root_prefix: str | None = None,
    name_of: Callable[[Table], str] | None = None,
) -> ResolvedQuery:
    """Checks `query` against the schemas of its tables and resolves it.

    `convention` chooses how the nodes are numbered into aliases, and with it
    where the outputs of a collect or an aggregate stand among the features: at
    the place of the first selected feature they fold for `AD_HOC`, after the
    node's key columns for `PERSISTED`, which is what a feature view uses.

    The other two arguments exist to state a case of the Hopsworks backend
    exactly. `root_prefix` starts the output names of the root, which a query
    cannot give a prefix. `name_of` gives the name a table goes by in the names
    derived from it, `<name>_collect` and the automatic prefix `<name>_`; the
    default is the table's name, where the backend uses the feature group's
    name, which is the table's name without the version at its end.

    Raises a `hops.errors.QueryError`: a feature, join key or filtered feature
    that does not exist, a join without usable keys, a filter value that does
    not fit its column, a refused collect or aggregate (`hops.validate`), a
    limit on a joined query, or two outputs with one name.
    """
    if not isinstance(query, Query):
        raise TypeError(f"resolve() takes a Query, got {type(query).__name__}")
    convention = AliasConvention(convention)
    root_prefix = check_prefix(root_prefix)

    drafts: list[_Draft] = []
    root = _walk(query, None, None, drafts, ())
    _assign_aliases(root, drafts, convention)
    point_in_time = _is_point_in_time(root)

    names: list[str] = []
    for draft in drafts:
        draft.name = draft.table.name if name_of is None else name_of(draft.table)
        _resolve_selection(draft)
        _resolve_history(draft)
        _resolve_names(draft, names, root_prefix)
    for draft in drafts[1:]:
        draft.keys = _join_keys(draft.parent, draft, point_in_time)
    for draft in drafts:
        if draft.query._filter is not None:
            draft.filter = _resolve_logic(draft.query._filter, draft, drafts)
        _resolve_outputs(draft, convention)

    features = _features(drafts)
    resolved_root = _freeze(root)
    resolved = ResolvedQuery(
        root=resolved_root,
        nodes=flatten(resolved_root),
        features=features,
        limit=query._limit,
        point_in_time=point_in_time,
        convention=convention,
    )
    resolved = replace(resolved, serving_keys=serving_keys(resolved))
    validate.check_shape(resolved)
    return resolved


def _walk(
    query: Query,
    parent: _Draft | None,
    join: Join | None,
    drafts: list[_Draft],
    path: tuple[Query, ...],
) -> _Draft:
    if any(query is above for above in path):
        raise errors.QueryError("the query contains itself through its joins")
    if parent is not None and query._limit is not None:
        # The backend ignores it without a word; a statement has one limit.
        raise errors.QueryError(
            f"the joined query on table {query._table.name} has a limit; only the outermost "
            "query can have one"
        )
    draft = _Draft(id=len(drafts), parent=parent, query=query, join=join, table=query._table)
    drafts.append(draft)
    for sub in query._joins:
        draft.children.append(_walk(sub.query, draft, sub, drafts, (*path, query)))
    return draft


def _assign_aliases(root: _Draft, drafts: list[_Draft], convention: AliasConvention) -> None:
    if convention is AliasConvention.PERSISTED:
        # Ported from TrainingDatasetController.getAliasLookupTable.
        for draft in drafts:
            draft.alias = f"fg{draft.id}"
        return

    # Ported from QueryController.populateFgLookupTables.
    def number(draft: _Draft, counter: int) -> int:
        for child in draft.children:
            counter = number(child, counter) + 1
        draft.alias = f"fg{counter}"
        return counter

    number(root, 0)


def _is_point_in_time(root: _Draft) -> bool:
    """Ported from PitJoinController.isPitEnabled."""
    return (
        bool(root.children)
        and root.table.event_time is not None
        and all(child.table.event_time is not None for child in root.children)
    )


def _resolve_selection(draft: _Draft) -> None:
    """Ported from QueryController.validateFeatures."""
    schema = draft.table.schema
    for feature in draft.query._left_features:
        if not schema.has_column(feature.name):
            raise errors.FeatureNotFoundError(
                f"Feature: {feature.name} not found in table: {draft.table.name}"
            )
        draft.selected.append(feature.name)
    draft.kept = list(draft.selected)


def _resolve_history(draft: _Draft) -> None:
    query = draft.query
    if query._collect is not None and query._aggregate:
        raise errors.AggregateWithCollectError(f"table: {draft.table.name}")
    primary = draft.table.primary_key
    if query._collect is not None:
        order = validate.check_collect(
            draft.table, draft.selected, query._collect, query._collect_order_by
        )
        draft.order_column = order
        draft.kept = [name for name in draft.selected if name != order]
        # Ported from TrainingDatasetController.collectFeatures: the order
        # column is the first field, whether it was selected or not.
        fields = list(dict.fromkeys([order, *(n for n in draft.kept if n not in primary)]))
        columns = tuple(draft.column(name) for name in fields)
        struct = ",".join(f"{column.name}:{column.type}" for column in columns)
        draft.collect = CollectSpec(
            n=query._collect,
            order_by=columns[0],
            ascending=query._collect_ascending,
            fields=columns,
            output_name=collect_output_name(draft.name),
            output_type=f"array<struct<{struct}>>",
        )
    elif query._aggregate:
        validate.check_aggregate(
            draft.table, draft.selected, query._aggregate, query._aggregate_window
        )
        event_time = draft.table.event_time
        draft.order_column = event_time
        draft.kept = [name for name in draft.selected if name != event_time]
        outputs: list[AggregateOutput] = []
        for key, functions in query._aggregate.items():
            operands = () if key == "*" else tuple(draft.column(p) for p in key.split(","))
            for function in functions:
                function = function.lower()
                outputs.append(
                    AggregateOutput(
                        key=key,
                        function=function,
                        columns=operands,
                        name=validate.aggregate_output_name(key, function),
                        type=_aggregate_type(function, operands),
                    )
                )
        draft.aggregate = AggregateSpec(
            outputs=tuple(outputs),
            window_seconds=query._aggregate_window,
            event_time=draft.column(event_time),
        )


def collect_output_name(table_name: str) -> str:
    """Ported from ConstructorController.collectFeatureName."""
    return table_name + "_collect"


def _aggregate_type(function: str, operands: tuple[ColumnRef, ...]) -> str:
    """Ported from TrainingDatasetController.aggregateSourceType: the type of
    the one operand, or the widest integer type of several."""
    if not operands:
        return "bigint"
    source = max(
        (operand.type for operand in operands),
        key=lambda kind: (
            _INTEGER_TYPES_BY_WIDTH.index(kind) if kind in _INTEGER_TYPES_BY_WIDTH else -1
        ),
    )
    return aggregate_output_type(function, source)


def aggregate_output_type(function: str, source_type: str) -> str:
    """The feature type of an aggregate over a column of `source_type`.

    A count is a bigint. An average is a double, and of a decimal(p,s) a
    decimal(p+4,s+4). A sum is a bigint for integers, a double for float and
    double, and of a decimal(p,s) a decimal(p+10,s). Decimals stop at 38
    digits. Minimum, maximum, greatest and least keep the source type.
    Ported from ConstructorController.aggregateOutputType.
    """
    kind = source_type.lower()
    if function == "count":
        return "bigint"
    if function == "avg":
        if kind.startswith("decimal"):
            precision, scale = decimal_precision_scale(kind)
            return f"decimal({min(38, precision + 4)},{min(38, scale + 4)})"
        return "double"
    if function == "sum":
        if kind.startswith("decimal"):
            precision, scale = decimal_precision_scale(kind)
            return f"decimal({min(38, precision + 10)},{scale})"
        return "double" if kind.startswith(("float", "double")) else "bigint"
    return source_type


def _add_distinct(names: list[str], new: list[str]) -> bool:
    """Adds the names that are not taken and says whether none was. A name
    stays added when another of the same call was taken, as in the backend."""
    distinct = True
    for name in new:
        if name in names:
            distinct = False
        else:
            names.append(name)
    return distinct


def _history_output_names(draft: _Draft, prefix: str | None) -> list[str]:
    """Ported from QueryController.historyOutputNames: what a collect or an
    aggregate returns, its selected key columns and its outputs."""
    start = prefix or ""
    primary = draft.table.primary_key
    names = [start + name for name in draft.kept if name in primary]
    if draft.collect is not None:
        names.append(start + draft.collect.output_name)
    elif draft.aggregate is not None:
        for output in draft.aggregate.outputs:
            if start + output.name not in names:
                names.append(start + output.name)
    return names


def _resolve_names(draft: _Draft, names: list[str], root_prefix: str | None) -> None:
    """Decides the node's prefix. A node whose output names are taken by a node
    before it gets the prefix `<table>_` in place of its own.
    Ported from QueryController.validateFeatures and updateJoinPrefixes."""
    given = draft.join.prefix if draft.join is not None else root_prefix
    automatic = draft.name + "_"
    if not draft.is_history:
        taken = not _add_distinct(names, [(given or "") + name for name in draft.kept])
        draft.prefix = automatic if taken else given
        return
    if _add_distinct(names, _history_output_names(draft, given)):
        draft.prefix = given
        return
    draft.prefix = automatic
    if not _add_distinct(names, _history_output_names(draft, automatic)):
        raise errors.OutputNameCollisionError(
            f"the outputs of the collect or aggregation on table {draft.table.name} have the "
            "names of other features in the query; give its join a prefix of its own"
        )


def _join_keys(left: _Draft, right: _Draft, point_in_time: bool) -> list[JoinKey]:
    """Ported from QueryController.convertJoins, extractLeftRightOn and
    extractPrimaryKeysJoin."""
    join = right.join
    if join.on:
        left_on, right_on = list(join.on), list(join.on)
    elif join.left_on or join.right_on:
        # The backend drops a `right_on` given without `left_on` and joins on
        # the primary keys; here that is a difference in length.
        left_on, right_on = list(join.left_on), list(join.right_on)
    else:
        return _primary_key_join(left, right, point_in_time)
    if len(left_on) != len(right_on):
        raise errors.JoinKeyCountError(
            f"the join of table {right.table.name} names {len(left_on)} left and "
            f"{len(right_on)} right key columns"
        )
    if right.is_history:
        # Equating the order column would reduce the history to the rows at
        # exactly the left row's time. A table with a history has it in its
        # primary key, so callers name it.
        pairs = [(lo, ro) for lo, ro in zip(left_on, right_on) if ro != right.order_column]
        left_on = [lo for lo, _ in pairs]
        right_on = [ro for _, ro in pairs]
    for side, on in ((left, left_on), (right, right_on)):
        for name in on:
            if not side.table.schema.has_column(name):
                raise errors.FeatureNotFoundError(
                    f"Could not find join feature {name} in table: {side.table.name}"
                )
    repeated = [name for name in dict.fromkeys(right_on) if right_on.count(name) > 1]
    if repeated:
        # Both conditions would be printed, but a row is read online by one
        # value per key column. The backend accepts the join.
        raise errors.JoinKeyRepeatedError(
            f"the join of table {right.table.name} names its column {repeated[0]} twice; a "
            "key column of the joined table takes one column of the left table"
        )
    _check_join_on_primary_key(right, right_on, point_in_time)
    return [JoinKey(left.column(lo), right.column(ro)) for lo, ro in zip(left_on, right_on)]


def _primary_key_join(left: _Draft, right: _Draft, point_in_time: bool) -> list[JoinKey]:
    """The keys of a join that names none: the primary key columns the two
    tables share, in the order of the right table's columns, without the order
    column of a history on the right.

    Ported from QueryController.extractPrimaryKeysJoin, with one departure: in
    a point-in-time query a column that is the event time of its table, on
    either side, is left out. A table has a history only with the event time in
    its primary key, so the backend's rule would equate the two times and match
    only the rows at exactly the left row's time. The point-in-time condition
    picks the row instead.
    """
    left_key = left.table.primary_key
    right_key = right.table.primary_key
    left_out = {right.order_column}
    if point_in_time:
        left_out.update((left.table.event_time, right.table.event_time))
    shared = [
        name
        for name in right.table.schema.column_names
        if name in right_key and name in left_key and name not in left_out
    ]
    if not shared:
        besides = " besides an event time" if point_in_time else ""
        raise errors.NoJoinKeysError(
            f"tables {left.table.name} and {right.table.name} share no primary key column"
            f"{besides} to join on; name the keys with on, or left_on and right_on"
        )
    if right.is_history:
        _check_join_on_primary_key(right, shared, point_in_time)
    return [JoinKey(left.column(name), right.column(name)) for name in shared]


def _check_join_on_primary_key(right: _Draft, right_on: list[str], point_in_time: bool) -> None:
    """The right keys have to be the right table's entity key: its primary key,
    without the order column for a collect or an aggregate.
    Ported from QueryController.checkJoinOnIsPrimaryKey."""
    entity_key = [name for name in right.table.primary_key if name != right.order_column]
    for name in right_on:
        if name not in entity_key:
            raise errors.JoinKeyNotPrimaryKeyError(
                f"{name} is not primary key in table: {right.table.name}"
            )
    missing = [name for name in entity_key if name not in right_on]
    # Not in the backend, which refuses this join. A RonDB table keeps the
    # history of an entity only with the event time in its primary key, and a
    # point-in-time join picks the row by that time instead of equating it.
    if point_in_time and not right.is_history and missing == [right.table.event_time]:
        return
    if missing:
        raise errors.JoinKeyPartialPrimaryKeyError(
            f"{missing[0]} is not included in the list of keys to make the join on, but is a "
            f"part of primary key of table: {right.table.name}"
        )


def _resolve_logic(logic: Logic, draft: _Draft, drafts: list[_Draft]) -> FilterNode:
    """Ported from FilterController.convertFilterLogic and validateFilterLogicDTO."""
    left = [part for part in (logic._left_f, logic._left_l) if part is not None]
    right = [part for part in (logic._right_f, logic._right_l) if part is not None]
    if logic.type == Logic.SINGLE:
        if logic._left_f is None or len(left) != 1 or right:
            raise errors.FilterError("a single filter holds exactly one condition, on its left")
        return _resolve_filter(logic._left_f, draft, drafts)
    if logic.type not in (Logic.AND, Logic.OR) or len(left) != 1 or len(right) != 1:
        raise errors.FilterError(
            "a filter combines exactly one left and one right side with AND or OR"
        )
    sides = [
        _resolve_filter(part, draft, drafts)
        if isinstance(part, Filter)
        else _resolve_logic(part, draft, drafts)
        for part in (left[0], right[0])
    ]
    return BoolOp(AND if logic.type == Logic.AND else OR, sides[0], sides[1])


def _resolve_filter(filter_: Filter, draft: _Draft, drafts: list[_Draft]) -> FilterNode:
    column = _bind(filter_.feature, draft, drafts)
    condition = filter_.condition
    value = filter_.value
    try:
        return _condition(column, condition, value, draft, drafts)
    except errors.LiteralError as err:
        table = drafts[column.node_id].table.name
        raise errors.LiteralError(f"filter on {table}.{column.name}: {err}") from err


class FilterScope:
    """Resolves a filter that is written for a query that was resolved
    before, as if it were the filter of its outermost query.

    `equals` is a copy of `query` with the same joins: a feature taken from
    either is told by the join it was taken from.
    """

    def __init__(self, query: Query, equals: Query) -> None:
        self._drafts: list[_Draft] = []
        _walk(query, None, None, self._drafts, ())
        others: list[_Draft] = []
        _walk(equals, None, None, others, ())
        self._taken_from: list[tuple[Any, _Draft]] = [
            (occurrence, node)
            for drafts in (self._drafts, others)
            for node, draft in zip(self._drafts, drafts)
            for occurrence in (draft.join, draft.query)
            if occurrence is not None
        ]

    def bind(self, condition: Filter | Logic) -> FilterNode:
        """Raises `AmbiguousFeatureError` for a feature that was taken from
        another join of its table than the first, or from another query that
        does not say which join of several is meant."""
        if isinstance(condition, Filter):
            condition = Logic(Logic.SINGLE, left_f=condition)
        elif not isinstance(condition, Logic):
            raise TypeError(f"extra_filter is a Filter or a Logic, not {type(condition).__name__}")
        root = self._drafts[0]
        for feature in _filtered_features(condition):
            if feature.table is None or feature._occurrence is None:
                continue
            key = (feature.table.database, feature.table.name)
            nodes = [draft for draft in self._drafts if draft.table_key == key]
            if len(nodes) < 2:
                continue
            named = [node for each, node in self._taken_from if each is feature._occurrence]
            if not named or any(node is not _owner(feature, root, self._drafts) for node in named):
                raise errors.AmbiguousFeatureError(
                    f"feature {feature.name!r} is of table {feature.table.name}, which the query "
                    "joins more than once, and a filter on the result reads its first "
                    "occurrence; write the filter on the query of the join that is meant, "
                    "before the feature view is made"
                )
        return _resolve_logic(condition, root, self._drafts)


def _filtered_features(logic: Logic) -> Iterator[Feature]:
    for side in (logic._left_f, logic._right_f):
        if side is not None:
            yield side._feature
            if isinstance(side._value, Feature):
                yield side._value
    for side in (logic._left_l, logic._right_l):
        if side is not None:
            yield from _filtered_features(side)


def _condition(
    column: ColumnRef, condition: str, value: Any, draft: _Draft, drafts: list[_Draft]
) -> FilterNode:
    if isinstance(value, Feature):
        if condition not in SQL_OPERATORS or condition == Filter.LK:
            raise errors.FilterError(f"{condition} cannot compare two features")
        return ColumnComparison(column, condition, _bind(value, draft, drafts))
    if condition == Filter.IN:
        if not isinstance(value, (list, tuple, set, frozenset)) or not value:
            raise errors.FilterError(f"isin() on {column.name} needs a list of values")
        values = tuple(_typed(item, column, drafts) for item in value if item is not None)
        or_null = len(values) < len(value)
        return InList(column, values, or_null) if values else NullTest(column, True)
    if value is None:
        # The backend prints `<> NULL` for the second, which holds for no row.
        if condition == Filter.EQ:
            return NullTest(column, True)
        if condition == Filter.NE:
            return NullTest(column, False)
        raise errors.FilterError(f"{column.name} cannot be compared with None by {condition}")
    if condition == Filter.LK:
        if column.type != "string":
            raise errors.FilterError(
                f"like() needs a string column; {column.name} has type {column.type}"
            )
        if not isinstance(value, str):
            raise errors.FilterError(f"like() on {column.name} needs a pattern, a string")
    return Comparison(column, condition, _typed(value, column, drafts))


def _typed(value: Any, column: ColumnRef, drafts: list[_Draft]) -> Any:
    """`value` as a value of the column, checked against the feature type and
    against the width and sign of the column itself."""
    typed = coerce_value(value, column.type)
    check_column_range(typed, drafts[column.node_id].table.schema.column(column.name).type)
    return typed


def _bind(feature: Feature, draft: _Draft, drafts: list[_Draft]) -> ColumnRef:
    """The column of the node a filtered feature belongs to. Raises
    `AmbiguousFeatureError` for a feature that was taken from another join of
    its table than the one this rule gives: such a filter has to be written on
    the query of that join."""
    node = _owner(feature, draft, drafts)
    occurrence = feature._occurrence
    taken_from = [
        each
        for each in drafts
        if occurrence is not None and (each.join is occurrence or each.query is occurrence)
    ]
    # A query object that is joined twice names two nodes and decides nothing.
    if len(taken_from) == 1 and taken_from[0] is not node:
        raise errors.AmbiguousFeatureError(
            f"feature {feature.name!r} was taken from the join of table "
            f"{taken_from[0].table.name} that is node {taken_from[0].id} of the query, but a "
            f"filter written here reads that table as node {node.id}; write the filter on the "
            "query of that join, before joining it"
        )
    return node.column(feature.name)


def _owner(feature: Feature, draft: _Draft, drafts: list[_Draft]) -> _Draft:
    """The node a filtered feature is a column of.

    A feature of the table of the node that holds the filter is that node's,
    also when the table occurs several times. A feature of another table is a
    column of the first node of that table, in the order of the ids. A feature
    without a table is looked for by name, in the node's own table first.
    Ported from FilterController.findFilteredFeature and the scoped lookup of
    QueryController.convertQueryDTO.
    """
    if feature.table is None:
        for node in (draft, *drafts):
            if node.table.schema.has_column(feature.name):
                return node
        raise errors.FeatureNotFoundError(
            f"Filtered feature: `{feature.name}` not found in any of the tables."
        )
    key = (feature.table.database, feature.table.name)
    for node in (draft, *drafts):
        if node.table_key == key:
            if not node.table.schema.has_column(feature.name):
                raise errors.FeatureNotFoundError(
                    f"Filtered feature: `{feature.name}` not found in table {node.table.name}."
                )
            return node
    raise errors.FeatureNotFoundError(
        f"Filtered feature: '{feature.name}' of table {key[1]} not found in main query."
    )


def _resolve_outputs(draft: _Draft, convention: AliasConvention) -> None:
    prefix = draft.prefix or ""
    primary = draft.table.primary_key

    def column(name: str) -> ResolvedFeature:
        ref = draft.column(name)
        return ResolvedFeature(prefix + name, name, ref.type, draft.id, COLUMN, name in primary)

    if not draft.is_history:
        draft.outputs = [column(name) for name in dict.fromkeys(draft.kept)]
        return
    if draft.collect is not None:
        spec = draft.collect
        folded = [
            ResolvedFeature(
                prefix + spec.output_name, spec.output_name, spec.output_type, draft.id, COLLECT
            )
        ]
    else:
        folded = [
            ResolvedFeature(prefix + output.name, output.name, output.type, draft.id, AGGREGATE)
            for output in draft.aggregate.outputs
        ]
    keys = [column(name) for name in dict.fromkeys(draft.kept) if name in primary]
    if convention is AliasConvention.PERSISTED:
        # Ported from TrainingDatasetController.collectFeatures.
        draft.outputs = keys + folded
        return
    # Ported from ConstructorController.generateSQL: the outputs stand where the
    # first folded feature was selected. An aggregate that selects none, a
    # count of rows for one, comes after the features of every node.
    placed = False
    for name in dict.fromkeys(draft.kept):
        if name in primary:
            draft.outputs.append(column(name))
        elif not placed:
            draft.outputs.extend(folded)
            placed = True
    if not placed:
        draft.outputs.extend(folded)
        draft.late = folded


def _features(drafts: list[_Draft]) -> tuple[ResolvedFeature, ...]:
    features: list[ResolvedFeature] = []
    for draft in drafts:
        features.extend(output for output in draft.outputs if output not in draft.late)
    for draft in drafts:
        features.extend(draft.late)
    if not features:
        raise errors.QueryError("the query selects no features")
    seen: set[str] = set()
    for feature in features:
        # The backend leaves such a pair to the engine. It arises when a table
        # is joined more than once without prefixes.
        if feature.name in seen:
            raise errors.OutputNameCollisionError(
                f"two features of the query are named {feature.name!r}; give one of the "
                "joins a prefix"
            )
        seen.add(feature.name)
    return tuple(features)


def _freeze(draft: _Draft) -> ResolvedNode:
    table = draft.table
    entity_key = tuple(
        name for name in table.primary_key if not draft.is_history or name != draft.order_column
    )
    return ResolvedNode(
        id=draft.id,
        parent_id=None if draft.parent is None else draft.parent.id,
        alias=draft.alias,
        table=table,
        prefix=draft.prefix,
        selected=tuple(draft.column(name) for name in draft.selected),
        outputs=tuple(draft.outputs),
        filter=draft.filter,
        joins=tuple(
            ResolvedJoin(child.join.join_type, tuple(child.keys), _freeze(child))
            for child in draft.children
        ),
        collect=draft.collect,
        aggregate=draft.aggregate,
        entity_key=entity_key,
        event_time=None if table.event_time is None else draft.column(table.event_time),
    )


def serving_keys(
    query: ResolvedQuery, label_only_nodes: Collection[int] = ()
) -> tuple[ServingKey, ...]:
    """The keys an online read of `query` takes.

    The root and each table joined directly to it give their primary key
    columns, without the order column of a collect or an aggregate. A key of a
    joined table that is joined on a primary key column of the root takes its
    value from that column and is not required; joined on any other column of
    the root, the caller has to give it, under the join's prefix. Tables under
    a nested join give no keys: their rows are found through the join.

    `label_only_nodes` are the ids of the nodes whose features are all labels of
    a feature view. Such a node is not read online and gives no keys; of the
    root, the keys that other tables are joined on are kept.

    A required key whose name is taken gets the prefix `<table>_<node id>_`
    before its own; the backend uses the feature group's id there, which a
    table does not have. Where that name is taken as well, a counter follows
    the node id (`<table>_<node id>_2_`), so that no two required keys share a
    name; the backend does not look.
    Ported from FeatureViewController.getServingKeys.
    """
    root = query.root
    root_key = root.table.primary_key
    label_only = set(label_only_nodes)
    taken: set[str] = set()
    keys: list[ServingKey] = []

    def prefix_for(name: str, prefix: str | None, node: ResolvedNode) -> str:
        given = prefix or ""
        if given + name not in taken:
            return given
        free = f"{node.table.name}_{node.id}_{given}"
        counter = 1
        while free + name in taken:
            counter += 1
            free = f"{node.table.name}_{node.id}_{counter}_{given}"
        return free

    for join, node in [(None, root), *((join, join.right) for join in root.joins)]:
        if join is not None and node.id in label_only:
            continue
        prefix = None if join is None else node.prefix
        node_key = node.table.primary_key
        covered: set[str] = set()
        for pair in () if join is None else join.on:
            name = pair.right.name
            if name not in node_key:
                continue
            required = pair.left.name not in root_key
            key_prefix = prefix_for(name, prefix, node) if required else prefix or ""
            keys.append(
                ServingKey(name, node.id, pair.right.type, required, key_prefix, pair.left.name)
            )
            taken.add(key_prefix + name)
            covered.add(name)
        for name in node_key:
            if name == node.order_column or name in covered:
                continue
            key_prefix = prefix_for(name, prefix, node)
            keys.append(ServingKey(name, node.id, node.column(name).type, True, key_prefix))
            taken.add(key_prefix + name)
    if root.id in label_only:
        joined_on = {key.join_on for key in keys}
        keys = [
            key
            for key in keys
            if key.node_id != root.id or key.prefix + key.feature_name in joined_on
        ]
    return tuple(keys)
