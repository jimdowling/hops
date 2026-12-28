# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""The RonSQL statements of an online read.

A feature that no read by primary key gives comes from a statement: the
aggregates of an entity's rows, its most recent rows, and the features of
tables joined under a joined table. RonSQL has no parameters, so a statement is
generated once as a `Template` and each read fills its slots with literals.

Ported from PreparedStatementBuilder of the Hopsworks backend (hopsworks-ee,
commit 82994764a9, which the line numbers given here are of). It generates the
same statements with `?` where a template has a slot. A statement reads one
database, and its tables are named without it.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

from hops import errors
from hops.schema import ColumnType
from hops.sql.literals import (
    RONSQL,
    base_type,
    decimal_precision_scale,
    quote_identifier,
    render_literal,
)
from hops.sql.model import (
    AGGREGATE_FUNCTIONS,
    INNER,
    JOIN_TYPES,
    NARY_AGGREGATE_FUNCTIONS,
    SQL_OPERATORS,
    AggregateOutput,
    BoolOp,
    ColumnComparison,
    Comparison,
    ResolvedJoin,
    ResolvedNode,
    flatten,
    history_filter_parts,
)

# `Slot.role`
KEY = "key"
KEYS = "keys"
WINDOW = "window"

# The most key literals of one statement over a batch of entities, and the most
# bytes of them: the statement stays bounded whatever the batch and however
# long its keys. The values are those of hopsworks-api's vector server.
IN_CHUNK = 256
IN_MAX_BYTES = 65536

_KEY_TYPES = (
    "tinyint",
    "smallint",
    "int",
    "integer",
    "bigint",
    "long",
    "decimal",
    "float",
    "double",
    "string",
    "boolean",
    "date",
    "timestamp",
)
_BIGINT = ColumnType("integer", bits=64)
# Column kinds that RonSQL neither returns nor aggregates, by their SQL names.
_UNREADABLE = {"text": "TEXT", "blob": "BLOB", "bit": "BIT"}


@dataclass(frozen=True)
class Slot:
    """A place in a statement that takes a literal at each read.

    `column` is the column the literal is compared with and `type` its feature
    type. `role` is `KEY` for one value of a key column, `KEYS` for a list of
    its values, and `WINDOW` for the start of an aggregation window: the time
    of the read less the window.
    """

    column: str
    type: str
    role: str = KEY


@dataclass(frozen=True)
class Template:
    """A statement with its slots.

    `parts` are the pieces of text around the slots, one more than there are
    slots. `database` is the database the statement reads. `types` gives the
    column type of every result column, by its name. `window_seconds` is the
    length of the window when the last slot has the role `WINDOW`. `key_column`
    is, for a statement over a batch of entities, the result column that says
    which entity a row is of.
    """

    database: str
    parts: tuple[str, ...]
    slots: tuple[Slot, ...]
    types: Mapping[str, ColumnType] = field(default_factory=dict)
    window_seconds: int | None = None
    key_column: str | None = None

    @property
    def text(self) -> str:
        """The statement with `?` at each slot, as the Hopsworks backend prints it."""
        return "?".join(self.parts)


class _Statement:
    """A template while it is written."""

    def __init__(self) -> None:
        self.parts = [""]
        self.slots: list[Slot] = []

    def add(self, text: str) -> None:
        self.parts[-1] += text

    def slot(self, slot: Slot) -> None:
        self.slots.append(slot)
        self.parts.append("")

    def template(self, database: str, types: Mapping[str, ColumnType], **more: Any) -> Template:
        return Template(database, tuple(self.parts), tuple(self.slots), types, **more)


def _name(name: str) -> str:
    return quote_identifier(name, RONSQL)


def _free_name(name: str, taken: Iterable[str]) -> str:
    """`name`, or `name` with a number after it, that is none of `taken`
    whatever the case. A statement gives names of its own to a first step and
    to a column; RonSQL looks a table up among them before the tables of the
    database, so one that a table of the statement has would hide the table."""
    used = {other.lower() for other in taken}
    free, number = name, 0
    while free.lower() in used:
        number += 1
        free = f"{name}{number}"
    return free


def _check_readable(node: ResolvedNode, columns: Iterable[str]) -> None:
    for column in columns:
        kind = node.table.schema.column(column).type.kind
        if kind in _UNREADABLE:
            raise errors.UnservableError(
                f"column {column} of table {node.table.name} is a {_UNREADABLE[kind]} column, "
                "which a RonSQL statement neither returns nor aggregates"
            )


def _check_not_year(node: ResolvedNode, output: AggregateOutput) -> None:
    if output.function in ("min", "max", "count"):
        return
    for column in output.columns:
        if node.table.schema.column(column.name).type.kind == "year":
            raise errors.UnservableError(
                f"{output.name} of table {node.table.name} is the {output.function} of the YEAR "
                f"column {column.name}: RonSQL gives the min, the max and the count of one only"
            )


def _linked(column_type: ColumnType) -> tuple[Any, ...] | None:
    """What has to be the same in two columns that a RonSQL join links: it
    converts no value. None for a type the schema does not know enough of."""
    if column_type.kind == "other":
        return None
    if column_type.kind == "boolean":
        column_type = ColumnType("integer", bits=8)
    return (
        column_type.kind,
        column_type.bits,
        column_type.unsigned,
        column_type.precision,
        column_type.scale,
        column_type.length,
    )


def _check_linked(parent: ResolvedNode, node: ResolvedNode, join: ResolvedJoin) -> None:
    for pair in join.on:
        left = parent.table.schema.column(pair.left.name).type
        right = node.table.schema.column(pair.right.name).type
        first, second = _linked(left), _linked(right)
        same = first is None or second is None or first == second
        for name in ("charset", "collation"):
            # Empty in a declared schema.
            given = {getattr(left, name).lower(), getattr(right, name).lower()} - {""}
            same = same and len(given) < 2
        if not same:
            raise errors.UnservableError(
                f"table {node.table.name} is joined under table {parent.table.name} on "
                f"{pair.right.name}, whose type is not that of {pair.left.name}: RonSQL joins "
                "columns of the same type, length and collation only"
            )


def _key_slot(node: ResolvedNode, column: str, role: str = KEY) -> Slot:
    kind = node.column(column).type
    if base_type(kind) not in _KEY_TYPES:
        raise errors.UnservableKeyError(
            f"the key column {column} of table {node.table.name} has type {kind}, of which "
            "no value can be written into a statement"
        )
    return Slot(column, kind, role)


def _where_keys(statement: _Statement, node: ResolvedNode, keys: Sequence[str]) -> None:
    for position, key in enumerate(keys):
        statement.add(f"{' AND ' if position else ''}{_name(key)} = ")
        statement.slot(_key_slot(node, key))


def _where_filter(node: ResolvedNode) -> str:
    """` AND <condition>` for each condition of the node's filter on its own
    rows, which are the ones folded. Conditions on other tables are not part
    of the statement.

    Raises an `OnlineFilterError` for a condition that cannot be printed.
    Ported from PreparedStatementBuilder.createServingPreparedStatementDTOS
    (lines 345-392), renderCondition and renderRonsqlLiteral.
    """
    table = node.table.name
    sql = ""
    for part in history_filter_parts(node)[0]:
        if isinstance(part, BoolOp):
            raise errors.FilterUnderOrError(
                f"the filter of table {table} holds an OR, which cannot be applied to its "
                "online collect or aggregation statement"
            )
        if isinstance(part, ColumnComparison):
            raise errors.FilterComparesColumnsError(
                f"the filter of table {table} compares {part.column.name} with "
                f"{part.other.name}; its online collect or aggregation statement takes "
                "comparisons with a value only"
            )
        column = part.column
        kind = base_type(column.type)
        if kind == "string":
            raise errors.StringFilterOnlineError(
                f"the filter of table {table} compares the string column {column.name}, "
                "which its online collect or aggregation statement would compare by the "
                "collation of the column"
            )
        if not isinstance(part, Comparison) or kind == "boolean":
            raise errors.FilterNotRenderableError(
                f"the filter on {column.name} of table {table} cannot be applied to its "
                "online collect or aggregation statement: it is not a comparison with a "
                "number, a date or a time"
            )
        literal = render_literal(part.value, column.type, RONSQL)
        sql += f" AND {_name(column.name)} {SQL_OPERATORS[part.condition]} {literal}"
    return sql


def _check_history_key(node: ResolvedNode) -> None:
    """Ported from PreparedStatementBuilder.validateHistoryKey."""
    key = node.table.primary_key
    order = node.order_column
    if len(key) < 2 or key[-1] != order:
        refusal = (
            errors.CollectKeyLayoutError
            if node.collect is not None
            else errors.AggregateKeyLayoutError
        )
        raise refusal(
            f"table {node.table.name} keeps no history per entity: its primary key has to "
            f"end in '{order}', after the entity key columns. Found ({', '.join(key)})"
        )


def _aggregate_call(output: AggregateOutput) -> str:
    if output.function not in (*AGGREGATE_FUNCTIONS, *NARY_AGGREGATE_FUNCTIONS):
        raise ValueError(f"unknown aggregate function {output.function!r}")
    function = output.function.upper()
    if not output.columns:
        return "COUNT(*)"
    arguments = ", ".join(_name(column.name) for column in output.columns)
    if output.function in NARY_AGGREGATE_FUNCTIONS:
        # GREATEST and LEAST are of one row; the MAX makes it an aggregate, as
        # the offline statement has it.
        return f"MAX({function}({arguments}))"
    return f"{function}({arguments})"


def _aggregate_type(node: ResolvedNode, output: AggregateOutput) -> ColumnType:
    if output.function in ("min", "max"):
        return node.table.schema.column(output.columns[0].name).type
    if output.function in ("sum", "avg"):
        if base_type(output.type) == "decimal":
            precision, scale = decimal_precision_scale(output.type)
            return ColumnType("decimal", precision=precision, scale=scale)
        if output.type == "double":
            return ColumnType("double")
    return _BIGINT


def aggregate_statement(node: ResolvedNode, *, grouped: bool = False) -> Template:
    """The aggregates of one entity's rows of `node`, an aggregate node, as one
    row whose columns are the unprefixed names of the outputs.

    With `grouped`, the statement is over a batch of entities: one row per
    entity that has rows, with its key in the first column. An entity without
    rows has no row there, and one row of an empty count in the other form.

    Raises `GroupedStatementError` for `grouped` when the entity key has more
    than one column or an output has the key column's name, an
    `OnlineFilterError` for a filter that cannot be applied,
    `AggregateKeyLayoutError` when the primary key does not end in the event
    time, and `UnservableError` for an aggregate of a TEXT, BLOB or BIT column.
    Ported from PreparedStatementBuilder.applyRonsqlAggregate and
    aggregateOutputs.
    """
    spec = node.aggregate
    if spec is None or spec.event_time is None:
        raise ValueError(f"table {node.table.name} is not aggregated")
    _check_history_key(node)
    _check_readable(node, (column.name for output in spec.outputs for column in output.columns))
    for output in spec.outputs:
        _check_not_year(node, output)
    keys = node.entity_key
    if grouped and len(keys) != 1:
        raise errors.GroupedStatementError(
            f"the entity key of table {node.table.name} has {len(keys)} columns; a statement "
            "over a batch of entities takes a key of one"
        )
    if grouped and any(output.name == keys[0] for output in spec.outputs):
        # RonSQL refuses two result columns of one name.
        raise errors.GroupedStatementError(
            f"an aggregate of table {node.table.name} is named {keys[0]}, the name under "
            "which a statement over a batch returns the entity key"
        )
    types = {output.name: _aggregate_type(node, output) for output in spec.outputs}
    outputs = ", ".join(
        f"{_aggregate_call(output)} AS {_name(output.name)}" for output in spec.outputs
    )
    table = _name(node.table.name)
    statement = _Statement()
    if grouped:
        key = _name(keys[0])
        types[keys[0]] = node.table.schema.column(keys[0]).type
        statement.add(f"SELECT {key}, {outputs} FROM {table} WHERE {key} IN (")
        statement.slot(_key_slot(node, keys[0], KEYS))
        statement.add(")")
    else:
        statement.add(f"SELECT {outputs} FROM {table} WHERE ")
        _where_keys(statement, node, keys)
    statement.add(_where_filter(node))
    if spec.window_seconds is not None:
        statement.add(f" AND {_name(spec.event_time.name)} >= ")
        statement.slot(Slot(spec.event_time.name, spec.event_time.type, WINDOW))
    if grouped:
        statement.add(f" GROUP BY {key}")
    statement.add(";")
    return statement.template(
        node.table.database,
        types,
        window_seconds=spec.window_seconds,
        key_column=keys[0] if grouped else None,
    )


def collect_statement(node: ResolvedNode, *, limit: int | None = None) -> Template:
    """The most recent rows of one entity of `node`, a collect node: its
    primary key columns and the collected fields, at most `limit` rows when
    that is less than the N of the collect.

    The rows come in no order: the reader sorts them by the order column.
    There is no form over a batch of entities, since a limit counts the rows
    of all of them.

    Raises an `OnlineFilterError` for a filter that cannot be applied,
    `CollectKeyLayoutError` when the primary key does not end in the order
    column, and `UnservableError` for a collected TEXT column. Ported from
    PreparedStatementBuilder.buildRonsqlCollectTemplate and
    collectSourceFeatures.
    """
    spec = node.collect
    if spec is None:
        raise ValueError(f"table {node.table.name} is not collected")
    _check_history_key(node)
    table = node.table
    names = list(dict.fromkeys([*table.primary_key, *(column.name for column in spec.fields)]))
    _check_readable(node, names)
    columns = ", ".join(_name(name) for name in names)
    count = spec.n if limit is None else min(spec.n, limit)
    step = _free_name("t", [table.name])
    statement = _Statement()
    statement.add(f"WITH {step} AS (SELECT {columns} FROM {_name(table.name)} WHERE ")
    _where_keys(statement, node, node.entity_key)
    statement.add(_where_filter(node))
    statement.add(
        f" ORDER BY {_name(spec.order_by.name)} DESC LIMIT {count:d}) SELECT {columns} FROM {step};"
    )
    return statement.template(
        table.database, {name: table.schema.column(name).type for name in names}
    )


def chain_statements(
    root: ResolvedNode, served: Collection[str], *, grouped: bool = False
) -> tuple[Template, ...]:
    """The statements that read the features of the tables joined under `root`,
    a table that is itself read by its primary key.

    `served` are the output names of the features to read. A statement starts
    from the row of `root` with a given primary key, follows joins to the rows
    they find, and returns at most one row, whose columns are output names.
    When every join under `root` is an inner join there is one statement for
    all of them, which finds no row when any join finds none. When every join
    is a left join there is one statement per joined table with a served
    feature, following only the joins that lead to it. The result is empty when
    nothing under `root` is served.

    With `grouped`, the statements are over a batch of rows of `root`: one row
    per key that finds rows, with the key in a column of the key column's name.

    Raises `MixedJoinSubtreeError`, `PartialKeyHopError` and
    `CrossDatabaseStatementError` for joins no statement follows,
    `UnservableError` for a served TEXT, BLOB or BIT column, and
    `GroupedStatementError` for `grouped` when the primary key of `root` has
    more than one column or a served feature has the key column's name.
    Ported from PreparedStatementBuilder.buildRonsqlSnowflakeTemplates and
    buildSnowflakeStatement.
    """
    nodes = flatten(root)
    nested = nodes[1:]
    parents = {join.right.id: (parent, join) for parent in nodes for join in parent.joins}
    key = root.table.primary_key
    if grouped and len(key) != 1:
        raise errors.GroupedStatementError(
            f"the primary key of table {root.table.name} has {len(key)} columns; a statement "
            "over a batch of entities takes a key of one"
        )
    join_types = set()
    for node in nested:
        join = parents[node.id][1]
        table = node.table.name
        if join.type not in JOIN_TYPES:
            raise errors.UnsupportedJoinTypeError(f"a {join.type} join of table {table}")
        if node.is_history:
            raise errors.NestedHistoryError(
                f"the collect or aggregation on table {table} is under the join of table "
                f"{root.table.name}; join it directly to the root"
            )
        if node.table.database != root.table.database:
            raise errors.CrossDatabaseStatementError(
                f"table {table} is in database {node.table.database} and table "
                f"{root.table.name}, which it is joined under, in {root.table.database}"
            )
        if not join.on:
            raise errors.UnservableError(f"the join of table {table} has no keys")
        if {pair.right.name for pair in join.on} != set(node.table.primary_key):
            raise errors.PartialKeyHopError(
                f"the join of table {table} under table {root.table.name} is not on the "
                f"whole primary key of {table} ({', '.join(node.table.primary_key)})"
            )
        _check_linked(parents[node.id][0], node, join)
        _check_readable(node, (o.source for o in node.outputs if o.name in served))
        if grouped and any(o.name == key[0] for o in node.outputs if o.name in served):
            raise errors.GroupedStatementError(
                f"a feature of table {table} is named {key[0]}, the name under which a "
                f"statement over a batch returns the key of table {root.table.name}"
            )
        join_types.add(join.type)
    if len(join_types) > 1:
        raise errors.MixedJoinSubtreeError(
            f"the joins under table {root.table.name} are a mix of inner and left joins; "
            "make them all inner or all left"
        )
    if join_types == {INNER}:
        chains = [(nested, nested)]
    else:
        chains = [(_path(node, root, parents), (node,)) for node in nested]
    templates = [
        _chain_statement(root, traversed, projected, served, grouped, parents)
        for traversed, projected in chains
        if any(output.name in served for node in projected for output in node.outputs)
    ]
    return tuple(templates)


def _path(
    node: ResolvedNode,
    root: ResolvedNode,
    parents: Mapping[int, tuple[ResolvedNode, ResolvedJoin]],
) -> tuple[ResolvedNode, ...]:
    path = [node]
    while parents[path[0].id][0].id != root.id:
        path.insert(0, parents[path[0].id][0])
    return tuple(path)


def _chain_statement(
    root: ResolvedNode,
    traversed: Sequence[ResolvedNode],
    projected: Sequence[ResolvedNode],
    served: Collection[str],
    grouped: bool,
    parents: Mapping[int, tuple[ResolvedNode, ResolvedJoin]],
) -> Template:
    """One statement: `traversed` are the joined nodes it follows, a parent
    before its children, and `projected` those whose features it returns."""
    key = root.table.primary_key
    step = _free_name("b", [root.table.name, *(node.table.name for node in traversed)])
    # The first step reads the row of `root`: its key in a batch, and the
    # columns the joins directly under it are on.
    carried = list(key) if grouped else []
    joins = ""
    for node in traversed:
        parent, join = parents[node.id]
        direct = parent.id == root.id
        parent_alias = step if direct else f"j{parent.id}"
        alias = f"j{node.id}"
        conditions = []
        for pair in join.on:
            if direct and pair.left.name not in carried:
                carried.append(pair.left.name)
            conditions.append(
                f"{_name(alias)}.{_name(pair.right.name)} = "
                f"{_name(parent_alias)}.{_name(pair.left.name)}"
            )
        joins += f"\nJOIN {_name(node.table.name)} AS {_name(alias)} ON {' AND '.join(conditions)}"
    types: dict[str, ColumnType] = {}
    projections = []
    for node in projected:
        for output in node.outputs:
            if output.name in served:
                projections.append(
                    f"{_name(f'j{node.id}')}.{_name(output.source)} AS {_name(output.name)}"
                )
                types[output.name] = node.table.schema.column(output.source).type
    if grouped:
        projections.append(f"{_name(step)}.{_name(key[0])} AS {_name(key[0])}")
        types[key[0]] = root.table.schema.column(key[0]).type
    group = ", ".join(_name(column) for column in carried)
    # RonSQL refuses a statement without an aggregate. The count, which nothing
    # reads, makes the first step one, grouped by the columns it carries.
    count = _free_name("hw_cnt", carried)
    statement = _Statement()
    statement.add(
        f"WITH {_name(step)} AS (SELECT {group}, COUNT(*) AS {_name(count)}"
        f"\nFROM {_name(root.table.name)}\nWHERE "
    )
    if grouped:
        statement.add(f"{_name(key[0])} IN (")
        statement.slot(_key_slot(root, key[0], KEYS))
        statement.add(")")
    else:
        _where_keys(statement, root, key)
    statement.add(
        f"\nGROUP BY {group})\nSELECT {', '.join(projections)}\nFROM {_name(step)}{joins};"
    )
    return statement.template(root.table.database, types, key_column=key[0] if grouped else None)


def bind(template: Template, values: Sequence[Any], now: datetime | None = None) -> str:
    """The statement of `template` for one read.

    `values` holds the value of each `KEY` slot in order, and for a `KEYS`
    slot the list of key values. `now` is the time of the read, in UTC when it
    has no time zone; a template with a window needs it.

    Raises `LiteralError` for a value that is not of its column's type, and
    ValueError when the values are not as many as the slots.
    """
    literals = []
    for slot, value in zip(_key_slots(template, len(values)), values):
        if slot.role == KEYS:
            literals.append(", ".join(render_literal(key, slot.type, RONSQL) for key in value))
        else:
            literals.append(render_literal(value, slot.type, RONSQL))
    return _fill(template, literals, now)


def bind_batch(template: Template, keys: Sequence[Any], now: datetime | None = None) -> list[str]:
    """The statements of `template`, which has one `KEYS` slot, that together
    read the entities `keys`: each takes at most `IN_CHUNK` keys and
    `IN_MAX_BYTES` bytes of key literals. Give each key once.

    Ported from VectorServer._chunk_ronsql_literals of hopsworks-api.
    """
    [slot] = _key_slots(template, 1)
    if slot.role != KEYS:
        raise ValueError("the template is of one entity")
    chunks: list[list[str]] = [[]]
    size = 0
    for key in keys:
        literal = render_literal(key, slot.type, RONSQL)
        # The statement travels as UTF-8; 2 is the separator.
        length = len(literal.encode("utf-8")) + 2
        if chunks[-1] and (len(chunks[-1]) >= IN_CHUNK or size + length > IN_MAX_BYTES):
            chunks.append([])
            size = 0
        chunks[-1].append(literal)
        size += length
    return [_fill(template, [", ".join(chunk)], now) for chunk in chunks if chunk]


def _key_slots(template: Template, given: int) -> list[Slot]:
    slots = [slot for slot in template.slots if slot.role != WINDOW]
    if len(slots) != given:
        raise ValueError(f"the statement takes {len(slots)} key values, not {given}")
    return slots


def _fill(template: Template, literals: Sequence[str], now: datetime | None) -> str:
    text = [template.parts[0]]
    keys = iter(literals)
    for slot, part in zip(template.slots, template.parts[1:]):
        if slot.role == WINDOW:
            if now is None or template.window_seconds is None:
                raise ValueError("a statement with a window needs the time of the read")
            start = now - timedelta(seconds=template.window_seconds)
            text.append(render_literal(start, slot.type, RONSQL))
        else:
            text.append(next(keys))
        text.append(part)
    return "".join(text)
