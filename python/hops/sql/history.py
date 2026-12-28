# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""Collect and aggregate under a point-in-time join.

Every row of the root gets the collect or the aggregates of the joined table as
they stood at the root row's event time. Three plans compute them; which one a
join takes is decided in `hops.sql.pit`.

The running window (`running_collect`, `running_aggregate`) gives one row per
source event with the collect or the aggregates as of that event. The ordinary
point-in-time join then picks the newest event at or before the root row.

The timeline of the labels (`per_label_collect`, `per_label_aggregate`) puts
the distinct keys and event times of the root among the events of their
entity, in time order, and reads each label's history from the rows before it.
It matches one row to a root row, so nothing ranks them, and its cost grows
with events plus labels and not with their product.

The windowed timeline (`windowed_timeline`) computes an aggregate with a
window or a time-to-live, whose rows expire between the entity's last event
and the root row, so the window has to be anchored at the root row.

A table with a time-to-live keeps expired rows offline. `feature_expression`
leaves them out of a collect and reads a match that had expired as no match.

Ported from ConstructorController: buildCollectRunningCteNode,
buildAggregateRunningCteNode, timelineOfLabels, buildCollectPerLabelNode,
buildAggregatePerLabelNode, buildWindowedAggregateTimelineSubquery and the
output rules of generateSQL. The names of the columns and relations they make
up are the backend's.
"""

from __future__ import annotations

from collections.abc import Sequence

from hops.sql import filters, pushdown
from hops.sql.dialect import ARRAY_ELEMENT, bare, clauses
from hops.sql.literals import base_type, decimal_precision_scale
from hops.sql.model import (
    AGGREGATE,
    COLLECT,
    COLUMN,
    INNER,
    AggregateOutput,
    ResolvedFeature,
    ResolvedJoin,
    ResolvedNode,
    ResolvedQuery,
    columns_read,
    conjunction,
    conjuncts,
    history_filter_parts,
)
from hops.sql.source import Context
from hops.validate import aggregate_reach_micros, history_ttl_seconds

LABELS = "hopsworks_labels"
LABEL_KEY = "hopsworks_label_key_"
LABEL_TIME = "hopsworks_label_time"
ENTITY = "hopsworks_tl_e_"
ORDINAL = "hopsworks_tl_ord"
MARKER = "hopsworks_tl_marker"
SEQUENCE = "hopsworks_tl_seq"
BUCKET = "hopsworks_tl_bkt"
SOURCE_TIME = "hopsworks_tl_src_evt"
SOURCE_ORDINAL = "hopsworks_tl_src_ord"
VALUE = "hopsworks_tl_v_"
COUNT_VALUE = "hopsworks_tl_cv_"
SUM_VALUE = "hopsworks_tl_sv_"
COUNT_FORWARD = "hopsworks_tl_cf_"
COUNT_BACKWARD = "hopsworks_tl_cb_"
SUM_FORWARD = "hopsworks_tl_sf_"
SUM_BACKWARD = "hopsworks_tl_sb_"
FORWARD = "hopsworks_tl_f_"
BACKWARD = "hopsworks_tl_b_"
TIME_SO_FAR = "hopsworks_tl_ce"
ORDINAL_SO_FAR = "hopsworks_tl_co"
PAYLOAD = "hopsworks_tl_payload_"
OUTPUT = "hopsworks_tl_out_"
FOLD = "hopsworks_tl_fold_"
TIMELINE = "hopsworks_tl"
WINDOWED = "hopsworks_tl_win"
AGGREGATED = "hopsworks_tl_agg"
SPINE = "hopsworks_tl_spine"
BOUNDS = "hopsworks_tl_bounds"
BOUNDS_ENTITY = "hopsworks_tl_be_"
BOUNDS_LOW = "hopsworks_tl_blo"
BOUNDS_HIGH = "hopsworks_tl_bhi"
ROLES = "hopsworks_tl_roles"
ROLE = "hopsworks_tl_role"
LATEST = "hopsworks_tl_latest"
EVENTS = "hopsworks_tl_events"
TAKE = "hopsworks_tl_take"
LABELLED = "hopsworks_tl_lab"
BLOCKS = "hopsworks_tl_blk"

_CUMULATIVE = "RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW"
# From the narrowest.
_INTEGER_TYPES = ("tinyint", "smallint", "int", "bigint")
_INTEGER_DIGITS = dict(zip(_INTEGER_TYPES, (3, 5, 10, 19)))
# How many digits every number can have and stay itself.
_FLOATING_DIGITS = {"float": 6, "double": 15}


def is_windowed(node: ResolvedNode) -> bool:
    """Whether the node is an aggregate whose rows stop counting: one with a
    window, or of a table with a time-to-live."""
    return aggregate_reach_micros(node) is not None


def has_windowed_join(query: ResolvedQuery) -> bool:
    """Whether an aggregate with a window or a time-to-live is joined to the
    root. An ASOF join picks one row and cannot compute a window anchored at
    the root row, so such a query takes the rank form in every dialect.
    Ported from ConstructorController.hasWindowedAggregateJoin."""
    return any(is_windowed(join.right) for join in query.root.joins)


def reads_per_label(ctx: Context, join: ResolvedJoin) -> bool:
    """Whether the rank form reads the history of the joined node per row of
    the root, from the timeline of the labels. The join has to be on exactly
    the entity key with types that share a column: the labels become rows
    among the events.
    Ported from ConstructorController.readsHistoryPerLabel."""
    root, node = ctx.query.root, join.right
    if not node.is_history or is_windowed(node) or node.event_time is None:
        return False
    if node.order_column != node.event_time.name or root.event_time is None:
        return False
    joined = [key.right.name for key in join.on]
    if len(set(joined)) != len(joined) or set(joined) != set(node.entity_key):
        return False
    if not all(_shares_column(key.left.type, key.right.type) for key in join.on):
        return False
    if not _shares_column(root.event_time.type, node.event_time.type):
        return False
    # Sorting the collected rows cannot order maps.
    return node.collect is None or not any(
        "map<" in field.type.lower() for field in node.collect.fields[1:]
    )


def _shares_column(label_type: str, history_type: str) -> bool:
    """Whether the values of a column of the labels can stand in a column of
    the history: its type stays the history's, and no two values of the
    labels become one, as '1' and '01' do as numbers.
    Ported from ConstructorController.sharesColumn."""
    if not label_type or not history_type:
        return False
    label = "int" if label_type.strip().lower() == "integer" else label_type.strip().lower()
    history = "int" if history_type.strip().lower() == "integer" else history_type.strip().lower()
    if label == history:
        return True
    return (
        label in _INTEGER_TYPES
        and history in _INTEGER_TYPES
        and _INTEGER_TYPES.index(label) <= _INTEGER_TYPES.index(history)
    )


def partitions_as_it_joins(label_type: str, history_type: str) -> bool:
    """Whether the windowed timeline counts for a root row the events an
    equality of two columns of these types matches. It joins the events to the
    root on that equality and then puts the two columns in one, which it
    partitions by. A string is compared with a number as a number, so '1' and
    '01' match the events of one number and stay two values of the column:
    each would get the events of both. A bigint and a double become doubles,
    in which two labels that differ can be one value, which gets the events of
    both. A type that is not known is taken to agree."""
    label, history = base_type(label_type), base_type(history_type)
    if not label or not history or label == history != "decimal":
        return True
    if "string" in (label, history):
        return False
    first, second = _digits(label_type), _digits(history_type)
    if first is None or second is None or {label, history} == {*_FLOATING_DIGITS}:
        return True
    whole, scale = max(first[0], second[0]), max(first[1], second[1])
    for kind, digits in _FLOATING_DIGITS.items():
        if kind in (label, history):
            return whole + scale <= digits
    return whole + scale <= 38


def _digits(feature_type: str) -> tuple[int, int] | None:
    """The digits a number has before and after the point: for a floating type
    none, since it takes those of the other. None for a type that is no
    number."""
    kind = base_type(feature_type)
    kind = "int" if kind == "integer" else kind
    if kind in _INTEGER_DIGITS:
        return _INTEGER_DIGITS[kind], 0
    if kind in _FLOATING_DIGITS:
        return 0, 0
    if kind == "decimal":
        precision, scale = decimal_precision_scale(feature_type)
        return precision - scale, scale
    return None


class _Printer:
    """The spellings the builders share."""

    def __init__(self, ctx: Context) -> None:
        self.ctx = ctx
        self.dialect = ctx.dialect
        self.quote = ctx.dialect.quote
        self.column = ctx.dialect.column

    def named(self, expression: str, name: str) -> str:
        return self.dialect.alias(expression, self.quote(name))

    def relation(self, query: str, alias: str, quoted: bool = False) -> str:
        """A subquery under an alias, which the backend quotes for some of its
        relations and leaves bare for others."""
        return self.dialect.alias(f"({query})", self.quote(alias) if quoted else bare(alias))

    def micros(self, node: ResolvedNode, relation: str | None = None) -> str:
        """The event time of a node in microseconds, read from the node's alias
        or from `relation`, the element of a collected array.
        Ported from ConstructorController.eventMicros."""
        time = node.event_time
        if relation is None:
            column = self.column(node.alias, time.name)
        else:
            column = f"{relation}.{self.quote(time.name)}"
        if base_type(time.type) == "date":
            column = f"CAST({column} AS TIMESTAMP)"
        return self.dialect.unix_micros(column)

    def own_filter(self, node: ResolvedNode, left: int = 0, right: int = 0) -> str | None:
        """The conditions of a node's filter on its own columns."""
        own = conjunction(
            part
            for part in conjuncts(node.filter)
            if all(column.node_id == node.id for column in columns_read(part))
        )
        if own is None:
            return None
        return filters.render(own, self.dialect, self.ctx.column, left, right)

    def roles(self) -> str:
        """The two rows that turn a label into the two rows that read for it."""
        role = self.quote(ROLE)
        first = f"SELECT {self.dialect.alias('1', role)}"
        second = f"SELECT {self.dialect.alias('2', role)}"
        return self.relation(clauses(first, "UNION ALL", second), ROLES)


def _case(when: str, then: str, otherwise: str = "NULL") -> str:
    return f"CASE WHEN {when} THEN {then} ELSE {otherwise} END"


def _where(*conditions: str | None) -> str | None:
    given = [condition for condition in conditions if condition]
    return "WHERE " + " AND ".join(given) if given else None


def _bucket(printer: _Printer, expression: str, width: int) -> str:
    """Ported from ConstructorController.bucketExpr."""
    return printer.dialect.cast(f"FLOOR({expression} / {width})", "bigint")


def alive(ctx: Context, node: ResolvedNode) -> str | None:
    """The condition that the event a collect node matched to the root row had
    not expired at the root row's time. None for a node without time-to-live,
    for an aggregate, whose window leaves expired rows out, and for the root."""
    ttl = history_ttl_seconds(node)
    if ttl is None or node.collect is None or node.parent_id != ctx.query.root.id:
        return None
    printer = _Printer(ctx)
    return f"{printer.micros(node)} > {_expiry(printer, ctx.query.root, ttl)}"


def _expiry(printer: _Printer, spine: ResolvedNode, ttl: int) -> str:
    """The newest event time, in microseconds, that has expired at the event
    time of a row of `spine`. Ported from ConstructorController.expiryMicros."""
    return f"{printer.micros(spine)} - {ttl * 1_000_000}"


def inner_matches_alive(ctx: Context) -> list[str]:
    """What an inner join onto a collect with a time-to-live adds to the WHERE
    of its statement: a row whose match had expired has no match. An ASOF join
    takes one inequality, so the condition cannot stand in its ON."""
    conditions = []
    for join in ctx.query.root.joins:
        condition = alive(ctx, join.right)
        if condition is not None and join.type == INNER:
            conditions.append(condition)
    return conditions


def feature_expression(ctx: Context, feature: ResolvedFeature) -> str:
    """How a point-in-time statement reads a feature where the relation of its
    node is in reach: the select list of the ASOF form and the WITH queries of
    the rank form.

    A collect of a table with a time-to-live keeps the elements that had not
    expired at the root row's time; when the matched event itself had expired,
    every feature of the node reads as without a match. A joined collect
    without a match is an empty array and a joined count is 0, as in online
    serving.
    """
    node = ctx.query.node(feature.node_id)
    dialect = ctx.dialect
    column = dialect.column(node.alias, feature.source)
    if not node.is_history:
        return column
    matched = alive(ctx, node)
    if feature.kind == COLLECT:
        ttl = history_ttl_seconds(node)
        if ttl is not None:
            printer = _Printer(ctx)
            column = dialect.keep_newer(
                column, printer.micros(node, ARRAY_ELEMENT), _expiry(printer, ctx.query.root, ttl)
            )
        if matched is not None:
            column = _case(matched, column)
        return column if node.is_root else f"COALESCE({column}, {dialect.empty_array()})"
    if feature.kind == AGGREGATE:
        return joined_output(ctx, feature, column)
    return column if matched is None else _case(matched, column)


def joined_output(ctx: Context, feature: ResolvedFeature, column: str) -> str:
    """`column`, the output of a collect or an aggregate, with the value a
    root row without a match gets. Ported from ConstructorController.isJoinedCount
    and isJoinedCollect."""
    node = ctx.query.node(feature.node_id)
    if node.is_root:
        return column
    if feature.kind == COLLECT:
        return f"COALESCE({column}, {ctx.dialect.empty_array()})"
    if feature.kind == AGGREGATE and node.aggregate.output(feature.source).function == "count":
        return f"COALESCE({column}, 0)"
    return column


def _inside_filter(ctx: Context, node: ResolvedNode, left: int = 0, right: int = 0) -> str | None:
    inside = conjunction(history_filter_parts(node)[0])
    if inside is None:
        return None
    return filters.render(inside, ctx.dialect, ctx.column, left, right)


def _join_keys(ctx: Context, node: ResolvedNode) -> list[str]:
    """The columns a history root is joined on besides its entity key and
    order column, which its relation has to give.
    Ported from ConstructorController.addHistoryJoinKeys."""
    given = {*node.entity_key, node.order_column}
    names = [key.left.name for join in node.joins for key in join.on if key.left.name not in given]
    return [ctx.dialect.column(node.alias, name) for name in dict.fromkeys(names)]


def _from_start(ctx: Context, node: ResolvedNode, relation: str) -> str:
    """The rows of a history root from the start of the read on. They are
    selected after their windows are computed, so the first of them keep the
    events before the start. Ported from ConstructorController.fromHistoryStart."""
    if ctx.history_start is None or not node.is_root:
        return relation
    time = node.event_time
    start = f"{ctx.column(time)} >= {ctx.dialect.literal(ctx.history_start, time.type)}"
    rows = clauses("SELECT *", f"FROM {relation}", f"WHERE {start}")
    return ctx.dialect.alias(f"({rows})", ctx.alias(node))


def running_collect(ctx: Context, node: ResolvedNode) -> str:
    """One row per event of the node's table with the newest `n` rows of its
    entity up to that event, under the node's alias. The frame is in time
    order, so the newest-first array is its reverse and nothing is sorted."""
    dialect, spec, alias = ctx.dialect, node.collect, node.alias
    entity = [dialect.column(alias, key) for key in node.entity_key]
    order = ctx.column(spec.order_by)
    struct = dialect.struct(
        [(field.name, dialect.column(alias, field.name)) for field in spec.fields]
    )
    frame = (
        f"{dialect.collect_list(struct)} OVER (PARTITION BY {', '.join(entity)} ORDER BY {order} "
        f"ROWS BETWEEN {int(spec.n) - 1} PRECEDING AND CURRENT ROW)"
    )
    folded = frame if spec.ascending else dialect.reverse(frame)
    select = [
        *entity,
        order,
        *_join_keys(ctx, node),
        dialect.alias(folded, dialect.quote(spec.output_name)),
    ]
    running = clauses(
        f"SELECT {', '.join(select)}",
        f"FROM {ctx.table(node)}",
        _where(_inside_filter(ctx, node)),
    )
    return _from_start(ctx, node, dialect.alias(f"({running})", ctx.alias(node)))


def running_aggregate(ctx: Context, node: ResolvedNode) -> str:
    """One row per event of the node's table with the aggregates of its entity
    up to that event, under the node's alias. A window or a time-to-live makes
    the frame a range of microseconds, so that the engines agree below a
    second at its bound."""
    dialect, spec, alias = ctx.dialect, node.aggregate, node.alias
    entity = [dialect.column(alias, key) for key in node.entity_key]
    time = ctx.column(spec.event_time)
    reach = aggregate_reach_micros(node)
    if reach is None:
        frame = f"ORDER BY {time} {_CUMULATIVE}"
    else:
        frame = (
            f"ORDER BY {dialect.unix_micros(time)} RANGE BETWEEN {reach} PRECEDING AND CURRENT ROW"
        )
    over = f"OVER (PARTITION BY {', '.join(entity)} {frame})"
    outputs = [
        dialect.alias(
            pushdown.cast_output(
                dialect, f"{pushdown.aggregate_call(dialect, output, ctx.column)} {over}", output
            ),
            dialect.quote(output.name),
        )
        for output in spec.outputs
    ]
    running = clauses(
        f"SELECT {', '.join([*entity, time, *_join_keys(ctx, node), *outputs])}",
        f"FROM {ctx.table(node)}",
        _where(_inside_filter(ctx, node)),
    )
    return _from_start(ctx, node, dialect.alias(f"({running})", ctx.alias(node)))


def label_time_condition(ctx: Context, join: ResolvedJoin) -> str:
    """What matches a row of the root to the history computed for it."""
    root = ctx.query.root
    return f"{ctx.column(root.event_time)} = {ctx.dialect.column(join.right.alias, LABEL_TIME)}"


def _timeline_of_labels(
    printer: _Printer, node: ResolvedNode, join: ResolvedJoin, event_columns: Sequence[str]
) -> str:
    """The events of the entities that have a label, up to the last label of
    each, UNION ALL the distinct labels. Its columns are the entity key and
    the event time under the names of the history, the marker (0 on an event,
    1 on a label) and `event_columns`, which are NULL on a label."""
    ctx, quote, column = printer.ctx, printer.quote, printer.column
    root, alias = ctx.query.root, node.alias
    time = node.event_time.name
    label_filter = printer.own_filter(root)

    keys = [ctx.column(key.left) for key in join.on]
    bounds = clauses(
        "SELECT "
        + ", ".join(
            [
                *(printer.named(key, f"{BOUNDS_ENTITY}{at}") for at, key in enumerate(keys)),
                printer.named(f"MAX({ctx.column(root.event_time)})", BOUNDS_HIGH),
            ]
        ),
        f"FROM {ctx.table(root)}",
        _where(label_filter),
        f"GROUP BY {', '.join(keys)}",
    )
    labelled_entity = " AND ".join(
        f"{ctx.column(key.right)} = {quote(f'{BOUNDS_ENTITY}{at}')}"
        for at, key in enumerate(join.on)
    )
    events = clauses(
        "SELECT "
        + ", ".join(
            [
                *(column(alias, key) for key in node.entity_key),
                column(alias, time),
                printer.named("0", MARKER),
                *event_columns,
            ]
        ),
        f"FROM {ctx.table(node)}",
        f"INNER JOIN {printer.relation(bounds, BOUNDS)} ON {labelled_entity}",
        _where(
            f"{column(alias, time)} <= {quote(BOUNDS_HIGH)}",
            _inside_filter(ctx, node, filters.AFTER_AND),
        ),
    )

    distinct = clauses(
        "SELECT DISTINCT "
        + ", ".join(
            [
                *(printer.named(key, f"{LABEL_KEY}{at}") for at, key in enumerate(keys)),
                printer.named(ctx.column(root.event_time), LABEL_TIME),
            ]
        ),
        f"FROM {ctx.table(root)}",
        _where(label_filter),
    )
    # The keys of the labels in the order of the history's entity key.
    label_keys = [
        column(LABELS, f"{LABEL_KEY}{at}")
        for name in node.entity_key
        for at, key in enumerate(join.on)
        if key.right.name == name
    ]
    labels = clauses(
        "SELECT "
        + ", ".join([*label_keys, column(LABELS, LABEL_TIME), "1", *["NULL"] * len(event_columns)]),
        f"FROM {printer.relation(distinct, LABELS, quoted=True)}",
    )
    return printer.relation(clauses(events, "UNION ALL", labels), TIMELINE)


def _so_far(printer: _Printer, node: ResolvedNode) -> str:
    """The rows of an entity in the timeline of the labels up to the current
    one. An event sorts before a label of its time, so a label has the events
    up to its time before it."""
    quote = printer.quote
    entity = ", ".join(quote(key) for key in node.entity_key)
    return (
        f"OVER (PARTITION BY {entity} ORDER BY {quote(node.event_time.name)}, {quote(MARKER)} "
        "ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)"
    )


def _events_so_far(printer: _Printer, so_far: str) -> str:
    """The position of an event among those of its entity and, on a label, the
    position of the newest event up to its time."""
    return f"SUM(1 - {printer.quote(MARKER)}) {so_far}"


def _latest_so_far(printer: _Printer, node: ResolvedNode, so_far: str) -> str:
    quote = printer.quote
    newest = _case(f"{quote(MARKER)} = 0", quote(node.event_time.name))
    return f"MAX({newest}) {so_far}"


def per_label_collect(ctx: Context, node: ResolvedNode, join: ResolvedJoin) -> str:
    """The newest `n` events of each label, under the node's alias, with the
    columns of `running_collect` at the event the label is matched to and the
    label's time as `hopsworks_label_time`.

    Events and labels are numbered per entity in time order: an event by its
    position, a label by the number of events up to its time. The events are
    folded into blocks of `n` positions. The newest `n` events of a label are
    the first of the block its number falls in and the last of the block
    before, so a label reads two blocks, however long its history is.
    """
    printer = _Printer(ctx)
    dialect, quote, column = printer.dialect, printer.quote, printer.column
    spec, alias = node.collect, node.alias
    time = spec.order_by.name
    n = int(spec.n)
    values = [field.name for field in spec.fields[1:]]

    so_far = _so_far(printer, node)
    numbered = printer.relation(
        clauses(
            "SELECT *, "
            + ", ".join(
                [
                    printer.named(_events_so_far(printer, so_far), SEQUENCE),
                    printer.named(_latest_so_far(printer, node, so_far), LATEST),
                ]
            ),
            "FROM "
            + _timeline_of_labels(printer, node, join, [column(alias, name) for name in values]),
        ),
        WINDOWED,
    )
    block = _bucket(printer, f"({quote(SEQUENCE)} - 1)", n)
    entity = [quote(key) for key in node.entity_key]

    struct = dialect.struct([(field.name, quote(field.name)) for field in spec.fields])
    blocks = clauses(
        "SELECT "
        + ", ".join(
            [
                *entity,
                printer.named(block, BUCKET),
                printer.named(dialect.sort_array(dialect.collect_list(struct), True), EVENTS),
            ]
        ),
        f"FROM {numbered}",
        f"WHERE {quote(MARKER)} = 0",
        f"GROUP BY {', '.join([*entity, block])}",
    )
    labelled = clauses(
        "SELECT "
        + ", ".join(
            [
                *entity,
                printer.named(quote(time), LABEL_TIME),
                printer.named(quote(LATEST), time),
                printer.named(block, BUCKET),
                printer.named(f"{quote(SEQUENCE)} - {n} * {block}", TAKE),
            ]
        ),
        f"FROM {numbered}",
        f"WHERE {quote(MARKER)} = 1 AND {quote(SEQUENCE)} > 0",
    )
    # Role 1 reads the block of the label and role 2 the block before it.
    of_block = " AND ".join(
        [
            *(f"{column(BLOCKS, key)} = {column(LABELLED, key)}" for key in node.entity_key),
            f"{column(BLOCKS, BUCKET)} = {column(LABELLED, BUCKET)} + 1 - {quote(ROLE)}",
        ]
    )
    take = column(LABELLED, TAKE)
    events = column(BLOCKS, EVENTS)
    newest = _case(
        f"{quote(ROLE)} = 1",
        dialect.slice(events, "1", dialect.cast(take, "int")),
        dialect.slice(
            events, dialect.cast(f"{take} + 1", "int"), dialect.cast(f"{n} - {take}", "int")
        ),
    )
    grouped = [
        *(column(LABELLED, key) for key in node.entity_key),
        column(LABELLED, LABEL_TIME),
        column(LABELLED, time),
    ]
    folded = dialect.sort_array(f"FLATTEN({dialect.collect_list(newest)})", spec.ascending)
    collected = clauses(
        f"SELECT {', '.join([*grouped, printer.named(folded, spec.output_name)])}",
        f"FROM {printer.relation(labelled, LABELLED, quoted=True)}",
        f"CROSS JOIN {printer.roles()}",
        f"INNER JOIN {printer.relation(blocks, BLOCKS, quoted=True)} ON {of_block}",
        f"GROUP BY {', '.join(grouped)}",
    )
    return _from_start(ctx, node, printer.relation(collected, alias, quoted=True))


def per_label_aggregate(ctx: Context, node: ResolvedNode, join: ResolvedJoin) -> str:
    """The aggregates of the events up to each label, for an aggregate without
    window or time-to-live, under the node's alias. A label reads the running
    aggregates of the timeline at its own row; the sources of a label row are
    NULL, so it adds nothing."""
    printer = _Printer(ctx)
    dialect, quote = printer.dialect, printer.quote
    spec, alias = node.aggregate, node.alias
    time = node.event_time.name
    so_far = _so_far(printer, node)
    entity = [quote(key) for key in node.entity_key]

    running = [
        *entity,
        quote(time),
        quote(MARKER),
        printer.named(_events_so_far(printer, so_far), SEQUENCE),
        printer.named(_latest_so_far(printer, node, so_far), LATEST),
    ]
    select = [*entity, printer.named(quote(time), LABEL_TIME), printer.named(quote(LATEST), time)]
    # A source has a positional name in the timeline: it can be a key or the
    # event time of its table.
    source_names: dict[str, str] = {}
    sources: list[str] = []
    for output in spec.outputs:
        if output.key == "*":
            call = _events_so_far(printer, so_far)
        else:
            # The greatest and the least of an event are folded with MAX.
            extremum = len(output.columns) > 1
            source = f"{output.function} {output.key}" if extremum else output.key
            if source not in source_names:
                source_names[source] = f"{VALUE}{len(sources)}"
                value = _source_value(ctx, output)
                sources.append(printer.named(value, source_names[source]))
            function = "MAX" if extremum else output.function.upper()
            call = f"{function}({quote(source_names[source])}) {so_far}"
        name = f"{OUTPUT}{len(select)}"
        running.append(printer.named(pushdown.cast_output(dialect, call, output), name))
        select.append(printer.named(quote(name), output.name))
    windowed = clauses(
        f"SELECT {', '.join(running)}",
        f"FROM {_timeline_of_labels(printer, node, join, sources)}",
    )
    aggregated = clauses(
        f"SELECT {', '.join(select)}",
        f"FROM {printer.relation(windowed, WINDOWED)}",
        f"WHERE {quote(MARKER)} = 1 AND {quote(SEQUENCE)} > 0",
    )
    return _from_start(ctx, node, printer.relation(aggregated, alias, quoted=True))


def _source_value(ctx: Context, output: AggregateOutput) -> str:
    """What an aggregate reads of one event: its column, or the greatest or
    least of several."""
    columns = [ctx.column(column) for column in output.columns]
    if len(columns) > 1:
        return pushdown.row_extremum(output.function, columns)
    return columns[0]


def windowed_timeline(
    ctx: Context,
    join: ResolvedJoin,
    payload: Sequence[tuple[str, str]],
    spine_filter: str | None,
    distinct_keys: Sequence[str] | None = None,
) -> str:
    """The statement of a WITH query for an aggregate with a window or a
    time-to-live: one row per row of the root with the aggregates of the
    window that ends at its event time.

    Every root row becomes a marker row in the timeline of its entity's
    events, and a probe row at the lower bound of its window. With buckets as
    wide as the window, the window always spans two adjacent buckets: its
    value merges the cumulative segment read backward at the probe with the
    one read forward at the marker. The two are adjacent and disjoint, so
    sums and counts add each value once and never subtract an expired one,
    which would lose small values to rounding and let one NaN poison every
    later window. Every frame is cumulative, which Spark evaluates
    incrementally where it re-aggregates a finite range frame per row.

    `payload` are the columns of the root the query gives, as (expression,
    name); they stay out of the timeline and are attached by the root row's
    number. `spine_filter` selects the rows of the root. With `distinct_keys`,
    the names of the payload to keep, the query gives one row per distinct
    value of them.
    """
    printer = _Printer(ctx)
    dialect, quote, column = printer.dialect, printer.quote, printer.column
    named, relation = printer.named, printer.relation
    query, root, node = ctx.query, ctx.query.root, join.right
    spec, right = node.aggregate, node.alias
    width = aggregate_reach_micros(node)
    inner = join.type == INNER
    keys = range(len(join.on))
    time = node.event_time.name

    key_features = [
        feature
        for feature in query.features
        if feature.node_id == node.id and feature.kind == COLUMN
    ]
    time_fold = any(feature.source == time for feature in key_features)
    key_fold = any(feature.source != time for feature in key_features)

    # Every output reads count and sum columns of its source, or the column of
    # an extremum. Their names are positional, so no name of a feature can be
    # one of them.
    counts: dict[str, int] = {}
    sums: dict[str, int] = {}
    extrema: list[AggregateOutput] = []
    for output in spec.outputs:
        if output.function == "count":
            counts.setdefault(output.key, len(counts))
        elif output.function in ("sum", "avg"):
            sums.setdefault(output.key, len(sums))
            counts.setdefault(output.key, len(counts))
        else:
            extrema.append(output)
    if inner or key_fold:
        # The inner join and the folded keys read the count of all rows in the window.
        counts.setdefault("*", len(counts))
    operands = {output.key: output.columns for output in spec.outputs}

    source_ordinal = printer.micros(node)
    marker_ordinal = _case(f"{quote(ROLE)} = 1", quote(ORDINAL), f"{quote(ORDINAL)} - {width}")
    source = [
        *(named(ctx.column(join.on[at].right), f"{ENTITY}{at}") for at in keys),
        named(source_ordinal, ORDINAL),
        named("0", MARKER),
        named("NULL", SEQUENCE),
        named(_bucket(printer, source_ordinal, width), BUCKET),
    ]
    marker = [
        *(quote(f"{ENTITY}{at}") for at in keys),
        named(marker_ordinal, ORDINAL),
        named(quote(ROLE), MARKER),
        quote(SEQUENCE),
        named(_bucket(printer, marker_ordinal, width), BUCKET),
    ]

    def both(value: str, name: str) -> None:
        source.append(named(value, name))
        marker.append(named("NULL", name))

    if time_fold:
        both(source_ordinal, SOURCE_ORDINAL)
        both(column(right, time), SOURCE_TIME)
    for at, output in enumerate(extrema):
        both(_source_value(ctx, output), f"{VALUE}{at}")
    for key, at in counts.items():
        indicator = "1" if key == "*" else _case(f"{ctx.column(operands[key][0])} IS NOT NULL", "1")
        both(indicator, f"{COUNT_VALUE}{at}")
    for key, at in sums.items():
        both(ctx.column(operands[key][0]), f"{SUM_VALUE}{at}")

    # The scan of the root that the markers and the attached payload share:
    # entity key, ordinal, the number of the row in its entity, which tells
    # root rows of one time apart, and the payload.
    spine_ordinal = printer.micros(root)
    spine_keys = [ctx.column(join.on[at].left) for at in keys]
    numbered = f"PARTITION BY {', '.join(spine_keys)} ORDER BY {spine_ordinal}"
    spine = clauses(
        "SELECT "
        + ", ".join(
            [
                *(named(spine_keys[at], f"{ENTITY}{at}") for at in keys),
                named(spine_ordinal, ORDINAL),
                named(f"ROW_NUMBER() OVER ({numbered})", SEQUENCE),
                *(
                    named(expression, f"{PAYLOAD}{at}")
                    for at, (expression, _) in enumerate(payload)
                ),
            ]
        ),
        f"FROM {ctx.table(root)}",
        _where(spine_filter),
    )
    markers = clauses(
        f"SELECT {', '.join(marker)}",
        f"FROM {relation(spine, SPINE)}",
        f"CROSS JOIN {printer.roles()}",
    )

    # The events that can count for some root row of their entity.
    bounds = clauses(
        "SELECT "
        + ", ".join(
            [
                *(named(spine_keys[at], f"{BOUNDS_ENTITY}{at}") for at in keys),
                named(f"MIN({spine_ordinal}) - {width}", BOUNDS_LOW),
                named(f"MAX({spine_ordinal})", BOUNDS_HIGH),
            ]
        ),
        f"FROM {ctx.table(root)}",
        _where(spine_filter),
        f"GROUP BY {', '.join(spine_keys)}",
    )
    of_entity = " AND ".join(
        f"{ctx.column(join.on[at].right)} = {quote(f'{BOUNDS_ENTITY}{at}')}" for at in keys
    )
    events = clauses(
        f"SELECT {', '.join(source)}",
        f"FROM {ctx.table(node)}",
        f"INNER JOIN {relation(bounds, BOUNDS)} ON {of_entity}",
        _where(
            _inside_filter(ctx, node, 0, filters.UNDER_AND),
            f"{source_ordinal} >= {quote(BOUNDS_LOW)}",
            f"{source_ordinal} <= {quote(BOUNDS_HIGH)}",
        ),
    )
    timeline = relation(clauses(events, "UNION ALL", markers), TIMELINE)

    entity = [quote(f"{ENTITY}{at}") for at in keys]
    partition = ", ".join(entity)
    so_far = f"OVER (PARTITION BY {partition} ORDER BY {quote(ORDINAL)} {_CUMULATIVE})"
    in_bucket = f"PARTITION BY {', '.join([*entity, quote(BUCKET)])} ORDER BY {quote(ORDINAL)}"
    forward = f"OVER ({in_bucket} {_CUMULATIVE})"
    backward = f"OVER ({in_bucket} DESC {_CUMULATIVE})"

    windowed = [*entity, quote(MARKER), quote(SEQUENCE)]
    if time_fold:
        windowed.append(quote(ORDINAL))
        windowed.append(named(f"MAX({quote(SOURCE_ORDINAL)}) {so_far}", ORDINAL_SO_FAR))
        windowed.append(named(f"MAX({quote(SOURCE_TIME)}) {so_far}", TIME_SO_FAR))
    for value, ahead, behind, indexes in (
        (COUNT_VALUE, COUNT_FORWARD, COUNT_BACKWARD, counts.values()),
        (SUM_VALUE, SUM_FORWARD, SUM_BACKWARD, sums.values()),
    ):
        for at in indexes:
            windowed.append(named(f"SUM({quote(f'{value}{at}')}) {forward}", f"{ahead}{at}"))
            windowed.append(named(f"SUM({quote(f'{value}{at}')}) {backward}", f"{behind}{at}"))
    for at, output in enumerate(extrema):
        fold = "MIN" if output.function == "min" else "MAX"
        windowed.append(named(f"{fold}({quote(f'{VALUE}{at}')}) {forward}", f"{FORWARD}{at}"))
        windowed.append(named(f"{fold}({quote(f'{VALUE}{at}')}) {backward}", f"{BACKWARD}{at}"))

    def at_row(role: int, name: str) -> str:
        """The value of a cumulative column at the marker (1) or the probe (2)
        of a root row; there is one of each in its group."""
        return f"MAX({_case(f'{quote(MARKER)} = {role}', quote(name))})"

    def merged(ahead: str, behind: str, at: int) -> str:
        """The sum over the window: the probe's backward segment plus the
        marker's forward segment."""
        return (
            f"COALESCE({at_row(2, f'{behind}{at}')}, 0) + COALESCE({at_row(1, f'{ahead}{at}')}, 0)"
        )

    # One row per root row: its marker and its probe, grouped by its number.
    aggregated = [*entity, quote(SEQUENCE)]
    extremum = 0
    for at, output in enumerate(spec.outputs):
        if output.function == "count":
            value = dialect.cast(
                merged(COUNT_FORWARD, COUNT_BACKWARD, counts[output.key]), "bigint"
            )
        elif output.function in ("sum", "avg"):
            count = merged(COUNT_FORWARD, COUNT_BACKWARD, counts[output.key])
            raw = merged(SUM_FORWARD, SUM_BACKWARD, sums[output.key])
            if output.function == "avg":
                raw = f"({raw}) / ({count})"
            if output.type:
                raw = dialect.cast(raw, output.type)
            # The merged sum of an empty window is 0 and not NULL; the count of
            # its values that are not NULL says which it is.
            value = _case(f"{count} > 0", raw)
        else:
            marker_row = f"{quote(MARKER)} = 1 THEN {quote(f'{FORWARD}{extremum}')}"
            probe_row = f"{quote(MARKER)} = 2 THEN {quote(f'{BACKWARD}{extremum}')}"
            fold = "MIN" if output.function == "min" else "MAX"
            value = f"{fold}(CASE WHEN {marker_row} WHEN {probe_row} ELSE NULL END)"
            extremum += 1
        aggregated.append(named(value, f"{OUTPUT}{at}"))
    for at, feature in enumerate(key_features):
        if feature.source == time:
            # The newest event time at or before the marker, if it is in the window.
            in_window = (
                f"{quote(MARKER)} = 1 AND {quote(ORDINAL_SO_FAR)} >= {quote(ORDINAL)} - {width}"
            )
            value = f"MAX({_case(in_window, quote(TIME_SO_FAR))})"
        else:
            position = [key.right.name for key in join.on].index(feature.source)
            any_row = merged(COUNT_FORWARD, COUNT_BACKWARD, counts["*"])
            value = _case(f"{any_row} > 0", quote(f"{ENTITY}{position}"))
        aggregated.append(named(value, f"{FOLD}{at}"))
    cumulative = clauses(f"SELECT {', '.join(windowed)}", f"FROM {timeline}")
    grouped = clauses(
        f"SELECT {', '.join(aggregated)}",
        f"FROM {relation(cumulative, WINDOWED)}",
        f"WHERE {quote(MARKER)} >= 1",
        f"GROUP BY {', '.join([*entity, quote(SEQUENCE)])}",
        f"HAVING {merged(COUNT_FORWARD, COUNT_BACKWARD, counts['*'])} > 0" if inner else None,
    )

    attach = [f"{column(AGGREGATED, SEQUENCE)} = {column(SPINE, SEQUENCE)}"]
    for at in keys:
        mine, theirs = column(AGGREGATED, f"{ENTITY}{at}"), column(SPINE, f"{ENTITY}{at}")
        attach.append(f"({mine} = {theirs} OR {mine} IS NULL AND {theirs} IS NULL)")
    outer = [
        named(column(SPINE, f"{PAYLOAD}{at}"), name)
        for at, (_, name) in enumerate(payload)
        if distinct_keys is None or name in distinct_keys
    ]
    prefix = node.prefix or ""
    outer.extend(
        named(column(AGGREGATED, f"{OUTPUT}{at}"), prefix + output.name)
        for at, output in enumerate(spec.outputs)
    )
    outer.extend(
        named(column(AGGREGATED, f"{FOLD}{at}"), feature.name)
        for at, feature in enumerate(key_features)
    )
    return clauses(
        f"SELECT {'DISTINCT ' if distinct_keys is not None else ''}{', '.join(outer)}",
        f"FROM {relation(grouped, AGGREGATED)}",
        f"INNER JOIN {relation(spine, SPINE)} ON {' AND '.join(attach)}",
    )
