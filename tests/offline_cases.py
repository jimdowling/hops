# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""Shared by the tests of the offline generators.

Resolved trees written by hand, the way the backend's Java tests build their
queries: a feature can be selected under a name another feature has, and a
join can be on any column, which the resolver would refuse. And tables shaped
like the ones lakeSync writes, with a reader of them in plain Python.
"""

from datetime import datetime, timedelta, timezone

import pyarrow as pa

import hops
from hops.resolve import aggregate_output_type
from hops.sql.dialect import DUCKDB, SPARK
from hops.sql.model import (
    AGGREGATE,
    COLLECT,
    COLUMN,
    AggregateOutput,
    AggregateSpec,
    AliasConvention,
    CollectSpec,
    ColumnRef,
    JoinKey,
    ResolvedFeature,
    ResolvedJoin,
    ResolvedNode,
    ResolvedQuery,
    flatten,
)
from hops.sql.naming import HopsworksNaming
from hops.sql.offline import generate

HOPSWORKS = HopsworksNaming()


def table(database, name, columns, primary_key, event_time=None):
    return hops.Table.declare(database, name, columns, primary_key, event_time=event_time)


def ref(node_id, of, name):
    """A column of table `of` as the node `node_id` reads it."""
    return ColumnRef(node_id, name, of.schema.column(name).type.feature_type)


def node(node_id, alias, of, select=(), *, parent=None, prefix=None, filter=None, joins=()):
    """A plain node that selects the columns `select` of table `of`."""
    outputs = tuple(
        ResolvedFeature(
            (prefix or "") + name,
            name,
            of.schema.column(name).type.feature_type,
            node_id,
            COLUMN,
            name in of.primary_key,
        )
        for name in select
    )
    return ResolvedNode(
        id=node_id,
        parent_id=parent,
        alias=alias,
        table=of,
        prefix=prefix,
        selected=tuple(ref(node_id, of, name) for name in select),
        outputs=outputs,
        filter=filter,
        joins=tuple(joins),
        entity_key=of.primary_key,
        event_time=None if of.event_time is None else ref(node_id, of, of.event_time),
    )


def collect(node_id, of, n, values, name, *, ascending=False):
    """The collect of the newest `n` rows of `of`, ordered by its event time,
    with the columns `values` beside it."""
    fields = tuple(ref(node_id, of, column) for column in (of.event_time, *values))
    struct = ",".join(f"{field.name}:{field.type}" for field in fields)
    return CollectSpec(n, fields[0], ascending, fields, name, f"array<struct<{struct}>>")


def aggregate(node_id, of, functions, *, window=None, untyped=()):
    """The aggregates of `functions`, a mapping of keys to function names as
    `Query.aggregate` takes it. The columns in `untyped` have no type, as a
    feature of the backend's tests can have: their sums and averages are not
    cast."""
    outputs = []
    for key, names in functions.items():
        columns = () if key == "*" else tuple(ref(node_id, of, part) for part in key.split(","))
        columns = tuple(
            ColumnRef(node_id, column.name, "") if column.name in untyped else column
            for column in columns
        )
        for function in names:
            if function == "count":
                kind = "bigint"
            elif not columns or not columns[0].type:
                kind = ""
            else:
                kind = aggregate_output_type(function, columns[0].type)
            name = "count" if key == "*" else key.replace(",", "_") + "_" + function
            outputs.append(AggregateOutput(key, function, columns, name, kind))
    return AggregateSpec(tuple(outputs), window, ref(node_id, of, of.event_time))


def history_node(
    node_id,
    alias,
    of,
    outputs,
    *,
    collect=None,
    aggregate=None,
    entity_key=None,
    parent=None,
    prefix=None,
    filter=None,
    joins=(),
):
    """A node that collects or aggregates. `outputs` names what it gives the
    result, in order: columns of `of`, the collected feature, aggregate outputs."""
    if collect is not None:
        folded = {collect.output_name: (COLLECT, collect.output_type)}
        order = collect.order_by.name
    else:
        folded = {output.name: (AGGREGATE, output.type) for output in aggregate.outputs}
        order = of.event_time
    features = []
    for name in outputs:
        if name in folded:
            kind, feature_type = folded[name]
            features.append(
                ResolvedFeature((prefix or "") + name, name, feature_type, node_id, kind)
            )
        else:
            feature_type = of.schema.column(name).type.feature_type
            features.append(
                ResolvedFeature(
                    (prefix or "") + name,
                    name,
                    feature_type,
                    node_id,
                    COLUMN,
                    name in of.primary_key,
                )
            )
    if entity_key is None:
        entity_key = tuple(name for name in of.primary_key if name != order)
    return ResolvedNode(
        id=node_id,
        parent_id=parent,
        alias=alias,
        table=of,
        prefix=prefix,
        outputs=tuple(features),
        filter=filter,
        joins=tuple(joins),
        collect=collect,
        aggregate=aggregate,
        entity_key=tuple(entity_key),
        event_time=ref(node_id, of, of.event_time),
    )


def join(kind, right, *on):
    """`on` are pairs of a column of the left node and the name of a column of `right`."""
    keys = tuple(JoinKey(left, ref(right.id, right.table, name)) for left, name in on)
    return ResolvedJoin(kind, keys, right)


def tree(root, *, features=None, limit=None, point_in_time=False, convention="ad_hoc"):
    """A resolved query over `root`. Its features are those of the nodes in
    the order of their ids, or `features`, given as (node, output name) pairs."""
    nodes = flatten(root)
    if features is None:
        listed = tuple(output for each in nodes for output in each.outputs)
    else:
        by_name = {(each.id, output.name): output for each in nodes for output in each.outputs}
        listed = tuple(by_name[(of.id, name)] for of, name in features)
    return ResolvedQuery(
        root=root,
        nodes=nodes,
        features=listed,
        limit=limit,
        point_in_time=point_in_time,
        convention=AliasConvention(convention),
    )


def spark(query, **options):
    """The Spark statement under the backend's names."""
    return generate(query, SPARK, HOPSWORKS, **options)


def duck(query, **options):
    return generate(query, DUCKDB, HOPSWORKS, **options)


def one_line(statement):
    """As most of the backend's tests compare: line breaks as spaces."""
    return statement.replace("\n", " ")


# What lakeSync adds to a row of an append-mode table.
CAPTURED = datetime(2026, 3, 1, 12, 0, tzinfo=timezone.utc)
LAKESYNC_FIELDS = [
    pa.field("_op", pa.string(), nullable=False),
    pa.field("_gci", pa.int64(), nullable=False),
    pa.field("_seq", pa.int64(), nullable=False),
    pa.field("_capture_ts", pa.timestamp("us", tz="UTC"), nullable=False),
    pa.field("_ingestion_ts", pa.timestamp("us", tz="UTC"), nullable=False),
    pa.field("_batch_id", pa.string(), nullable=False),
]


def change(op, gci, seq, **row):
    """One row of an append-mode table: the row image and what lakeSync adds."""
    return {
        **row,
        "_op": op,
        "_gci": gci,
        "_seq": seq,
        "_capture_ts": CAPTURED + timedelta(seconds=gci),
        "_ingestion_ts": CAPTURED + timedelta(seconds=gci + 1),
        "_batch_id": f"batch-{gci}",
    }


def append_table(fields, changes):
    """An Arrow table as lakeSync writes it in append mode. `fields` maps the
    source columns to Arrow types."""
    schema = pa.schema([*(pa.field(name, kind) for name, kind in fields.items()), *LAKESYNC_FIELDS])
    return pa.Table.from_pylist(changes, schema=schema)


def mirror_table(fields, rows):
    schema = pa.schema([pa.field(name, kind) for name, kind in fields.items()])
    return pa.Table.from_pylist(rows, schema=schema)


def current_rows(changes, key):
    """The rows RonDB holds after `changes`: of each key the image of the last
    change, unless that change is a delete. Without what lakeSync adds."""
    last = {}
    for row in sorted(changes, key=lambda row: (row["_gci"], row["_seq"])):
        last[tuple(row[name] for name in key)] = row
    return [
        {name: value for name, value in row.items() if not name.startswith("_")}
        for row in last.values()
        if row["_op"] != "D"
    ]


def rows_of(result):
    """The rows of an Arrow table as a sorted list of tuples, for comparing
    results whose order is not defined."""
    return sorted(
        (tuple(row.values()) for row in result.to_pylist()),
        key=lambda row: tuple((value is None, str(value)) for value in row),
    )
