# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""The relation an offline statement reads for a table of the query.

A table lakeSync copies in mirror mode holds the rows RonDB holds and is read
as it is. A table copied in append mode holds one row per change, followed by
the columns lakeSync adds; of it the statement reads the newest row of each
primary key by `_gci, _seq`, without the keys whose newest change is a delete,
and only the source columns the query needs. That is the table as RonDB holds
it. Everywhere the Hopsworks backend names a feature group's table, the
generators print this relation.

The relation of an append-mode table is computed where it is read: a statement
that reads a table twice, as the rank form of a point-in-time join reads its
root, computes it twice.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Any

from hops import errors
from hops.sql.dialect import Dialect, free_name
from hops.sql.model import COLUMN, ColumnRef, ResolvedNode, ResolvedQuery, columns_read
from hops.sql.naming import MIRROR, Naming

if TYPE_CHECKING:
    from hops.table import Table

# The columns lakeSync adds to an append-mode table, after the source columns.
OPERATION = "_op"
CHECKPOINT = "_gci"
SEQUENCE = "_seq"
LAKESYNC_COLUMNS = (OPERATION, CHECKPOINT, SEQUENCE, "_capture_ts", "_ingestion_ts", "_batch_id")
# `_op` of a row that records a delete; it holds the row as it was before.
DELETE = "D"

_RANK = "hopsworks_source_rank"
_RANKED = "hopsworks_source"


def check_text_key(table: Table, column: str) -> None:
    """Raises `hops.errors.QueryError` for a string column that RonDB compares
    by a collation in which two different strings can be equal, as `a` and `A`
    or `a` and `a `. The engines compare strings by their characters and would
    take one entity for two. A column declared without a collation is taken to
    hold no two such strings."""
    kind = table.schema.column(column).type
    collation = kind.collation.lower()
    if kind.kind not in ("string", "text") or not collation or collation.endswith("_0900_bin"):
        return
    raise errors.QueryError(
        f"column {column} of table {table.database}.{table.name} is a key of an offline read "
        f"and has the collation {kind.collation}, in which RonDB takes different strings for "
        "equal where the offline engines do not. Give the column a _0900_bin collation, or, "
        "when it holds no two strings that differ only so, declare the table with a schema "
        "that names no collation"
    )


def source_relation(
    table: Table, columns: Collection[str], dialect: Dialect, naming: Naming
) -> str:
    """What `table` is read from, without an alias: its name for a mirror-mode
    table, a parenthesised query that gives `columns` for an append-mode table,
    for a table read at a snapshot and for one that has no snapshot.

    Raises `hops.errors.QueryError` for a ring buffer table, whose offline copy
    keeps the rows the ring has overwritten, for a table the naming does not
    know, and for an append-mode table with a key `check_text_key` refuses.
    """
    if table.schema.ring is not None:
        raise errors.QueryError(
            f"table {table.database}.{table.name} is a ring buffer, which is not read offline"
        )
    relation = naming.relation(table)
    name = dialect.column(*relation.parts)
    wanted = set(columns)
    names = [column for column in table.schema.column_names if column in wanted]
    select = ", ".join(dialect.quote(column) for column in names or table.primary_key)
    if relation.empty:
        return f"(SELECT {select}\nFROM {name}\nWHERE 1 = 0)"
    if relation.snapshot is not None:
        name = dialect.at_snapshot(name, relation.snapshot)
        if relation.mode == MIRROR:
            # A query of its own: DuckDB refuses the alias the caller adds
            # when it follows AT.
            return f"(SELECT {select}\nFROM {name})"
    if relation.mode == MIRROR:
        return name
    for key in table.primary_key:
        check_text_key(table, key)
    keys = ", ".join(dialect.quote(key) for key in table.primary_key)
    operation = dialect.quote(OPERATION)
    newest = (
        f"ROW_NUMBER() OVER (PARTITION BY {keys} "
        f"ORDER BY {dialect.quote(CHECKPOINT)} DESC, {dialect.quote(SEQUENCE)} DESC)"
    )
    # The delete is tested on the newest row, after the rows are ranked: in a
    # WHERE before the ranking it would bring back the row a delete removed.
    alive = f"{operation} <> {dialect.literal(DELETE, 'string')}"
    if dialect.qualify:
        return f"(SELECT {select}\nFROM {name}\nQUALIFY {newest} = 1 AND {alive})"
    # Without QUALIFY the rank is a column of a subquery. Both forms plan as one
    # window over the table in DuckDB 2.0; QUALIFY is the shorter statement.
    rank = free_name(_RANK, table.schema.column_names)
    ranked = f"(SELECT {select}, {operation}, {dialect.alias(newest, rank)}\nFROM {name})"
    return f"(SELECT {select}\nFROM {dialect.alias(ranked, _RANKED)}\nWHERE {rank} = 1 AND {alive})"


def node_columns(
    query: ResolvedQuery, extra: Mapping[int, Collection[str]] | None = None
) -> dict[int, tuple[str, ...]]:
    """The columns a statement of `query` reads of each node's table, by node
    id, in table order: the features of the query, join keys, filtered
    columns, what a collect or an aggregate folds, and the event times of a
    point-in-time query. `extra` adds columns a generator reads on top of
    these."""
    read: dict[int, set[str]] = {node.id: set() for node in query.nodes}
    for node in query.nodes:
        own = read[node.id]
        for column in columns_read(node.filter):
            read[column.node_id].add(column.name)
        for join in node.joins:
            for key in join.on:
                read[key.left.node_id].add(key.left.name)
                read[key.right.node_id].add(key.right.name)
        if node.is_history:
            own.update(node.entity_key)
            own.update(node.folded_columns)
            if node.table.schema.ttl_seconds is not None and node.table.schema.ttl_column:
                own.add(node.table.schema.ttl_column)
        if query.point_in_time and node.event_time is not None:
            own.add(node.event_time.name)
    for feature in query.features:
        if feature.kind == COLUMN:
            read[feature.node_id].add(feature.source)
    for node_id, names in (extra or {}).items():
        read[node_id].update(names)
    return {
        node.id: tuple(name for name in node.table.schema.column_names if name in read[node.id])
        for node in query.nodes
    }


@dataclass(frozen=True)
class Context:
    """What the generators of one statement share. `columns` is what
    `node_columns` gave. `now` is the instant the window of an aggregate is
    counted back from, without time zone in UTC; a statement with such a window
    needs it. `history_start` is the event time from which the rows of a
    collected or aggregated root of a point-in-time query are read, as a
    value of that column; earlier rows still count in the windows of the rows
    that are read."""

    query: ResolvedQuery
    dialect: Dialect
    naming: Naming
    columns: Mapping[int, tuple[str, ...]] = field(default_factory=dict)
    now: datetime | None = None
    history_start: Any = None

    @classmethod
    def of(
        cls,
        query: ResolvedQuery,
        dialect: Dialect,
        naming: Naming,
        *,
        now: datetime | None = None,
        extra_columns: Mapping[int, Collection[str]] | None = None,
        history_start: Any = None,
    ) -> Context:
        columns = node_columns(query, extra_columns)
        return cls(query, dialect, naming, columns, now, history_start)

    def alias(self, node: ResolvedNode) -> str:
        return self.dialect.quote(node.alias)

    def column(self, column: ColumnRef) -> str:
        """`alias.column` of the node the column belongs to."""
        return self.dialect.column(self.query.node(column.node_id).alias, column.name)

    def relation(self, node: ResolvedNode) -> str:
        """The relation of the node's table, without alias."""
        return source_relation(node.table, self.columns.get(node.id, ()), self.dialect, self.naming)

    def table(self, node: ResolvedNode) -> str:
        """The relation of the node's table under the node's alias."""
        return self.dialect.alias(self.relation(node), self.alias(node))
