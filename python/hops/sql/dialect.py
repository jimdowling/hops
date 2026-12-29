# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""What differs between DuckDB and Spark when an offline statement is printed.

Ported from the two dialects the Hopsworks backend unparses with:
StringLiteralDialects.SPARK for Spark and DuckDbSqlDialect for DuckDB. The
generators build a statement once and ask the dialect for every piece whose
spelling depends on the engine.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from hops.errors import IdentifierError
from hops.sql import literals
from hops.sql.literals import DUCKDB as DUCKDB_NAME
from hops.sql.literals import SPARK as SPARK_NAME

_BARE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

# The element of the array in `Dialect.keep_newer`.
ARRAY_ELEMENT = "hopsworks_event"


def clauses(*parts: str | None) -> str:
    """The clauses of a statement that are not None, each on its own line, as
    the backend's unparser breaks them."""
    return "\n".join(part for part in parts if part)


def bare(name: str) -> str:
    """A name the backend prints without quotes: the aliases the generator
    makes up, such as `pit_rank_hopsworks` and `right_fg0`. Raises
    `IdentifierError` for a name that is not letters, digits and underscores."""
    if not _BARE_NAME.fullmatch(name):
        raise IdentifierError(f"{name!r} cannot be printed without quotes")
    return name


def free_name(name: str, taken: Iterable[str]) -> str:
    """`name`, followed by underscores until it is none of `taken`: a name the
    generator makes up for a column beside columns of a table. Names are
    compared without case, as the engines compare them."""
    lower = {other.lower() for other in taken}
    while name.lower() in lower:
        name += "_"
    return name


@dataclass(frozen=True)
class Dialect:
    """`name` is the dialect of `hops.sql.literals` whose literals and quotes
    are printed. `alias_as` says an alias follows the keyword AS. `asof_join`
    says the engine has ASOF joins, which decides the form of a point-in-time
    join. `qualify` says a statement can filter on a window function with
    QUALIFY."""

    name: str
    alias_as: bool
    asof_join: bool
    qualify: bool = False

    @property
    def _duckdb(self) -> bool:
        return self.name == DUCKDB_NAME

    def quote(self, name: str) -> str:
        return literals.quote_identifier(name, self.name)

    def column(self, *parts: str) -> str:
        """A qualified name, each part quoted."""
        return ".".join(self.quote(part) for part in parts)

    def literal(self, value: Any, feature_type: str) -> str:
        return literals.render_literal(value, feature_type, self.name)

    def alias(self, expression: str, alias: str) -> str:
        """`expression` under `alias`, which is already quoted or bare."""
        return f"{expression} AS {alias}" if self.alias_as else f"{expression} {alias}"

    def same(self, left: str, right: str) -> str:
        """Equal, or both NULL. The operator and not `=` with `OR ... IS NULL`:
        an engine joins by hash on the one and tests the other row by row."""
        return f"{left} IS NOT DISTINCT FROM {right}" if self._duckdb else f"{left} <=> {right}"

    def like(self, expression: str, pattern: str) -> str:
        """`pattern` is a string literal. Every engine is told that a backslash
        escapes in the pattern; Spark reads a backslash in a literal as an
        escape too, so there it is written twice.
        Ported from FilterController.LIKE_ESCAPE."""
        escape = "'\\'" if self._duckdb else "'\\\\'"
        return f"{expression} LIKE {pattern} ESCAPE {escape}"

    def at_snapshot(self, relation: str, snapshot: int) -> str:
        """An Iceberg table as of one of its snapshots."""
        if self._duckdb:
            return f"{relation} AT (VERSION => {int(snapshot)})"
        return f"{relation} VERSION AS OF {int(snapshot)}"

    def limit(self, n: int) -> str:
        if isinstance(n, bool) or not isinstance(n, int) or n < 0:
            raise ValueError(f"a limit is a non-negative integer, got {n!r}")
        return f"LIMIT {n}"

    def cast(self, expression: str, feature_type: str) -> str:
        """Ported from ConstructorController.castAs: the types an aggregate
        output is declared with. Any other type is cast to BIGINT there."""
        base = literals.base_type(feature_type)
        if base == "decimal":
            precision, scale = literals.decimal_precision_scale(feature_type)
            target = f"DECIMAL({precision}, {scale})"
        elif base == "double":
            target = "DOUBLE"
        elif base == "int":
            target = "INTEGER"
        else:
            target = "BIGINT"
        return f"CAST({expression} AS {target})"

    def collect_list(self, expression: str) -> str:
        return f"LIST({expression})" if self._duckdb else f"COLLECT_LIST({expression})"

    def struct(self, fields: Sequence[tuple[str, str]]) -> str:
        """A struct of (field name, expression) pairs. Spark names a field
        after the column of its expression; DuckDB has to be told."""
        if self._duckdb:
            body = ", ".join(f"{self.quote(name)} := {expression}" for name, expression in fields)
            return f"STRUCT_PACK({body})"
        return f"STRUCT({', '.join(expression for _, expression in fields)})"

    def sort_array(self, array: str, ascending: bool) -> str:
        if self._duckdb:
            return f"LIST_SORT({array})" if ascending else f"LIST_REVERSE_SORT({array})"
        return f"SORT_ARRAY({array}, {'TRUE' if ascending else 'FALSE'})"

    def reverse(self, array: str) -> str:
        return f"LIST_REVERSE({array})" if self._duckdb else f"REVERSE({array})"

    def slice(self, array: str, start: str, length: str) -> str:
        """`length` elements of `array` from position `start`, counted from 1."""
        if self._duckdb:
            return f"LIST_SLICE({array}, {start}, {start} + {length} - 1)"
        return f"SLICE({array}, {start}, {length})"

    def empty_array(self) -> str:
        return "LIST_VALUE()" if self._duckdb else "ARRAY()"

    def unix_timestamp(self, expression: str) -> str:
        """Seconds since the epoch."""
        return f"EPOCH({expression})" if self._duckdb else f"UNIX_TIMESTAMP({expression})"

    def unix_micros(self, expression: str) -> str:
        """Microseconds since the epoch."""
        return f"EPOCH_US({expression})" if self._duckdb else f"UNIX_MICROS({expression})"

    def keep_newer(self, array: str, element_time: str, cutoff: str) -> str:
        """The elements of `array` whose `element_time`, an expression over
        `ARRAY_ELEMENT`, is after `cutoff`, in their order.
        Ported from KeepNewerFunction."""
        if self._duckdb:
            # The arrow form of a lambda is gone from DuckDB 2.
            return f"LIST_FILTER({array}, lambda {ARRAY_ELEMENT}: {element_time} > {cutoff})"
        return f"FILTER({array}, {ARRAY_ELEMENT} -> {element_time} > {cutoff})"


DUCKDB = Dialect(DUCKDB_NAME, alias_as=True, asof_join=True, qualify=True)
# Without QUALIFY: the subquery it stands for runs on every Spark version.
SPARK = Dialect(SPARK_NAME, alias_as=False, asof_join=False)

_BY_NAME = {DUCKDB_NAME: DUCKDB, SPARK_NAME: SPARK}


def dialect_of(dialect: str | Dialect) -> Dialect:
    """The dialect named `duckdb` or `spark`, or the object itself."""
    if isinstance(dialect, Dialect):
        return dialect
    try:
        return _BY_NAME[dialect]
    except (KeyError, TypeError):
        raise ValueError(
            f"unknown offline dialect {dialect!r}; expected one of {', '.join(_BY_NAME)}"
        ) from None
