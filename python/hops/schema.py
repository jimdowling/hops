# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""The schema of a RonDB table as the library sees it.

A schema comes from the REST server (`TableSchema.from_json`) or is declared in
code (`TableSchema.declare`). Both give the same objects, so everything above
this module works on either.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

# Column type kinds. Integers carry `bits` and `unsigned`; decimals `precision`
# and `scale`; strings and binaries `length`; time, datetime and timestamp the
# number of fractional second digits in `scale`.
KINDS = (
    "integer",
    "float",
    "double",
    "decimal",
    "string",
    "binary",
    "text",
    "blob",
    "date",
    "time",
    "datetime",
    "timestamp",
    "year",
    "bit",
    "boolean",
    "other",
)

_INTEGER_BITS = {
    "tinyint": 8,
    "smallint": 16,
    "mediumint": 24,
    "int": 32,
    "integer": 32,
    "bigint": 64,
}
_TYPE = re.compile(r"^\s*([a-z ]+?)\s*(?:\(\s*(\d+)\s*(?:,\s*(\d+)\s*)?\))?\s*(unsigned)?\s*$")


@dataclass(frozen=True)
class ColumnType:
    kind: str
    bits: int = 0
    unsigned: bool = False
    precision: int = 0
    scale: int = 0
    # Declared length: characters for a string, bytes for a binary.
    length: int = 0
    charset: str = ""
    collation: str = ""

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"unknown column type kind {self.kind!r}")

    @staticmethod
    def parse(text: str) -> ColumnType:
        """Reads a MySQL type as written in DDL, such as `bigint unsigned`,
        `decimal(10,2)`, `varchar(64)` or `datetime(6)`. `boolean` is accepted
        although MySQL stores it as `tinyint(1)`: a declared schema can say what
        the column means."""
        match = _TYPE.match(text.lower())
        if not match:
            raise ValueError(f"cannot read column type {text!r}")
        name, first, second, unsigned = match.groups()
        number = int(first) if first else 0
        if name in _INTEGER_BITS:
            return ColumnType("integer", bits=_INTEGER_BITS[name], unsigned=bool(unsigned))
        if unsigned and name not in ("decimal", "numeric", "float", "double"):
            raise ValueError(f"cannot read column type {text!r}")
        if name in ("decimal", "numeric"):
            return ColumnType(
                "decimal",
                precision=number or 10,
                scale=int(second) if second else 0,
                unsigned=bool(unsigned),
            )
        if name in ("char", "varchar"):
            return ColumnType("string", length=number or 1)
        if name in ("binary", "varbinary"):
            return ColumnType("binary", length=number or 1)
        if name in ("time", "datetime", "timestamp"):
            return ColumnType(name, scale=number)
        if name == "bit":
            return ColumnType("bit", length=number or 1)
        if name in ("bool", "boolean"):
            return ColumnType("boolean")
        if name in ("tinytext", "text", "mediumtext", "longtext"):
            return ColumnType("text")
        if name in ("tinyblob", "blob", "mediumblob", "longblob"):
            return ColumnType("blob")
        if name == "double precision":
            return ColumnType("double", unsigned=bool(unsigned))
        if name == "float" and first and not second:
            # The one number of FLOAT(p) is a precision in bits: MySQL makes a column of up
            # to 24 a FLOAT and one of up to 53 a DOUBLE, and has none above.
            if number > 53:
                raise ValueError(f"cannot read column type {text!r}")
            name = "float" if number <= 24 else "double"
        if name in ("float", "double", "date", "year"):
            return ColumnType(name, unsigned=bool(unsigned))
        raise ValueError(f"cannot read column type {text!r}")

    @staticmethod
    def from_json(value: Mapping[str, Any]) -> ColumnType:
        return ColumnType(
            kind=value["kind"],
            bits=int(value.get("bits", 0)),
            unsigned=bool(value.get("unsigned", False)),
            precision=int(value.get("precision", 0)),
            scale=int(value.get("scale", 0)),
            length=int(value.get("length", 0)),
            charset=value.get("charset", ""),
            collation=value.get("collation", ""),
        )

    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {"kind": self.kind}
        for name in ("bits", "unsigned", "precision", "scale", "length", "charset", "collation"):
            value = getattr(self, name)
            if value:
                out[name] = value
        return out

    @property
    def feature_type(self) -> str:
        """The type name Hopsworks uses for a feature of this column type.
        The SQL generator and the literal rules key on it."""
        if self.kind == "integer":
            if self.bits == 64 and self.unsigned:
                return "decimal(20,0)"
            if self.bits == 64 or (self.bits == 32 and self.unsigned):
                return "bigint"
            return "int"
        if self.kind == "decimal":
            return f"decimal({self.precision},{self.scale})"
        if self.kind in ("string", "text"):
            return "string"
        if self.kind in ("binary", "blob", "bit"):
            return "binary"
        if self.kind in ("datetime", "timestamp"):
            return "timestamp"
        if self.kind == "year":
            return "int"
        if self.kind in ("float", "double", "date", "boolean"):
            return self.kind
        return "string"


@dataclass(frozen=True)
class Column:
    name: str
    type: ColumnType
    nullable: bool = True


@dataclass(frozen=True)
class Index:
    name: str
    columns: tuple[str, ...]
    # An ordered index serves range scans and ORDER BY; a hash index only lookups.
    ordered: bool = True
    unique: bool = False


@dataclass(frozen=True)
class Ring:
    """A ring buffer table: at most `max_rows` rows per key, the oldest overwritten."""

    max_rows: int
    slot_column: str
    meta_column: str


@dataclass(frozen=True)
class TableSchema:
    database: str
    table: str
    columns: tuple[Column, ...]
    primary_key: tuple[str, ...]
    indexes: tuple[Index, ...] = ()
    ttl_seconds: int | None = None
    ttl_column: str | None = None
    ring: Ring | None = None
    # Identity of the definition in RonDB; None for a declared schema.
    table_id: int | None = None
    schema_version: int | None = None
    _by_name: dict[str, Column] = field(default_factory=dict, compare=False, repr=False)

    def __post_init__(self) -> None:
        by_name = {column.name: column for column in self.columns}
        if len(by_name) != len(self.columns):
            raise ValueError(f"{self.database}.{self.table}: a column name is used twice")
        for key in self.primary_key:
            if key not in by_name:
                raise ValueError(
                    f"{self.database}.{self.table}: no column {key!r} for the primary key"
                )
        if not self.primary_key:
            raise ValueError(f"{self.database}.{self.table}: a table needs a primary key")
        object.__setattr__(self, "_by_name", by_name)

    def column(self, name: str) -> Column:
        try:
            return self._by_name[name]
        except KeyError:
            raise KeyError(f"{self.database}.{self.table} has no column {name!r}") from None

    def has_column(self, name: str) -> bool:
        return name in self._by_name

    @property
    def column_names(self) -> tuple[str, ...]:
        return tuple(column.name for column in self.columns)

    def ordered_index_on(self, columns: Sequence[str]) -> Index | None:
        """The ordered index whose leading columns are `columns`, in that order."""
        wanted = tuple(columns)
        for index in self.indexes:
            if index.ordered and index.columns[: len(wanted)] == wanted:
                return index
        return None

    @staticmethod
    def declare(
        database: str,
        table: str,
        columns: Mapping[str, str | ColumnType],
        primary_key: Sequence[str],
        *,
        not_null: Sequence[str] = (),
        indexes: Sequence[Index] | None = None,
        ttl_seconds: int | None = None,
        ttl_column: str | None = None,
        ring: Ring | None = None,
    ) -> TableSchema:
        """A schema written in code. `columns` maps each column name to its type,
        as DDL text or a `ColumnType`, in table order. Primary key columns are
        not null; name the others in `not_null`. Without `indexes`, the primary
        key is taken to have an ordered index, which is what RonDB creates."""
        required = set(primary_key) | set(not_null)
        built = tuple(
            Column(
                name,
                kind if isinstance(kind, ColumnType) else ColumnType.parse(kind),
                nullable=name not in required,
            )
            for name, kind in columns.items()
        )
        key = tuple(primary_key)
        if indexes is None:
            indexes = (Index("PRIMARY", key, ordered=True, unique=True),)
        return TableSchema(
            database, table, built, key, tuple(indexes), ttl_seconds, ttl_column, ring
        )

    @staticmethod
    def from_json(value: Mapping[str, Any]) -> TableSchema:
        """Reads the reply of the REST server's schema call."""
        ttl = value.get("ttl") or {}
        ring = value.get("ring")
        return TableSchema(
            database=value["database"],
            table=value["table"],
            columns=tuple(
                Column(c["name"], ColumnType.from_json(c["type"]), bool(c.get("nullable", True)))
                for c in value["columns"]
            ),
            primary_key=tuple(value["primaryKey"]),
            indexes=tuple(
                Index(
                    i["name"],
                    tuple(i["columns"]),
                    ordered=bool(i.get("ordered", True)),
                    unique=bool(i.get("unique", False)),
                )
                for i in value.get("indexes", ())
            ),
            ttl_seconds=ttl.get("seconds"),
            ttl_column=ttl.get("column"),
            ring=Ring(ring["maxRows"], ring["slotColumn"], ring["metaColumn"]) if ring else None,
            table_id=value.get("tableId"),
            schema_version=value.get("schemaVersion"),
        )

    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "database": self.database,
            "table": self.table,
            "columns": [
                {"name": c.name, "type": c.type.to_json(), "nullable": c.nullable}
                for c in self.columns
            ],
            "primaryKey": list(self.primary_key),
            "indexes": [
                {
                    "name": i.name,
                    "columns": list(i.columns),
                    "ordered": i.ordered,
                    "unique": i.unique,
                }
                for i in self.indexes
            ],
        }
        if self.ttl_seconds is not None:
            out["ttl"] = {"seconds": self.ttl_seconds, "column": self.ttl_column}
        if self.ring is not None:
            out["ring"] = {
                "maxRows": self.ring.max_rows,
                "slotColumn": self.ring.slot_column,
                "metaColumn": self.ring.meta_column,
            }
        if self.table_id is not None:
            out["tableId"] = self.table_id
            out["schemaVersion"] = self.schema_version
        return out

    def is_before(self, current: TableSchema) -> bool:
        """Whether this schema was read from a server before the table became
        what `current` says: it was altered or created again since."""
        return (
            self.table_id is not None
            and current.table_id is not None
            and (self.table_id, self.schema_version) != (current.table_id, current.schema_version)
        )

    def check_declared(self, declared: TableSchema) -> list[str]:
        """What a declared schema says differently from this one, the server's.
        A declared schema may name fewer columns; those it names must agree in
        kind, and the primary key must be the same.

        A schema that was itself read from a server, as one kept with a saved
        feature view is, has every type in full. Of a table that was altered
        or created again since (`is_before`), each column it names must still
        have that type. One that is gone is no difference here: whether it is
        missed depends on what reads the table."""
        differences: list[str] = []
        saved = declared.is_before(self)
        if declared.primary_key != self.primary_key:
            differences.append(
                f"primary key is {list(self.primary_key)}, declared as {list(declared.primary_key)}"
            )
        for column in declared.columns:
            if not self.has_column(column.name):
                if not saved:
                    differences.append(f"no column {column.name!r}")
                continue
            actual = self.column(column.name).type
            if saved:
                if actual != column.type:
                    differences.append(
                        f"column {column.name!r} is {actual.to_json()}, saved as "
                        f"{column.type.to_json()}"
                    )
                continue
            # MySQL keeps a boolean as a one-byte integer; the declaration says what it means.
            same = actual.kind == column.type.kind or (
                column.type.kind == "boolean" and actual.kind == "integer" and actual.bits == 8
            )
            if not same:
                differences.append(
                    f"column {column.name!r} is {actual.kind}, declared as {column.type.kind}"
                )
        return differences
