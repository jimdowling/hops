# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""Which offline relation a table of a query is read from.

A generator asks a `Naming` for the relation of each table. `HopsworksNaming`
names it as the Hopsworks backend names a feature group, which is how the
generator is compared with the backend's statements. `PlainNaming` takes the
relations from the caller, which is how a statement that runs is made.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from hops import errors

if TYPE_CHECKING:
    from hops.table import Table

# How lakeSync copies a table: the rows RonDB holds, or one row per change
# followed by the columns `hops.sql.source` reads.
MIRROR = "mirror"
APPEND = "append"
MODES = (MIRROR, APPEND)


@dataclass(frozen=True)
class Relation:
    """`parts` are the parts of the relation's name, outermost first, such as
    catalog, namespace and table. `mode` is one of `MODES`. `snapshot` is the
    id of the Iceberg snapshot to read the table at, None for its current
    state. `empty` says the table had no snapshot when it was looked up: it
    is read as no rows, also when a first snapshot is committed before the
    statement runs."""

    parts: tuple[str, ...]
    mode: str = MIRROR
    snapshot: int | None = None
    empty: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.parts, str):
            object.__setattr__(self, "parts", (self.parts,))
        else:
            object.__setattr__(self, "parts", tuple(self.parts))
        if not self.parts:
            raise ValueError("a relation needs a name")
        if self.mode not in MODES:
            raise ValueError(f"unknown mode {self.mode!r}; expected one of {', '.join(MODES)}")


class Naming:
    """Gives the relation a table is read from."""

    def relation(self, table: Table) -> Relation:
        raise NotImplementedError


class HopsworksNaming(Naming):
    """The table under its database and name, read as it is: the form
    `` `fs`.`fg_1` `` of ConstructorController.generateCachedTableNode."""

    def relation(self, table: Table) -> Relation:
        return Relation((table.database, table.name), MIRROR)


class PlainNaming(Naming):
    """`relations` maps (database, table) of RonDB to the offline relation: a
    `Relation`, or the parts of its name for a mirror-mode table."""

    def __init__(self, relations: Mapping[tuple[str, str], Relation | Sequence[str] | str]) -> None:
        self._relations = {
            key: value if isinstance(value, Relation) else Relation(value)
            for key, value in relations.items()
        }

    def relation(self, table: Table) -> Relation:
        try:
            return self._relations[(table.database, table.name)]
        except KeyError:
            raise errors.QueryError(
                f"no offline relation is known for table {table.database}.{table.name}"
            ) from None
