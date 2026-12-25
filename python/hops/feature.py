# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""A feature: a column of a table, as queries and filters name it."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from hops.filter import Filter

if TYPE_CHECKING:
    from hops.table import Table


class Feature:
    """A column of a table.

    `type` is the Hopsworks feature type of the column, such as `bigint` or
    `decimal(10,2)`. `table` is the table the feature belongs to; a feature made
    by hand without one is matched by name against the tables of the query it is
    used in.

    Comparing a feature gives a `Filter`, never a bool: `tx.amount > 0`,
    `tx.user_id == customers.user_id`, `tx.amount == None` for IS NULL. So do
    not test features with `==` or `in`; compare their names. The value is
    checked against the column's type when the query is resolved.
    """

    def __init__(
        self,
        name: str,
        type: str | None = None,
        *,
        table: Table | None = None,
        primary: bool = False,
        event_time: bool = False,
    ) -> None:
        if not isinstance(name, str) or not name:
            raise TypeError(f"a feature name is a non-empty string, got {name!r}")
        self._name = name
        self._type = type
        self._table = table
        self._primary = bool(primary)
        self._event_time = bool(event_time)
        # The root query or the join a feature was taken from with
        # `Query.get_feature`; None for a feature of a table.
        self._occurrence: Any = None

    @property
    def name(self) -> str:
        return self._name

    @property
    def type(self) -> str | None:
        return self._type

    @property
    def table(self) -> Table | None:
        return self._table

    @property
    def primary(self) -> bool:
        """Whether the column is part of the table's primary key."""
        return self._primary

    @property
    def event_time(self) -> bool:
        """Whether the column is the table's event time."""
        return self._event_time

    def _at(self, occurrence: Any) -> Feature:
        feature = Feature(
            self._name,
            self._type,
            table=self._table,
            primary=self._primary,
            event_time=self._event_time,
        )
        feature._occurrence = occurrence
        return feature

    def __lt__(self, other: Any) -> Filter:
        return Filter(self, Filter.LT, other)

    def __le__(self, other: Any) -> Filter:
        return Filter(self, Filter.LE, other)

    def __eq__(self, other: object) -> Filter:  # type: ignore[override]
        return Filter(self, Filter.EQ, other)

    def __ne__(self, other: object) -> Filter:  # type: ignore[override]
        return Filter(self, Filter.NE, other)

    def __ge__(self, other: Any) -> Filter:
        return Filter(self, Filter.GE, other)

    def __gt__(self, other: Any) -> Filter:
        return Filter(self, Filter.GT, other)

    def isin(self, other: Any) -> Filter:
        """A filter like SQL's IN. `other` is a list of values, or one value.
        A None in the list also keeps the rows where the feature is NULL."""
        if isinstance(other, (list, tuple, set, frozenset)):
            values = list(other)
        else:
            values = [other]
        return Filter(self, Filter.IN, values)

    def like(self, other: str) -> Filter:
        """A filter like SQL's LIKE, with `%` and `_` as wildcards."""
        return Filter(self, Filter.LK, other)

    # Needed because __eq__ is overloaded: Python drops the inherited hash.
    def __hash__(self) -> int:
        return hash((self._table_key(), self._name))

    def _table_key(self) -> tuple[str, str] | None:
        if self._table is None:
            return None
        return (self._table.database, self._table.name)

    def to_dict(self) -> dict[str, Any]:
        key = self._table_key()
        return {
            "name": self._name,
            "type": self._type,
            "primary": self._primary,
            "eventTime": self._event_time,
            "table": None if key is None else {"database": key[0], "name": key[1]},
        }

    @classmethod
    def from_dict(
        cls, value: Mapping[str, Any], tables: Mapping[tuple[str, str], Table] | None = None
    ) -> Feature:
        """Reads what `to_dict` wrote. `tables` maps (database, name) to the
        table objects of the query being loaded. Raises ValueError when the
        feature names a table that is not among them."""
        table = None
        reference = value.get("table")
        if reference is not None:
            key = (reference["database"], reference["name"])
            if tables is None or key not in tables:
                raise ValueError(
                    f"feature {value['name']!r} belongs to table {key[0]}.{key[1]}, "
                    "which is not part of the query"
                )
            table = tables[key]
        return cls(
            value["name"],
            value.get("type"),
            table=table,
            primary=bool(value.get("primary", False)),
            event_time=bool(value.get("eventTime", False)),
        )

    def __repr__(self) -> str:
        key = self._table_key()
        owner = "" if key is None else f", table={key[0]}.{key[1]}"
        return f"Feature({self._name!r}, {self._type!r}{owner})"
