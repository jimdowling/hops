# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""The part of `Table` that starts queries: features and selections."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from hops.feature import Feature
from hops.query import Query

if TYPE_CHECKING:
    from hops.filter import Filter, Logic
    from hops.schema import Column, TableSchema


class TableQuery:
    """Mixed into `Table`, which provides `schema`, `primary_key` and `event_time`.

    A column is reached as `table["amount"]`, `table.get_feature("amount")`, or
    `table.amount`. The attribute form works only for a name that is not an
    attribute of the table and does not start with an underscore: `table.name`
    is the table's name, and a column called `name` is `table["name"]`.
    """

    if TYPE_CHECKING:
        schema: TableSchema
        primary_key: tuple[str, ...]
        event_time: str | None

    def _feature(self, column: Column) -> Feature:
        return Feature(
            column.name,
            column.type.feature_type,
            table=self,
            primary=column.name in self.primary_key,
            event_time=column.name == self.event_time,
        )

    @property
    def features(self) -> list[Feature]:
        """Every column as a feature, in table order."""
        return [self._feature(column) for column in self.schema.columns]

    def get_feature(self, name: str) -> Feature | None:
        """The feature of a column, None when the table has no such column."""
        schema = self.schema
        return self._feature(schema.column(name)) if schema.has_column(name) else None

    def __getitem__(self, name: str) -> Feature:
        if not isinstance(name, str):
            raise TypeError(
                f"Expected type `str`, got `{type(name)}`. Features are accessible by name."
            )
        feature = self.get_feature(name)
        if feature is None:
            raise KeyError(name)
        return feature

    def __getattr__(self, name: str) -> Any:
        # Called only when ordinary lookup fails. Copying and unpickling probe
        # names such as __setstate__ on an instance that has no attributes
        # yet, and reading the schema to answer them would recurse without end.
        if name.startswith("_"):
            raise AttributeError(name)
        schema = self.__dict__.get("_schema")
        if schema is None or not schema.has_column(name):
            raise AttributeError(
                f"'{type(self).__name__}' object has no attribute '{name}'. If you are trying "
                "to access a feature, fall back on using the `get_feature` method."
            )
        return self._feature(schema.column(name))

    def select(self, features: Sequence[str | Feature]) -> Query:
        """A query of the given features of this table."""
        return Query(self, features)

    def select_all(
        self, include_primary_key: bool = True, include_event_time: bool = True
    ) -> Query:
        """A query of every column; optionally without the primary key columns
        or the event time."""
        left_out: list[str] = []
        if not include_primary_key:
            left_out.extend(self.primary_key)
        if not include_event_time and self.event_time is not None:
            left_out.append(self.event_time)
        return self.select_except(left_out)

    def select_except(self, features: Sequence[str | Feature] | None = None) -> Query:
        """A query of every column but the given ones."""
        left_out = {
            feature.name if isinstance(feature, Feature) else feature for feature in features or ()
        }
        return Query(self, [f for f in self.features if f.name not in left_out])

    def select_features(self) -> Query:
        """A query of every column that is neither part of the primary key nor
        the event time. Joining on the key does not need it selected."""
        return self.select_all(include_primary_key=False, include_event_time=False)

    def filter(self, f: Filter | Logic) -> Query:
        """A query of every column, with a filter."""
        return self.select_all().filter(f)
