# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""A query over tables: selected features, joins, a filter, a limit, and the
collect and aggregate that fold the rows of an entity.

A query is a description. `hops.resolve.resolve` checks it against the schemas
and turns it into the tree the SQL generators print.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from datetime import timedelta
from typing import TYPE_CHECKING, Any

from hops.errors import (
    AggregateFunctionError,
    AggregateKeyError,
    AggregateNoFunctionsError,
    AggregateWindowError,
    AggregateWithCollectError,
    AmbiguousFeatureError,
    CollectInvalidNError,
    FeatureNotFoundError,
    QueryError,
)
from hops.feature import Feature
from hops.filter import Filter, Logic
from hops.join import Join
from hops.sql.model import AGGREGATE_FUNCTIONS, NARY_AGGREGATE_FUNCTIONS

if TYPE_CHECKING:
    from hops.connection import Connection
    from hops.table import Table

FeatureLookup = dict[str, list[tuple[Feature, "str | None", "Table"]]]


def _table_key(table: Table) -> tuple[str, str]:
    return (table.database, table.name)


class Query:
    """Features selected from one table, with what is joined to them.

    Made by `Table.select` and its siblings. The methods change the query and
    return it, so calls chain: `tx.select(["amount"]).filter(tx.amount > 0)`.
    """

    ERROR_MESSAGE_FEATURE_AMBIGUOUS = (
        "Provided feature name '{}' is ambiguous and exists in more than one table. "
        "Consider prepending the prefix specified in the join."
    )
    ERROR_MESSAGE_FEATURE_NOT_FOUND = "Feature name '{}' could not be found in query."

    _AGGREGATE_FUNCTIONS = AGGREGATE_FUNCTIONS
    _AGGREGATE_NARY_FUNCTIONS = NARY_AGGREGATE_FUNCTIONS

    def __init__(self, table: Table, features: Sequence[str | Feature]) -> None:
        """`features` are columns of `table`, by name or as `Feature`. Raises
        ValueError for a feature of another table."""
        if isinstance(features, (str, Feature)):
            features = [features]
        self._table = table
        self._left_features = [self._own_feature(feature) for feature in features]
        self._joins: list[Join] = []
        self._filter: Logic | None = None
        self._limit: int | None = None
        self._collect: int | None = None
        self._collect_order_by: str | None = None
        self._collect_ascending = False
        self._aggregate: dict[str, list[str]] | None = None
        # Whole seconds.
        self._aggregate_window: int | None = None

    def _own_feature(self, feature: str | Feature) -> Feature:
        if isinstance(feature, Feature):
            if feature.table is not None and _table_key(feature.table) != _table_key(self._table):
                raise ValueError(
                    f"feature {feature.name!r} belongs to table {feature.table.name}; "
                    "select it on a query of that table and join the two"
                )
            return feature
        if not isinstance(feature, str):
            raise TypeError(f"a feature is a name or a Feature, got {feature!r}")
        # An unknown name is kept: resolving the query reports it with the table.
        return self._table.get_feature(feature) or Feature(feature, table=self._table)

    @property
    def table(self) -> Table:
        return self._table

    @property
    def left_features(self) -> list[Feature]:
        """The features selected on this query's own table."""
        return self._left_features

    @property
    def joins(self) -> list[Join]:
        return self._joins

    @property
    def features(self) -> list[Feature]:
        """Every selected feature: this table's, then those of each join in
        turn with the joins under it."""
        features = list(self._left_features)
        for join in self._joins:
            features.extend(join.query.features)
        return features

    @property
    def tables(self) -> list[Table]:
        """The tables of the query, each once, this query's first."""
        tables = {_table_key(self._table): self._table}
        for join in self._joins:
            for table in join.query.tables:
                tables.setdefault(_table_key(table), table)
        return list(tables.values())

    def join(
        self,
        sub_query: Query,
        on: Sequence[str | Feature] | None = None,
        left_on: Sequence[str | Feature] | None = None,
        right_on: Sequence[str | Feature] | None = None,
        join_type: str | None = "left",
        prefix: str | None = None,
    ) -> Query:
        """Joins `sub_query` to this query.

        `on` names columns both tables have; `left_on` and `right_on` pair
        columns of this table with columns of the joined one. Without keys the
        join is on the primary key columns the two tables share. The keys on
        the joined side have to be its primary key.

        When the outermost table and every table joined directly to it declare
        an event time, the query is point-in-time: each row gets the joined row
        that was newest at its event time. Such a join can leave the event time
        of the joined table out of the keys, and a join without keys is never
        on a column that is the event time of either table.

        `join_type` is `"left"` or `"inner"`. `prefix` starts the output names
        of the joined features; without one, a name that is already taken gets
        the prefix `<table>_`.

        A joined query can have joins of its own. Raises
        `UnsupportedJoinTypeError`, `JoinPrefixError` and `JoinKeyConflictError`
        as `Join` does, and ValueError when the join would make the query
        contain itself.
        """
        if not isinstance(sub_query, Query):
            raise TypeError(f"join() takes a Query, got {type(sub_query).__name__}")
        if sub_query._contains(self):
            raise ValueError("a query cannot be joined to itself; select from the table again")
        self._joins.append(Join(sub_query, on, left_on, right_on, join_type, prefix))
        return self

    def _contains(self, other: Query) -> bool:
        return self is other or any(join.query._contains(other) for join in self._joins)

    def filter(self, f: Filter | Logic) -> Query:
        """Keeps the rows for which `f` holds. A second call adds to the first:
        both have to hold. On a collect or an aggregate, the conditions on its
        own table apply before the rows are folded."""
        if isinstance(f, Filter):
            logic = Logic._Single(left_f=f)
        elif isinstance(f, Logic):
            logic = f
        else:
            raise TypeError(f"Expected type `Filter` or `Logic`, got `{type(f)}`")
        self._filter = logic if self._filter is None else self._filter & f
        return self

    def limit(self, n: int) -> Query:
        """At most `n` rows. Only the limit of the outermost query counts;
        resolving refuses one on a joined query."""
        if isinstance(n, bool) or not isinstance(n, int):
            raise TypeError(f"limit(n): n must be an int, got {type(n).__name__}")
        if n < 0:
            raise ValueError("limit(n): n must not be negative")
        self._limit = n
        return self

    def collect(
        self, n: int, order_by: str | Feature | None = None, ascending: bool = False
    ) -> Query:
        """Folds the most recent `n` rows of each entity into one feature.

        The entity is the table's primary key without the order column, which
        defaults to the table's event time. The selected features that are not
        key columns become the fields of one feature `<table>_collect`, an array
        of rows, newest first unless `ascending`.

        Raises TypeError for an `n` that is not an int, `CollectInvalidNError`
        for one that is not positive, and `AggregateWithCollectError` when the
        query already aggregates. The remaining rules need the schema and are
        checked when the query is resolved.
        """
        if isinstance(n, bool) or not isinstance(n, int):
            raise TypeError(f"collect(n): n must be an int, got {type(n).__name__}")
        if n <= 0:
            raise CollectInvalidNError("collect(n): n must be a positive integer")
        if self._aggregate is not None:
            raise AggregateWithCollectError(
                "collect() and aggregate() are mutually exclusive on the same query"
            )
        if isinstance(order_by, Feature):
            order_by = order_by.name
        if order_by is not None and not isinstance(order_by, str):
            raise TypeError("collect(order_by): a feature name or a Feature")
        if not isinstance(ascending, bool):
            raise TypeError("collect(ascending): a bool")
        self._collect = n
        self._collect_order_by = order_by
        self._collect_ascending = ascending
        return self

    def aggregate(
        self, aggregations: Mapping[str, Sequence[str]], window: float | timedelta | None = None
    ) -> Query:
        """Aggregates the rows of each entity, one output feature per function.

        `aggregations` maps a key to functions. A feature name takes `count`,
        `sum`, `min`, `max` and `avg` (output `<feature>_<function>`). The key
        `"*"` takes `count`, the number of rows (output `count`). Two or more
        features separated by commas take `greatest` and `least`: the largest
        or smallest value in a row, and of those the largest over the rows
        (output `<a>_<b>_greatest`).

        `window` bounds the rows to those whose event time is at most that old,
        as a timedelta or whole seconds. The entity is the primary key without
        the event time.

        Raises an `AggregateError` for a key without functions, a function its
        key does not take, a list key with fewer than two features, a window
        that is not a positive whole number of seconds, and when the query
        already collects; ValueError for no aggregation at all; TypeError for a
        window or a function of the wrong type. The remaining rules need the
        schema and are checked when the query is resolved.
        """
        if self._collect is not None:
            raise AggregateWithCollectError(
                "collect() and aggregate() are mutually exclusive on the same query"
            )
        if not aggregations:
            raise ValueError("aggregate(): at least one aggregation is required")
        merged: dict[str, list[str]] = {}
        for feature_name, functions in aggregations.items():
            if not functions:
                raise AggregateNoFunctionsError(
                    f"aggregate(): no functions given for feature '{feature_name}'"
                )
            if isinstance(functions, str) or not all(isinstance(fn, str) for fn in functions):
                raise TypeError(
                    f"aggregate(): the functions of '{feature_name}' must be a list of names"
                )
            fns = [fn.lower() for fn in functions]
            if feature_name == "*":
                if any(fn != "count" for fn in fns):
                    raise AggregateFunctionError(
                        "aggregate(): the '*' key supports only 'count' (COUNT(*))"
                    )
            elif "," in feature_name:
                parts = [part.strip() for part in feature_name.split(",")]
                if len(parts) < 2 or any(not part for part in parts):
                    raise AggregateKeyError(
                        "aggregate(): a greatest/least key must list two or more "
                        f"features, got '{feature_name}'"
                    )
                for fn in fns:
                    if fn not in self._AGGREGATE_NARY_FUNCTIONS:
                        raise AggregateFunctionError(
                            "aggregate(): multi-feature keys support only "
                            f"{', '.join(self._AGGREGATE_NARY_FUNCTIONS)}; got '{fn}'"
                        )
            else:
                for fn in fns:
                    if fn not in self._AGGREGATE_FUNCTIONS:
                        raise AggregateFunctionError(
                            f"aggregate(): unsupported function '{fn}' for feature "
                            f"'{feature_name}'; allowed: {', '.join(self._AGGREGATE_FUNCTIONS)}"
                        )
            # "a,b" and "a, b" name the same features, so their functions merge.
            # The name of one feature is kept to the letter: a column name can
            # start with a space.
            key = feature_name
            if "," in feature_name:
                key = ",".join(part.strip() for part in feature_name.split(","))
            kept = merged.setdefault(key, [])
            for fn in fns:
                if fn not in kept:
                    kept.append(fn)
        if isinstance(window, timedelta):
            window = window.total_seconds()
        if window is not None:
            if isinstance(window, bool) or not isinstance(window, (int, float)):
                raise TypeError(
                    "aggregate(): window must be seconds (int/float/timedelta), "
                    f"got {type(window).__name__}"
                )
            if window <= 0:
                raise AggregateWindowError("aggregate(): window must be positive")
            if window != int(window):
                # Truncating would change which rows the read matches.
                raise AggregateWindowError(
                    f"aggregate(): window must be a whole number of seconds, got {window}"
                )
            window = int(window)
        self._aggregate = merged
        self._aggregate_window = window
        return self

    def _build_feature_lookup(self) -> FeatureLookup:
        """Feature names to (feature, prefix of its join, table). A joined
        feature is listed under its name and, when its join has a prefix, also
        under the prefixed name."""
        lookup: FeatureLookup = {}
        for features, prefix, table, _ in self._selections():
            for feature in features:
                entry = (feature, prefix, table)
                lookup.setdefault(feature.name, []).append(entry)
                if prefix:
                    lookup.setdefault(prefix + feature.name, []).append(entry)
        return lookup

    def _selections(self) -> Iterator[tuple[list[Feature], str | None, Table, Query | Join]]:
        """The selected features of this query and of every join below it,
        each with the prefix of its join, its table, and the query (for this
        one) or the join they are of."""
        yield self._left_features, None, self._table, self
        for join in self._all_joins():
            yield join.query._left_features, join.prefix, join.query._table, join

    def _all_joins(self) -> list[Join]:
        joins = []
        for join in self._joins:
            joins.append(join)
            joins.extend(join.query._all_joins())
        return joins

    @staticmethod
    def _resolve_feature_from_lookup(
        feature_name: str, feature_lookup: FeatureLookup
    ) -> tuple[Feature, str | None, Table]:
        """The entry of `feature_name`. Of several, the one without a prefix
        wins if it is the only such one. Raises `FeatureNotFoundError` and
        `AmbiguousFeatureError`."""
        if feature_name not in feature_lookup:
            raise FeatureNotFoundError(Query.ERROR_MESSAGE_FEATURE_NOT_FOUND.format(feature_name))
        entries = feature_lookup[feature_name]
        if len(entries) == 1:
            return entries[0]
        without_prefix = [entry for entry in entries if entry[1] is None]
        if len(without_prefix) == 1:
            return without_prefix[0]
        raise AmbiguousFeatureError(Query.ERROR_MESSAGE_FEATURE_AMBIGUOUS.format(feature_name))

    def _get_feature_by_name(self, feature_name: str) -> tuple[Feature, str | None, Table]:
        return self._resolve_feature_from_lookup(feature_name, self._build_feature_lookup())

    def get_feature(self, feature_name: str) -> Feature:
        """A selected feature by its name, or by its prefixed name when its
        join has a prefix. Raises `FeatureNotFoundError`, and
        `AmbiguousFeatureError` when several tables have the name.

        The feature remembers the join it was taken from. A filter binds a
        feature by its table, which is one join only when the table occurs
        once; resolving refuses a filter that would read another occurrence
        than the one the feature was taken from."""
        feature, prefix, _ = self._get_feature_by_name(feature_name)
        for features, of_prefix, _, occurrence in self._selections():
            if of_prefix == prefix and any(feature is selected for selected in features):
                return feature._at(occurrence)
        return feature

    def __getitem__(self, name: str) -> Feature:
        if not isinstance(name, str):
            raise TypeError(
                f"Expected type `str`, got `{type(name)}`. Features are accessible by name."
            )
        return self.get_feature(name)

    def __getattr__(self, name: str) -> Any:
        # Copying and unpickling probe names with underscores before the
        # instance has its attributes; answering them from the features would
        # recurse.
        if name.startswith("_"):
            raise AttributeError(name)
        try:
            return self.get_feature(name)
        except QueryError as err:
            raise AttributeError(f"'Query' object has no attribute '{name}'.") from err

    def to_dict(self) -> dict[str, Any]:
        """A JSON document of the query, with the schema and event time of
        every table, that `from_dict` reads back. Raises TypeError for a filter
        value that has no JSON form (see `Filter.to_dict`)."""
        return {
            "table": {
                "schema": self._table.schema.to_json(),
                "eventTime": self._table.event_time,
            },
            "leftFeatures": [feature.name for feature in self._left_features],
            "joins": [join.to_dict() for join in self._joins],
            "filter": None if self._filter is None else self._filter.to_dict(),
            "limit": self._limit,
            "collect": self._collect,
            "collectOrderBy": self._collect_order_by,
            "collectAscending": self._collect_ascending,
            "aggregate": self._aggregate,
            # The outputs stand in this order in a vector, and a program that sorts the keys
            # of a JSON object must not change it.
            "aggregateOrder": None if self._aggregate is None else list(self._aggregate),
            "aggregateWindow": self._aggregate_window,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any], *, connection: Connection | None = None) -> Query:
        """Reads what `to_dict` wrote. The tables are built from the schemas in
        the document and are given `connection`; without one they can describe
        a query but not read or write rows. A table that occurs several times
        is one object. Raises ValueError when the document describes one table
        in two ways, or a filter names a table that is not part of the query."""
        tables: dict[tuple[str, str], Table] = {}
        cls._load_tables(value, tables, connection)
        return cls._from_dict(value, tables)

    @classmethod
    def _load_tables(
        cls,
        value: Mapping[str, Any],
        tables: dict[tuple[str, str], Table],
        connection: Connection | None,
    ) -> None:
        from hops.schema import TableSchema
        from hops.table import Table

        schema = TableSchema.from_json(value["table"]["schema"])
        event_time = value["table"].get("eventTime")
        key = (schema.database, schema.table)
        known = tables.get(key)
        if known is None:
            tables[key] = Table(schema, connection=connection, event_time=event_time)
        elif known.schema != schema or known.event_time != event_time:
            raise ValueError(f"the query describes table {key[0]}.{key[1]} in two ways")
        for join in value.get("joins") or ():
            cls._load_tables(join["query"], tables, connection)

    @classmethod
    def _from_dict(cls, value: Mapping[str, Any], tables: Mapping[tuple[str, str], Table]) -> Query:
        schema = value["table"]["schema"]
        query = cls(tables[(schema["database"], schema["table"])], value.get("leftFeatures") or [])
        for join in value.get("joins") or ():
            query._joins.append(Join._from_dict(join, tables))
        query._filter = Logic.from_dict(value.get("filter"), tables)
        if value.get("limit") is not None:
            query.limit(value["limit"])
        if value.get("collect") is not None:
            query.collect(
                value["collect"],
                order_by=value.get("collectOrderBy"),
                ascending=bool(value.get("collectAscending")),
            )
        if value.get("aggregate"):
            aggregate = value["aggregate"]
            # An older document has the order of the object only.
            order = value.get("aggregateOrder") or list(aggregate)
            query.aggregate(
                {key: aggregate[key] for key in order}, window=value.get("aggregateWindow")
            )
        return query

    def __repr__(self) -> str:
        names = ", ".join(feature.name for feature in self._left_features)
        joins = f", {len(self._joins)} joins" if self._joins else ""
        return f"Query({self._table.database}.{self._table.name}: {names}{joins})"
