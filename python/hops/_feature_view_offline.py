# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""The part of `FeatureView` that reads the offline tables: batch data and
training data."""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from hops.sql.dialect import Dialect
from hops.sql.naming import HopsworksNaming
from hops.sql.offline import generate

if TYPE_CHECKING:
    import pyarrow as pa

    from hops.offline import Offline
    from hops.sql.model import ResolvedFeature, ResolvedQuery
    from hops.transformation import Transformations

RETURN_TYPES = ("pandas", "polars", "arrow")


class FeatureViewOffline:
    """Mixed into `FeatureView`, which provides `resolved`, `vector_features`
    and `labels`.

    Every read takes the offline tables as `offline`, an object of
    `hops.offline`, and bounds the rows of the view's root table by event
    time: from `start_time` on, before `end_time`. A view whose tables declare
    event times joins them as of the root row's time.

    The transformation functions of the view are applied to what a read
    returns. With `transformed=False` the model-dependent functions do not
    run, and the data holds the features with the on-demand features. An
    input of a function is a column of the data, so the parameter of a
    request that an on-demand function reads has to be a feature of the view,
    as a training helper column is: helper columns that a function reads are
    read for it and are not returned. A function whose input the data does
    not hold raises `hops.transformation.TransformationError`.
    `transformation_context` is passed to the functions that have a `context`
    parameter.
    """

    if TYPE_CHECKING:
        resolved: ResolvedQuery
        vector_features: tuple[ResolvedFeature, ...]
        labels: tuple[str, ...]
        _transformations: Transformations

    def get_batch_query(
        self,
        dialect: str | Dialect = "duckdb",
        start_time: Any = None,
        end_time: Any = None,
        offline: Offline | None = None,
    ) -> str:
        """The statement that reads the feature vectors of the view, for
        DuckDB or Spark: the one `get_batch_data` runs. It selects the features
        of a vector and the helper columns that the transformation functions
        read; the functions are applied to its rows afterwards. With `offline`
        it reads that object's relations as they are now; without, each table
        under its RonDB database and name. A window of an aggregate is counted
        back from the time of the call, so the statement is for running now."""
        tables = {
            (node.table.database, node.table.name): node.table for node in self.resolved.nodes
        }
        naming = HopsworksNaming() if offline is None else offline.naming(tables.values())
        return generate(
            self.resolved,
            dialect,
            naming,
            start_time=start_time,
            end_time=end_time,
            features=self._read_names(labels=False, transformed=True),
        )

    def get_batch_data(
        self,
        start_time: Any = None,
        end_time: Any = None,
        *,
        offline: Offline,
        return_type: str = "pandas",
        transformed: bool = True,
        transformation_context: Mapping[str, Any] | None = None,
    ) -> Any:
        """The feature vectors of the view, without labels and helper columns:
        the columns a feature vector read online has. A model-dependent
        function that reads a label does not run."""
        _check_return_type(return_type)
        names = self._read_names(labels=False, transformed=transformed)
        table = self._read_offline(offline, names, start_time, end_time)
        table = self._transformed_table(table, transformed, transformation_context)
        return _convert(table, return_type)

    def training_data(
        self,
        start_time: Any = None,
        end_time: Any = None,
        *,
        offline: Offline,
        return_type: str = "pandas",
        transformed: bool = True,
        transformation_context: Mapping[str, Any] | None = None,
    ) -> tuple[Any, Any]:
        """Features and labels of the same rows, as two tables. The labels are
        None for a view without labels. What a model-dependent function
        computes from a label is a label.

        When a function reads statistics and the view has none yet, they are
        fitted on the rows read here."""
        _check_return_type(return_type)
        table = self._read_training(offline, start_time, end_time, transformed)
        self._fit_once(table, transformed, transformation_context)
        return self._features_and_labels(table, return_type, transformed, transformation_context)

    def train_test_split(
        self,
        test_size: float,
        *,
        offline: Offline,
        seed: int | None = None,
        start_time: Any = None,
        end_time: Any = None,
        return_type: str = "pandas",
        transformed: bool = True,
        transformation_context: Mapping[str, Any] | None = None,
    ) -> tuple[Any, Any, Any, Any]:
        """Training data in two random parts: `X_train, X_test, y_train,
        y_test`. `test_size` is the share of the rows in the test part,
        between 0 and 1, rounded to whole rows. The rows are read into memory
        and shuffled there; with a `seed` the same rows give the same parts.

        When a function reads statistics and the view has none yet, they are
        fitted on the training part, before any function is applied, and kept
        for every later read: `FeatureView.statistics`."""
        _check_return_type(return_type)
        table = self._read_training(offline, start_time, end_time, transformed)
        train, test = _split(table, [test_size], seed)
        self._fit_once(train, transformed, transformation_context)
        options = (return_type, transformed, transformation_context)
        x_train, y_train = self._features_and_labels(train, *options)
        x_test, y_test = self._features_and_labels(test, *options)
        return x_train, x_test, y_train, y_test

    def train_validation_test_split(
        self,
        validation_size: float,
        test_size: float,
        *,
        offline: Offline,
        seed: int | None = None,
        start_time: Any = None,
        end_time: Any = None,
        return_type: str = "pandas",
        transformed: bool = True,
        transformation_context: Mapping[str, Any] | None = None,
    ) -> tuple[Any, Any, Any, Any, Any, Any]:
        """Training data in three random parts: `X_train, X_val, X_test,
        y_train, y_val, y_test`. See `train_test_split`."""
        _check_return_type(return_type)
        table = self._read_training(offline, start_time, end_time, transformed)
        train, validation, test = _split(table, [validation_size, test_size], seed)
        self._fit_once(train, transformed, transformation_context)
        options = (return_type, transformed, transformation_context)
        x_train, y_train = self._features_and_labels(train, *options)
        x_val, y_val = self._features_and_labels(validation, *options)
        x_test, y_test = self._features_and_labels(test, *options)
        return x_train, x_val, x_test, y_train, y_val, y_test

    @property
    def training_snapshots(self) -> dict[tuple[str, str], int | None]:
        """The Iceberg snapshot of each table at the last read of training
        data, by (database, table) of RonDB; empty before the first."""
        return dict(getattr(self, "_training_snapshots", {}))

    def _transform_table(
        self,
        table: pa.Table,
        online: bool = False,
        *,
        transformed: bool = True,
        transformation_context: Mapping[str, Any] | None = None,
    ) -> pa.Table:
        """Where transformation functions apply: every table a read returns
        passes through here after it is read and split, before it is divided
        into features and labels and converted. The parts of a split pass in
        the order train, validation, test. The table holds the features of a
        vector, the labels for training data, and the helper columns the
        functions read; what is returned holds no helper columns.

        A view without functions calls this with the table alone."""
        return self._transformations.apply_table(
            table, context=transformation_context, transform=transformed, online=online
        )

    def _transformed_table(
        self, table: pa.Table, transformed: bool, context: Mapping[str, Any] | None
    ) -> pa.Table:
        if not len(self._transformations):
            return self._transform_table(table)
        return self._transform_table(table, transformed=transformed, transformation_context=context)

    def _fit_once(
        self, train: pa.Table, transformed: bool, context: Mapping[str, Any] | None
    ) -> None:
        functions = self._transformations
        if transformed and functions.statistics_features and not functions.statistics:
            functions.fit(train, raw=True, context=context)

    def _read_names(self, labels: bool, transformed: bool) -> list[str]:
        """The features an offline read asks for, in the order of the view."""
        wanted = {feature.name for feature in self.vector_features}
        wanted.update(self._transformations.inputs(online=False, transform=transformed))
        if labels:
            wanted.update(self.labels)
        return [feature.name for feature in self.resolved.features if feature.name in wanted]

    def _read_offline(
        self, offline: Offline, names: Sequence[str], start_time: Any, end_time: Any
    ) -> pa.Table:
        return offline.read(
            self.resolved,
            start_time=start_time,
            end_time=end_time,
            now=datetime.now(timezone.utc),
            features=names,
        )

    def _read_training(
        self, offline: Offline, start_time: Any, end_time: Any, transformed: bool = True
    ) -> pa.Table:
        names = self._read_names(labels=True, transformed=transformed)
        table = self._read_offline(offline, names, start_time, end_time)
        self._training_snapshots = offline.snapshots
        return table

    def _features_and_labels(
        self,
        table: pa.Table,
        return_type: str,
        transformed: bool = True,
        context: Mapping[str, Any] | None = None,
    ) -> tuple[Any, Any]:
        table = self._transformed_table(table, transformed, context)
        labels = self._transformations.label_columns(table.column_names)
        features = table.drop_columns(labels)
        if not self.labels:
            return _convert(features, return_type), None
        return _convert(features, return_type), _convert(table.select(labels), return_type)


def _check_return_type(return_type: str) -> None:
    if return_type not in RETURN_TYPES:
        raise ValueError(
            f"unknown return type {return_type!r}; expected one of {', '.join(RETURN_TYPES)}"
        )


def _convert(table: pa.Table, return_type: str) -> Any:
    if return_type == "pandas":
        return table.to_pandas()
    if return_type == "polars":
        import polars

        return polars.from_arrow(table)
    return table


def _split(table: pa.Table, sizes: Sequence[float], seed: int | None) -> list[pa.Table]:
    """`table` in random parts: the training part first, then one part per
    size, each with its share of the rows rounded to whole rows."""
    for size in sizes:
        if isinstance(size, bool) or not isinstance(size, (int, float)) or not 0 < size < 1:
            raise ValueError(f"the size of a split is a share between 0 and 1, got {size!r}")
    if sum(sizes) >= 1:
        raise ValueError("the sizes of the splits leave no rows to train on")
    rows = table.num_rows
    order = _canonical_order(table) if seed is not None else list(range(rows))
    random.Random(seed).shuffle(order)
    counts = [int(rows * size + 0.5) for size in sizes]
    parts = []
    start = rows - sum(counts)
    parts.append(table.take(order[:start]))
    for count in counts:
        parts.append(table.take(order[start : start + count]))
        start += count
    return parts


def _canonical_order(table: pa.Table) -> list[int]:
    """The rows in an order that depends on their values only: a query gives
    its rows in no defined order, and a seed has to give the same parts
    whatever order they came in. Rows that are equal in every column are
    interchangeable."""
    import pyarrow as pa
    import pyarrow.compute as pc

    columns = []
    for column in table.columns:
        if pa.types.is_nested(column.type):
            # Arrow sorts no nested values; their text orders them as well as
            # any order would.
            column = pa.array([repr(value) for value in column.to_pylist()], pa.large_string())
        columns.append(column)
    names = [f"c{at}" for at in range(len(columns))]
    keys = [(name, "ascending") for name in names]
    return pc.sort_indices(pa.table(columns, names=names), sort_keys=keys).to_pylist()
