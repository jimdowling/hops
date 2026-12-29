# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""The part of `FeatureView` that reads the offline tables: batch data and
training data."""

from __future__ import annotations

import warnings
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

import pyarrow as pa
import pyarrow.compute as pc

from hops import errors, training_dataset, validate
from hops._table_io import nullable_integers
from hops._unsupported import refuse, reject_unknown
from hops.filter import Filter, Logic
from hops.registry import check_name
from hops.sql.dialect import Dialect
from hops.sql.model import COLUMN, ResolvedFeature
from hops.sql.naming import HopsworksNaming
from hops.sql.offline import generate, with_root_filter
from hops.training_dataset import (
    TRAIN,
    Statistics,
    TrainingDataset,
    TrainingDatasetFeature,
    three_splits,
    two_splits,
)
from hops.transformation import compute_statistics

if TYPE_CHECKING:
    from hops.connection import Connection
    from hops.offline import Offline
    from hops.resolve import FilterScope
    from hops.sql.model import ResolvedQuery
    from hops.transformation import Transformations

DATAFRAME_TYPES = ("default", "pandas", "polars", "numpy", "python", "arrow")


@dataclass(frozen=True)
class _Extras:
    """The columns a read returns besides the features and labels: `names`, in
    order, of which `added` are not features of the view. Of two columns of one
    name the second is left out with `unnamed`, and refused without."""

    names: tuple[str, ...] = ()
    added: tuple[ResolvedFeature, ...] = ()
    unnamed: bool = False


class FeatureViewOffline:
    """Mixed into `FeatureView`.

    The methods have the names, arguments and results of the feature view of
    Hopsworks. The tables are read through `offline`, an object of
    `hops.offline`; without it the one that was given to `hops.connect` is
    used. Reads bound the rows of the view's root table by event time: from
    the start on, before the end. A time is what
    `hops.training_dataset.event_time` takes. A view whose tables declare event
    times joins them as of the root row's time.

    The transformation functions of the view are applied to what a read
    returns. An input of a function is a column of the data, so the parameter
    of a request that an on-demand function reads has to be a feature of the
    view, as a training helper column is: helper columns that a function reads
    are read for it. A function whose input the data does not hold raises
    `hops.transformation.TransformationError`. `transformation_context` is
    passed to the functions that have a `context` parameter. With
    `transformed=False` the model-dependent functions do not run.

    `primary_key` adds the primary key columns of every table and `event_time`
    their event times, after the features. One that is a feature of the view
    has its name as a feature; another is named
    `<database>_<table>_<column>`. A table that is collected or aggregated has
    its entity key only.

    `dataframe_type` is `"default"` or `"pandas"`, `"polars"`, `"numpy"`,
    `"python"` for a list of lists, and `"arrow"`, which Hopsworks does not
    have.

    `read_options`, `write_options`, `coalesce` and `n_processes` tune engines
    of Hopsworks and have no effect.
    """

    if TYPE_CHECKING:
        name: str
        version: int
        connection: Connection | None
        resolved: ResolvedQuery
        labels: list[str]
        inference_helper_columns: list[str]
        training_helper_columns: list[str]
        _transformations: Transformations
        _filter_scope: FilterScope

        def _vector_names(self) -> list[str]: ...
        def _bound_functions(self, batch: bool = False) -> Transformations: ...
        def _feature_schema(self) -> list[TrainingDatasetFeature]: ...
        def _claim_training_dataset(self) -> int: ...
        def _keep_training_dataset(self, dataset: TrainingDataset) -> None: ...
        def _forget_training_dataset(self, version: int) -> None: ...
        def _training_datasets(self) -> dict[int, TrainingDataset]: ...
        def _training_dataset(self, version: int) -> TrainingDataset: ...

    _last_accessed_training_dataset: int | None = None

    # Batch data.

    def get_batch_query(
        self,
        start_time: Any = None,
        end_time: Any = None,
        extra_filter: Filter | Logic | None = None,
        lookback: Any = None,
        *,
        dialect: str | Dialect = "duckdb",
        offline: Offline | None = None,
    ) -> str:
        """The statement that reads the feature vectors of the view, for
        DuckDB or Spark: the one `get_batch_data` runs. It selects the features
        of a vector and the helper columns that the transformation functions
        read; the functions are applied to its rows afterwards. With `offline`,
        given here or to `hops.connect`, it reads that object's relations as
        they are now; without, each table under its RonDB database and name. A
        window of an aggregate is counted back from the time of the call, so
        the statement is for running now."""
        refuse("get_batch_query", lookback=lookback)
        offline = offline or self._default_offline()
        tables = {
            (node.table.database, node.table.name): node.table for node in self.resolved.nodes
        }
        naming = HopsworksNaming() if offline is None else offline.naming(tables.values())
        return generate(
            self._filtered(self.resolved, extra_filter),
            dialect,
            naming,
            start_time=training_dataset.event_time(start_time),
            end_time=training_dataset.event_time(end_time),
            features=self._read_names(labels=False, transformed=True),
        )

    def get_batch_data(
        self,
        start_time: Any = None,
        end_time: Any = None,
        read_options: Mapping[str, Any] | None = None,
        spine: Any = None,
        primary_key: bool | None = None,
        event_time: bool | None = None,
        inference_helper_columns: bool = False,
        dataframe_type: str = "default",
        transformed: bool | None = True,
        transformation_context: Mapping[str, Any] | None = None,
        logging_data: bool = False,
        extra_filter: Filter | Logic | None = None,
        lookback: Any = None,
        n_processes: int | None = None,
        spine_df: Any = None,
        *,
        offline: Offline | None = None,
        **kwargs: Any,
    ) -> Any:
        """The feature vectors of the view: the columns a feature vector read
        online has, without labels. The inference helper columns follow them
        with `inference_helper_columns`, and always with `transformed=False`,
        as in Hopsworks.

        The statistics are those of the training dataset version chosen with
        `init_batch_scoring` or `init_serving`, see there. A model-dependent
        function that reads a label does not run. `extra_filter` is applied
        with the filter of the view's query."""
        reject_unknown("get_batch_data", kwargs, ("primary_keys",))
        refuse(
            "get_batch_data",
            spine=spine,
            spine_df=spine_df,
            lookback=lookback,
            logging_data=logging_data,
        )
        _check_dataframe_type(dataframe_type)
        transformed = bool(transformed)
        helpers = self.inference_helper_columns
        extras = self._extras(
            kwargs.get("primary_keys", primary_key),
            event_time,
            helpers if inference_helper_columns or not transformed else (),
        )
        extras = replace(
            extras, names=tuple(name for name in extras.names if name not in self.labels)
        )
        functions = self._bound_functions(batch=True) if transformed else self._transformations
        names = self._read_names(labels=False, transformed=transformed)
        table = self._read_offline(
            self._offline(offline),
            names,
            extras,
            start_time=training_dataset.event_time(start_time),
            end_time=training_dataset.event_time(end_time),
            extra_filter=extra_filter,
        )
        table = self._transformed(
            table, names, functions, extras, transformed, transformation_context
        )
        return _convert(table, dataframe_type)

    # Training data in memory.

    def training_data(
        self,
        start_time: Any = None,
        end_time: Any = None,
        description: str | None = "",
        extra_filter: Filter | Logic | None = None,
        statistics_config: Any = None,
        read_options: Mapping[Any, Any] | None = None,
        spine: Any = None,
        primary_key: bool = False,
        event_time: bool = False,
        training_helper_columns: bool = False,
        dataframe_type: str | None = "default",
        transformation_context: Mapping[str, Any] | None = None,
        lookback: Any = None,
        n_processes: int | None = None,
        tags: Any = None,
        spine_df: Any = None,
        *,
        offline: Offline | None = None,
        transformed: bool = True,
        **kwargs: Any,
    ) -> tuple[Any, Any]:
        """Features and labels of the same rows, as two tables. The labels are
        None for a view without labels. What a model-dependent function
        computes from a label is a label.

        The read makes a training dataset version, whose number a
        `hops.errors.VersionWarning` tells and
        `get_last_accessed_training_dataset` returns. The statistics that the
        functions read are computed from these rows and kept with the version,
        for `init_serving(version)`. `get_training_data(version)` reads the
        same rows again."""
        reject_unknown("training_data", kwargs, ("primary_keys",))
        self._refuse_training("training_data", spine, spine_df, lookback, tags, statistics_config)
        dataset = TrainingDataset(
            name=self.name,
            description=description or "",
            event_start_time=training_dataset.event_time(start_time),
            event_end_time=training_dataset.event_time(end_time),
            extra_filter=extra_filter,
        )
        [(features, labels)] = self._new_in_memory(
            dataset,
            kwargs.get("primary_keys") or primary_key,
            event_time,
            training_helper_columns,
            dataframe_type,
            transformation_context,
            offline,
            transformed,
        )
        return features, labels

    def train_test_split(
        self,
        test_size: float | None = None,
        train_start: Any = "",
        train_end: Any = "",
        test_start: Any = "",
        test_end: Any = "",
        description: str | None = "",
        extra_filter: Filter | Logic | None = None,
        statistics_config: Any = None,
        read_options: Mapping[Any, Any] | None = None,
        spine: Any = None,
        primary_key: bool = False,
        event_time: bool = False,
        training_helper_columns: bool = False,
        dataframe_type: str | None = "default",
        transformation_context: Mapping[str, Any] | None = None,
        lookback: Any = None,
        n_processes: int | None = None,
        tags: Any = None,
        spine_df: Any = None,
        seed: int | None = None,
        *,
        offline: Offline | None = None,
        transformed: bool = True,
        **kwargs: Any,
    ) -> tuple[Any, Any, Any, Any]:
        """Training data in two parts: `X_train, X_test, y_train, y_test`.

        With `train_end` or `test_start` the parts are ranges of event time,
        and a bound that is left out is that of the other part. Otherwise
        `test_size` is the share of the rows in the test part, between 0 and
        1, rounded to whole rows. The rows, of the range from `train_start` to
        `test_end`, are then read into memory and shuffled there; with a
        `seed` the same rows give the same parts. Without one, a seed is
        chosen and recorded.

        Statistics are computed from the training part. The read makes a
        training dataset version: see `training_data`."""
        reject_unknown("train_test_split", kwargs, ("primary_keys",))
        self._refuse_training(
            "train_test_split", spine, spine_df, lookback, tags, statistics_config
        )
        dataset = TrainingDataset(
            name=self.name,
            description=description or "",
            seed=seed,
            extra_filter=extra_filter,
            **two_splits(test_size, train_start, train_end, test_start, test_end),
        )
        return self._in_order(
            self._new_in_memory(
                dataset,
                kwargs.get("primary_keys") or primary_key,
                event_time,
                training_helper_columns,
                dataframe_type,
                transformation_context,
                offline,
                transformed,
            )
        )

    def train_validation_test_split(
        self,
        validation_size: float | None = None,
        test_size: float | None = None,
        train_start: Any = "",
        train_end: Any = "",
        validation_start: Any = "",
        validation_end: Any = "",
        test_start: Any = "",
        test_end: Any = "",
        description: str | None = "",
        extra_filter: Filter | Logic | None = None,
        statistics_config: Any = None,
        read_options: Mapping[Any, Any] | None = None,
        spine: Any = None,
        primary_key: bool = False,
        event_time: bool = False,
        training_helper_columns: bool = False,
        dataframe_type: str | None = "default",
        transformation_context: Mapping[str, Any] | None = None,
        lookback: Any = None,
        n_processes: int | None = None,
        tags: Any = None,
        spine_df: Any = None,
        seed: int | None = None,
        *,
        offline: Offline | None = None,
        transformed: bool = True,
        **kwargs: Any,
    ) -> tuple[Any, Any, Any, Any, Any, Any]:
        """Training data in three parts: `X_train, X_val, X_test, y_train,
        y_val, y_test`. See `train_test_split`. Ranges of event time need a
        bound between each two parts."""
        reject_unknown("train_validation_test_split", kwargs, ("primary_keys",))
        self._refuse_training(
            "train_validation_test_split", spine, spine_df, lookback, tags, statistics_config
        )
        dataset = TrainingDataset(
            name=self.name,
            description=description or "",
            seed=seed,
            extra_filter=extra_filter,
            **three_splits(
                validation_size,
                test_size,
                train_start,
                train_end,
                validation_start,
                validation_end,
                test_start,
                test_end,
            ),
        )
        return self._in_order(
            self._new_in_memory(
                dataset,
                kwargs.get("primary_keys") or primary_key,
                event_time,
                training_helper_columns,
                dataframe_type,
                transformation_context,
                offline,
                transformed,
            )
        )

    # Training data in files.

    def create_training_data(
        self,
        start_time: Any = "",
        end_time: Any = "",
        storage_connector: Any = None,
        location: str | None = "",
        description: str | None = "",
        extra_filter: Filter | Logic | None = None,
        data_format: str | None = "parquet",
        coalesce: bool | None = False,
        seed: int | None = None,
        statistics_config: Any = None,
        write_options: Mapping[Any, Any] | None = None,
        spine: Any = None,
        transformation_context: Mapping[str, Any] | None = None,
        data_source: Any = None,
        tags: Any = None,
        lookback: Any = None,
        spine_df: Any = None,
        *,
        offline: Offline | None = None,
        **kwargs: Any,
    ) -> tuple[int, None]:
        """Reads training data as `training_data` does, writes it to files and
        returns the version. Hopsworks returns a job beside it; here the files
        are written when the call returns, and None stands in its place.

        The files go to `<location>/<view>_<view version>_<version>`, one for
        each split. `location` is a directory or a URI that
        `pyarrow.fs.FileSystem.from_uri` takes, such as
        `s3://bucket/training_data?region=eu-north-1`; without it they go to
        `training_data` in the registry of the connection. `data_format` is
        `"parquet"`, `"csv"` or `"tsv"`.

        The rows are written after transformation, with the primary keys, the
        event times and the helper columns beside the features and labels;
        `get_training_data` leaves those out unless it is asked for them."""
        reject_unknown("create_training_data", kwargs)
        self._refuse_training(
            "create_training_data", spine, spine_df, lookback, tags, statistics_config
        )
        refuse("create_training_data", storage_connector=storage_connector, data_source=data_source)
        dataset = TrainingDataset(
            name=self.name,
            description=description or "",
            event_start_time=training_dataset.event_time(start_time),
            event_end_time=training_dataset.event_time(end_time),
            seed=seed,
            extra_filter=extra_filter,
        )
        return self._new_files(dataset, location, data_format, transformation_context, offline)

    def create_train_test_split(
        self,
        test_size: float | None = None,
        train_start: Any = "",
        train_end: Any = "",
        test_start: Any = "",
        test_end: Any = "",
        storage_connector: Any = None,
        location: str | None = "",
        description: str | None = "",
        extra_filter: Filter | Logic | None = None,
        data_format: str | None = "parquet",
        coalesce: bool | None = False,
        seed: int | None = None,
        statistics_config: Any = None,
        write_options: Mapping[Any, Any] | None = None,
        spine: Any = None,
        transformation_context: Mapping[str, Any] | None = None,
        data_source: Any = None,
        tags: Any = None,
        lookback: Any = None,
        spine_df: Any = None,
        *,
        offline: Offline | None = None,
        **kwargs: Any,
    ) -> tuple[int, None]:
        """Writes the parts of `train_test_split` to files: see
        `create_training_data`."""
        reject_unknown("create_train_test_split", kwargs)
        self._refuse_training(
            "create_train_test_split", spine, spine_df, lookback, tags, statistics_config
        )
        refuse(
            "create_train_test_split", storage_connector=storage_connector, data_source=data_source
        )
        dataset = TrainingDataset(
            name=self.name,
            description=description or "",
            seed=seed,
            extra_filter=extra_filter,
            **two_splits(test_size, train_start, train_end, test_start, test_end),
        )
        return self._new_files(dataset, location, data_format, transformation_context, offline)

    def create_train_validation_test_split(
        self,
        validation_size: float | None = None,
        test_size: float | None = None,
        train_start: Any = "",
        train_end: Any = "",
        validation_start: Any = "",
        validation_end: Any = "",
        test_start: Any = "",
        test_end: Any = "",
        storage_connector: Any = None,
        location: str | None = "",
        description: str | None = "",
        extra_filter: Filter | Logic | None = None,
        data_format: str | None = "parquet",
        coalesce: bool | None = False,
        seed: int | None = None,
        statistics_config: Any = None,
        write_options: Mapping[Any, Any] | None = None,
        spine: Any = None,
        transformation_context: Mapping[str, Any] | None = None,
        data_source: Any = None,
        tags: Any = None,
        lookback: Any = None,
        spine_df: Any = None,
        *,
        offline: Offline | None = None,
        **kwargs: Any,
    ) -> tuple[int, None]:
        """Writes the parts of `train_validation_test_split` to files: see
        `create_training_data`."""
        reject_unknown("create_train_validation_test_split", kwargs)
        self._refuse_training(
            "create_train_validation_test_split",
            spine,
            spine_df,
            lookback,
            tags,
            statistics_config,
        )
        refuse(
            "create_train_validation_test_split",
            storage_connector=storage_connector,
            data_source=data_source,
        )
        dataset = TrainingDataset(
            name=self.name,
            description=description or "",
            seed=seed,
            extra_filter=extra_filter,
            **three_splits(
                validation_size,
                test_size,
                train_start,
                train_end,
                validation_start,
                validation_end,
                test_start,
                test_end,
            ),
        )
        return self._new_files(dataset, location, data_format, transformation_context, offline)

    def recreate_training_dataset(
        self,
        training_dataset_version: int,
        statistics_config: Any = None,
        write_options: Mapping[Any, Any] | None = None,
        spine: Any = None,
        spine_df: Any = None,
        transformation_context: Mapping[str, Any] | None = None,
        *,
        offline: Offline | None = None,
    ) -> None:
        """Writes the files of a version again, from the snapshots it was read
        at and with the statistics it was fitted with. For the same values the
        `transformation_context` has to be that of the first time. When the
        files before cannot be deleted afterwards, a warning names them."""
        self._refuse_training(
            "recreate_training_dataset", spine, spine_df, None, None, statistics_config
        )
        dataset = self._training_dataset(training_dataset_version)
        if dataset.location is None:
            raise ValueError(
                f"training dataset version {training_dataset_version} has no files to write "
                "again: it was read into memory"
            )
        parts, dataset = self._read_parts(
            dataset, self._offline(offline), self._stored_extras(), transformation_context
        )
        written = training_dataset.write_files(dataset, parts, again=True)
        try:
            self._keep_training_dataset(written)
        except BaseException:
            training_dataset.delete_files(written)
            raise
        self.update_last_accessed_training_dataset(dataset.version)
        try:
            training_dataset.delete_files(dataset)
        except (OSError, pa.ArrowException) as error:
            warnings.warn(
                f"training dataset version {dataset.version} is written again, and its files "
                f"before that could not all be deleted: {error}. They are not used any more: "
                f"{sorted(dataset.files.values())}",
                stacklevel=2,
            )

    # Reading a version again.

    def get_training_data(
        self,
        training_dataset_version: int,
        read_options: Mapping[str, Any] | None = None,
        primary_key: bool = False,
        event_time: bool = False,
        training_helper_columns: bool = False,
        dataframe_type: str | None = "default",
        transformation_context: Mapping[str, Any] | None = None,
        n_processes: int | None = None,
        spine_df: Any = None,
        *,
        offline: Offline | None = None,
        **kwargs: Any,
    ) -> tuple[Any, Any]:
        """The features and labels of a version made by `training_data` or
        `create_training_data`.

        A version in files is read from them. Another is read from the tables
        at the snapshots of the first read and transformed with its
        statistics; `transformation_context` is not recorded and has to be
        that of the first read. A snapshot that is not there any more raises
        `hops.errors.SnapshotError`."""
        reject_unknown("get_training_data", kwargs, ("primary_keys",))
        refuse("get_training_data", spine_df=spine_df)
        [(features, labels)] = self._get(
            training_dataset_version,
            0,
            kwargs.get("primary_keys") or primary_key,
            event_time,
            training_helper_columns,
            dataframe_type,
            transformation_context,
            offline,
        )
        return features, labels

    def get_train_test_split(
        self,
        training_dataset_version: int,
        read_options: Mapping[str, Any] | None = None,
        primary_key: bool = False,
        event_time: bool = False,
        training_helper_columns: bool = False,
        dataframe_type: str | None = "default",
        transformation_context: Mapping[str, Any] | None = None,
        n_processes: int | None = None,
        spine_df: Any = None,
        *,
        offline: Offline | None = None,
        **kwargs: Any,
    ) -> tuple[Any, Any, Any, Any]:
        """The parts of a version made by `train_test_split` or
        `create_train_test_split`: see `get_training_data`."""
        reject_unknown("get_train_test_split", kwargs, ("primary_keys",))
        refuse("get_train_test_split", spine_df=spine_df)
        return self._in_order(
            self._get(
                training_dataset_version,
                2,
                kwargs.get("primary_keys") or primary_key,
                event_time,
                training_helper_columns,
                dataframe_type,
                transformation_context,
                offline,
            )
        )

    def get_train_validation_test_split(
        self,
        training_dataset_version: int,
        read_options: Mapping[str, Any] | None = None,
        primary_key: bool = False,
        event_time: bool = False,
        training_helper_columns: bool = False,
        dataframe_type: str | None = "default",
        transformation_context: Mapping[str, Any] | None = None,
        n_processes: int | None = None,
        spine_df: Any = None,
        *,
        offline: Offline | None = None,
        **kwargs: Any,
    ) -> tuple[Any, Any, Any, Any, Any, Any]:
        """The parts of a version made by `train_validation_test_split` or
        `create_train_validation_test_split`: see `get_training_data`."""
        reject_unknown("get_train_validation_test_split", kwargs, ("primary_keys",))
        refuse("get_train_validation_test_split", spine_df=spine_df)
        return self._in_order(
            self._get(
                training_dataset_version,
                3,
                kwargs.get("primary_keys") or primary_key,
                event_time,
                training_helper_columns,
                dataframe_type,
                transformation_context,
                offline,
            )
        )

    # Versions.

    def get_training_datasets(self) -> list[TrainingDataset]:
        """Every training dataset version of the view, by number."""
        return [dataset for _, dataset in sorted(self._training_datasets().items())]

    def get_training_dataset_schema(
        self, training_dataset_version: int | None = None
    ) -> list[TrainingDatasetFeature]:
        """The features and labels of training data after transformation. The
        outputs of `one_hot_encoder` depend on the training data and need a
        version."""
        functions = self._transformations
        if training_dataset_version is not None:
            dataset = self._training_dataset(training_dataset_version)
            functions = functions.bound(dataset.statistics)
        names = [*self._vector_names(), *self.labels]
        features = functions.features(names)
        labels = set(functions.label_columns([feature.name for feature in features]))
        return [
            TrainingDatasetFeature(feature.name, feature.type, index, feature.name in labels)
            for index, feature in enumerate(features)
        ]

    def get_training_dataset_statistics(
        self,
        training_dataset_version: int,
        before_transformation: bool = False,
        feature_names: Sequence[str] | None = None,
        *,
        transformation_context: Mapping[str, Any] | None = None,
        offline: Offline | None = None,
    ) -> Statistics:
        """The statistics of a version, of its training part when it has
        splits.

        With `before_transformation` they are those the transformation
        functions were fitted with, of the features that a function reads
        statistics of. Otherwise they are those of the features and labels
        after transformation, computed by this call from the data of the
        version. For a version in memory `transformation_context` has to be
        that of its first read."""
        dataset = self._training_dataset(training_dataset_version)
        if before_transformation:
            values = {name: dict(each) for name, each in dataset.statistics.items()}
        else:
            accessed = self._last_accessed_training_dataset
            part = self._get(
                training_dataset_version,
                len(dataset.splits),
                False,
                False,
                False,
                "arrow",
                transformation_context,
                offline,
                transformed=True,
            )[0]
            self._last_accessed_training_dataset = accessed
            values = {
                name: compute_statistics(table.column(name))
                for table in part
                if table is not None
                for name in table.column_names
            }
        if feature_names is not None:
            unknown = sorted(set(feature_names) - set(values))
            if unknown:
                raise errors.FeatureViewError(
                    f"training dataset version {training_dataset_version} has no statistics of "
                    f"{unknown}; it has those of {sorted(values)}"
                )
            values = {name: values[name] for name in feature_names}
        return Statistics(training_dataset_version, before_transformation, values)

    def purge_training_data(self, training_dataset_version: int) -> None:
        """Deletes the files of a version and keeps the version. One without
        files is left as it is."""
        dataset = self._training_dataset(training_dataset_version)
        if self._last_accessed_training_dataset == training_dataset_version:
            self.update_last_accessed_training_dataset(None)
        if dataset.files:
            self._keep_training_dataset(training_dataset.delete_files(dataset))

    def purge_all_training_data(self) -> None:
        """`purge_training_data` for every version."""
        for version in self._training_datasets():
            self.purge_training_data(version)

    def delete_training_dataset(self, training_dataset_version: int) -> None:
        """Deletes a version with its files. Its number is not given to another
        version."""
        self.purge_training_data(training_dataset_version)
        self._delete_training_dataset(training_dataset_version)

    def delete_all_training_datasets(self) -> None:
        """`delete_training_dataset` for every version."""
        for version in self._training_datasets():
            self.delete_training_dataset(version)

    def get_last_accessed_training_dataset(self) -> int | None:
        """The training dataset version this object made or read last."""
        return self._last_accessed_training_dataset

    def update_last_accessed_training_dataset(self, version: int | None) -> None:
        self._last_accessed_training_dataset = version

    # What the methods above share.

    @staticmethod
    def _refuse_training(
        method: str, spine: Any, spine_df: Any, lookback: Any, tags: Any, statistics_config: Any
    ) -> None:
        refuse(method, spine=spine, spine_df=spine_df, lookback=lookback, tags=tags or None)
        # The statistics that functions need are always computed, others never.
        if not isinstance(statistics_config, bool):
            refuse(method, statistics_config=statistics_config)

    def _default_offline(self) -> Offline | None:
        connection = self.connection or self.resolved.root.table._connection
        return getattr(connection, "offline", None)

    def _offline(self, offline: Offline | None) -> Offline:
        offline = offline or self._default_offline()
        if offline is None:
            raise errors.FeatureViewError(
                "an offline read needs to know where the tables are: pass offline=hops.offline(...) "
                "to it, or to hops.connect for every read"
            )
        return offline

    @staticmethod
    def _in_order(parts: Sequence[tuple[Any, Any]]) -> Any:
        return (*(features for features, _ in parts), *(labels for _, labels in parts))

    def _filtered(self, query: ResolvedQuery, extra_filter: Filter | Logic | None) -> ResolvedQuery:
        if extra_filter is None:
            return query
        query = with_root_filter(query, self._filter_scope.bind(extra_filter))
        validate.check_shape(query)
        return query

    def _read_names(self, labels: bool, transformed: bool) -> list[str]:
        """The features an offline read asks for, in the order of the view."""
        wanted = set(self._vector_names())
        wanted.update(self._transformations.inputs(online=False, transform=transformed))
        if labels:
            wanted.update(self.labels)
        return [feature.name for feature in self.resolved.features if feature.name in wanted]

    def _extras(
        self,
        primary_key: bool | None,
        event_time: bool | None,
        helpers: Sequence[str] = (),
        *,
        unnamed: bool = False,
    ) -> _Extras:
        """The columns a read is asked for besides the features. Two of one
        name are refused, or left out with `unnamed`.
        Ported from FeatureViewEngine._get_primary_keys_from_query and
        _get_eventtimes_from_query."""
        names: dict[str, ResolvedFeature | None] = {}
        for each in self._keys(unnamed) if primary_key else ():
            names[each.name] = each
        if event_time:
            times = self._event_times(unnamed)
            if not times and not unnamed:
                raise errors.FeatureViewError(
                    "no table of the view declares an event time that a read can return"
                )
            for each in times:
                names[each.name] = each
        names.update(dict.fromkeys(helpers))
        features = {feature.name for feature in self.resolved.features}
        return _Extras(
            tuple(names),
            tuple(each for name, each in names.items() if name not in features),
            unnamed,
        )

    def _keys(self, unnamed: bool = False) -> list[ResolvedFeature]:
        return self._named(
            [(node, name) for node in self.resolved.nodes for name in node.entity_key], unnamed
        )

    def _event_times(self, unnamed: bool = False) -> list[ResolvedFeature]:
        return self._named(self._event_time_columns(), unnamed)

    def _event_time_columns(self) -> list[tuple[Any, str]]:
        # A table that is folded has no one event time per row, but for a root
        # whose every row is one event.
        return [
            (node, node.event_time.name)
            for node in self.resolved.nodes
            if node.event_time is not None
            and (not node.is_history or (node.is_root and self.resolved.point_in_time))
        ]

    def _named(self, columns: Sequence[tuple[Any, str]], unnamed: bool) -> list[ResolvedFeature]:
        known = {
            (feature.node_id, feature.source): feature
            for feature in self.resolved.features
            if feature.kind == COLUMN
        }
        found: dict[str, ResolvedFeature] = {}
        taken = {feature.name for feature in self.resolved.features}
        twice = set()
        for node, name in columns:
            feature = known.get((node.id, name))
            if feature is None:
                table = node.table
                full = f"{table.database}_{table.name}_{name}"
                feature = ResolvedFeature(
                    full, name, node.column(name).type, node.id, COLUMN, name in table.primary_key
                )
                if full in taken:
                    twice.add(full)
                    continue
                taken.add(full)
            found[feature.name] = feature
        if twice and not unnamed:
            raise errors.FeatureViewError(
                f"the columns {sorted(twice)} are of more than one join of a table; select them in "
                "the query, with a prefix for one of the joins"
            )
        return [feature for name, feature in found.items() if name not in twice]

    def _read_offline(
        self,
        offline: Offline,
        names: Sequence[str],
        extras: _Extras,
        *,
        start_time: datetime | None,
        end_time: datetime | None,
        extra_filter: Filter | Logic | None = None,
        snapshots: Mapping[tuple[str, str], int | None] | None = None,
        now: datetime | None = None,
    ) -> pa.Table:
        query = self._filtered(self.resolved, extra_filter)
        if extras.added:
            query = replace(query, features=(*query.features, *extras.added))
        table = offline.read(
            query,
            start_time=start_time,
            end_time=end_time,
            now=now or datetime.now(timezone.utc),
            features=[*names, *extras.names],
            snapshots=snapshots,
        )
        # RonDB stores a boolean as a tinyint and so does the offline copy. An online read
        # gives True and False for a column that is declared a boolean, and so does this.
        booleans = {feature.name for feature in query.features if feature.type == "boolean"}
        for index, column in enumerate(table.schema):
            if column.name in booleans and pa.types.is_integer(column.type):
                table = table.set_column(index, column.name, pc.not_equal(table.column(index), 0))
        return table

    def _transformed(
        self,
        table: pa.Table,
        names: Sequence[str],
        functions: Transformations,
        extras: _Extras,
        transformed: bool,
        context: Mapping[str, Any] | None,
    ) -> pa.Table:
        """The columns `names` of `table` after the functions, then the columns
        of `extras` as they were read."""
        given = table.select(names)
        if not len(functions):
            helpers = {*self.inference_helper_columns, *self.training_helper_columns}
            result = given.drop_columns([name for name in given.column_names if name in helpers])
        else:
            result = functions.apply_table(given, context=context, transform=transformed)
        self._check_added(extras, result.column_names)
        for name in extras.names:
            if name not in result.column_names:
                result = result.append_column(table.schema.field(name), table.column(name))
        return result

    @staticmethod
    def _check_added(extras: _Extras, names: Collection[str]) -> None:
        taken = sorted({feature.name for feature in extras.added} & {*names})
        if taken and not extras.unnamed:
            raise errors.FeatureViewError(
                f"{taken} are asked for as keys or event times and are also outputs of "
                "transformation functions: give the outputs other names with alias()"
            )

    def _raw_parts(
        self, dataset: TrainingDataset, offline: Offline, extras: _Extras
    ) -> tuple[list[pa.Table], TrainingDataset]:
        """The rows of each split before transformation, or of all without
        splits. A dataset that was not read before gets the snapshots and the
        instant of this read; all splits are read at the same."""
        if self.resolved.limit is not None:
            raise errors.FeatureViewError(
                f"the query of feature view {self.name} has a limit, and which rows it keeps is "
                "not the same in two reads, so a training dataset version could not be read "
                "again: leave the limit out and bound the rows by a filter or by event time"
            )
        names = self._read_names(labels=True, transformed=True)
        random_split = bool(dataset.splits) and not dataset.time_splits
        hidden = self._row_identity() if random_split else ()
        if dataset.read_at is None:
            dataset = replace(dataset, read_at=training_dataset.now())
        ranges = [(dataset.event_start_time, dataset.event_end_time)]
        if dataset.time_splits:
            ranges = [(split.start_time, split.end_time) for split in dataset.splits]
        parts = []
        for start_time, end_time in ranges:
            parts.append(
                self._read_offline(
                    offline,
                    names,
                    replace(
                        extras,
                        names=(*extras.names, *(each.name for each in hidden)),
                        added=(*extras.added, *hidden),
                    ),
                    start_time=start_time,
                    end_time=end_time,
                    extra_filter=dataset.extra_filter,
                    snapshots=dataset.snapshots,
                    now=dataset.read_at,
                )
            )
            if dataset.snapshots is None:
                dataset = replace(dataset, snapshots=offline.snapshots)
        if random_split:
            if dataset.seed is None:
                dataset = replace(dataset, seed=training_dataset.new_seed())
            parts = training_dataset.random_parts(
                parts[0],
                [split.percentage for split in dataset.splits[1:]],
                dataset.seed,
                [*names, *(each.name for each in hidden)],
            )
            parts = [part.drop_columns([each.name for each in hidden]) for part in parts]
        return parts, dataset

    def _row_identity(self) -> list[ResolvedFeature]:
        """The keys and event times of every table, under names of their own:
        what tells two rows with the same features apart, whatever a read asks
        for."""
        columns = [(node, name) for node in self.resolved.nodes for name in node.entity_key]
        columns += self._event_time_columns()
        return [
            ResolvedFeature(f"__hops_row_{at}", name, node.column(name).type, node.id, COLUMN)
            for at, (node, name) in enumerate(columns)
        ]

    def _training_functions(
        self, dataset: TrainingDataset, train: pa.Table, context: Mapping[str, Any] | None
    ) -> Transformations:
        """The functions with the statistics of the version: those it has, or
        those that were set on the view by hand, or those of `train`."""
        functions = self._transformations
        if not functions.statistics_features:
            return functions
        if dataset.version:
            return functions.bound(dataset.statistics)
        if functions.statistics:
            return functions
        functions = functions.bound(None)
        functions.fit(train, raw=True, context=context)
        return functions

    def _new_in_memory(
        self,
        dataset: TrainingDataset,
        primary_key: bool,
        event_time: bool,
        training_helper_columns: bool,
        dataframe_type: str | None,
        context: Mapping[str, Any] | None,
        offline: Offline | None,
        transformed: bool,
    ) -> list[tuple[Any, Any]]:
        dataframe_type = _check_dataframe_type(dataframe_type)
        extras = self._extras(
            primary_key, event_time, self.training_helper_columns if training_helper_columns else ()
        )
        raw, dataset = self._raw_parts(dataset, self._offline(offline), extras)
        functions = self._training_functions(dataset, raw[0], context)
        names = self._read_names(labels=True, transformed=True)
        result = [
            self._features_and_labels(
                self._transformed(part, names, functions, extras, transformed, context),
                functions,
                dataframe_type,
            )
            for part in raw
        ]
        dataset = replace(dataset, statistics=functions.statistics, transformed=transformed)
        # Before a version is taken: a filter value may have no JSON form.
        dataset.to_dict()
        self._made(replace(dataset, version=self._claim_training_dataset()))
        return result

    def _made(self, dataset: TrainingDataset) -> None:
        try:
            # First, since a program can have made an error of it.
            errors.warn_version(f"Incremented version to `{dataset.version}`.")
            self._keep_training_dataset(dataset)
        except BaseException:
            self._forget_training_dataset(dataset.version)
            raise
        self.update_last_accessed_training_dataset(dataset.version)

    def _features_and_labels(
        self, table: pa.Table, functions: Transformations, dataframe_type: str
    ) -> tuple[Any, Any]:
        labels = functions.label_columns(table.column_names)
        features = table.drop_columns(labels)
        if not self.labels:
            return _convert(features, dataframe_type), None
        return _convert(features, dataframe_type), _convert(table.select(labels), dataframe_type)

    def _stored_extras(self) -> _Extras:
        return self._extras(
            True,
            True,
            [*self.inference_helper_columns, *self.training_helper_columns],
            unnamed=True,
        )

    def _read_parts(
        self,
        dataset: TrainingDataset,
        offline: Offline,
        extras: _Extras,
        context: Mapping[str, Any] | None,
    ) -> tuple[dict[str, pa.Table], TrainingDataset]:
        """The rows of a version in files, by split."""
        raw, dataset = self._raw_parts(dataset, offline, extras)
        functions = self._training_functions(dataset, raw[0], context)
        names = self._read_names(labels=True, transformed=True)
        tables = [self._transformed(part, names, functions, extras, True, context) for part in raw]
        columns = functions.columns([*self._vector_names(), *self.labels])
        labels = functions.label_columns(columns)
        dataset = replace(
            dataset,
            statistics=functions.statistics,
            columns={
                "features": [name for name in columns if name not in labels],
                "labels": labels,
            },
        )
        splits = [split.name for split in dataset.splits] or [TRAIN]
        return dict(zip(splits, tables)), dataset

    def _new_files(
        self,
        dataset: TrainingDataset,
        location: str | None,
        data_format: str | None,
        context: Mapping[str, Any] | None,
        offline: Offline | None,
    ) -> tuple[int, None]:
        data_format = training_dataset.check_data_format(data_format or "parquet")
        check_name(self.name)
        location = location or self._default_location()
        parts, dataset = self._read_parts(
            dataset, self._offline(offline), self._stored_extras(), context
        )
        dataset.to_dict()
        version = self._claim_training_dataset()
        base, question, options = location.partition("?")
        directory = (
            f"{base.rstrip('/')}/"
            f"{training_dataset.directory_name(self.name, self.version, version, self._identity())}"
            f"{question}{options}"
        )
        try:
            dataset = training_dataset.write_files(
                replace(dataset, version=version, location=directory, data_format=data_format),
                parts,
            )
        except BaseException:
            self._forget_training_dataset(version)
            raise
        try:
            self._made(dataset)
        except BaseException:
            training_dataset.delete_files(dataset)
            raise
        return version, None

    def _identity(self) -> str | None:
        """What tells this view from another of its name and version in the
        registry, None for a view that is in none."""
        return getattr(self, "_registry_id", None)

    def _default_location(self) -> str:
        registry = getattr(self.connection, "registry", None)
        if registry is None:
            raise errors.FeatureViewError(
                "a connection without a registry has no place for training data: give a location"
            )
        return f"{registry.path}/training_data"

    def _get(
        self,
        version: int,
        splits: int,
        primary_key: bool,
        event_time: bool,
        training_helper_columns: bool,
        dataframe_type: str | None,
        context: Mapping[str, Any] | None,
        offline: Offline | None,
        transformed: bool | None = None,
    ) -> list[tuple[Any, Any]]:
        dataframe_type = _check_dataframe_type(dataframe_type)
        dataset = self._training_dataset(version)
        transformed = dataset.transformed if transformed is None else transformed
        dataset.check_getter(splits)
        extras = self._extras(
            primary_key, event_time, self.training_helper_columns if training_helper_columns else ()
        )
        if dataset.location is not None:
            result = []
            self._check_added(extras, [*dataset.columns["features"], *dataset.columns["labels"]])
            tables = training_dataset.read_files(dataset)
            for name in [split.name for split in dataset.splits] or [TRAIN]:
                table = tables[name]
                features = [*dataset.columns["features"]]
                labels = [*dataset.columns["labels"]]
                features += [each for each in extras.names if each not in (*features, *labels)]
                result.append(
                    (
                        _convert(table.select(features), dataframe_type),
                        _convert(table.select(labels), dataframe_type) if labels else None,
                    )
                )
        else:
            raw, dataset = self._raw_parts(dataset, self._offline(offline), extras)
            functions = self._training_functions(dataset, raw[0], context)
            names = self._read_names(labels=True, transformed=True)
            result = [
                self._features_and_labels(
                    self._transformed(part, names, functions, extras, transformed, context),
                    functions,
                    dataframe_type,
                )
                for part in raw
            ]
        self.update_last_accessed_training_dataset(version)
        return result


def _check_dataframe_type(dataframe_type: str | None) -> str:
    name = (dataframe_type or "default").lower()
    if name == "spark":
        raise errors.NotSupportedError("hops has no Spark engine: use another dataframe_type")
    if name not in DATAFRAME_TYPES:
        raise ValueError(
            f"unknown dataframe type {dataframe_type!r}; expected one of "
            f"{', '.join(DATAFRAME_TYPES)}"
        )
    return name


def _convert(table: pa.Table, dataframe_type: str) -> Any:
    dataframe_type = dataframe_type.lower()
    if dataframe_type == "arrow":
        return table
    if dataframe_type == "polars":
        import polars

        return polars.from_arrow(table)
    if dataframe_type == "python":
        return _cells(table)
    frame = table.to_pandas()
    if dataframe_type != "numpy":
        # A column of integers with a missing value is a column of doubles in pandas.
        for name, column in zip(table.column_names, table.columns):
            if column.null_count and _beyond_double(table.select([name])):
                frame[name] = column.to_pandas(types_mapper=nullable_integers().get)
        return frame
    array = frame.values
    if array.dtype.kind in "fO" and _beyond_double(table):
        import numpy

        # A copy, since pandas can give out an array that is not to be written to.
        array = numpy.array(frame.astype(object).values)
        for at, column in enumerate(table.columns):
            if pa.types.is_integer(column.type):
                array[:, at] = column.to_pylist()
    return array


def _cells(table: pa.Table) -> list[list[Any]]:
    columns = [column.to_pylist() for column in table.columns]
    return [[column[at] for column in columns] for at in range(table.num_rows)]


def _beyond_double(table: pa.Table) -> bool:
    """Whether an integer of `table` may not be itself as a double."""
    for column in table.columns:
        if pa.types.is_integer(column.type):
            bounds = pc.min_max(column).as_py()
            if any(abs(each) > 2**53 for each in bounds.values() if each is not None):
                return True
    return False
