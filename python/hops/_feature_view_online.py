# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""Online reads of a feature view: the part of `hops.feature_view.FeatureView`
that reads feature vectors from RonDB."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from hops import errors, serving

if TYPE_CHECKING:
    from hops.connection import Connection
    from hops.sql.model import ResolvedFeature, ResolvedQuery, ServingKey
    from hops.transformation import Transformations

VECTOR_TYPES = ("list", "pandas", "polars", "numpy")
HELPER_TYPES = ("pandas", "dict", "polars")
SCAN_TYPES = ("pandas", "list", "polars")


class FeatureViewOnline:
    """Mixed into `FeatureView`, which provides the properties named below.

    A read takes an entry: a dict that gives each required serving key of the
    view a value (`FeatureView.serving_keys`, under
    `ServingKey.required_serving_key`). The argument can also be passed as
    `serving_keys`, its name in hopsworks-api. The key of a table that is
    joined on a column of the root table outside the root's key may be left
    out: it is then taken from the root's row.

    The view is compiled into a serving plan by `init_serving`, which
    `Connection.create_feature_view` calls unless told otherwise, or else at
    the first read. A view that cannot be read online raises a
    `hops.errors.UnservableError` then, with the reason.

    The filter of the query applies to the rows a collect or an aggregate
    folds. A table that is read by primary key gives the row of its key whether
    or not the filter holds for it, as in Hopsworks.

    The transformation functions of the view are applied to the feature
    vectors it returns. An input of a function is taken from the
    `request_parameters` of the read, then from the vector, then from the
    entry. An inference helper column that a function reads is read with the
    vector. A model-dependent function that reads a label does not run.
    """

    if TYPE_CHECKING:
        connection: Connection | None
        resolved: ResolvedQuery
        features: tuple[ResolvedFeature, ...]
        vector_features: tuple[ResolvedFeature, ...]
        labels: tuple[str, ...]
        inference_helper_columns: tuple[str, ...]
        serving_keys: tuple[ServingKey, ...]
        _transformations: Transformations

    def init_serving(self) -> None:
        """Compiles the serving plans of the view now. Sends nothing."""
        self._vector_plan()
        self._helper_plan()

    def _vector_plan(self) -> serving.ServingPlan:
        plan = getattr(self, "_compiled_vector_plan", None)
        if plan is None:
            read = {feature.name for feature in self.vector_features}
            read.update(self._transformations.inputs(online=True))
            plan = serving.compile_plan(
                self.resolved,
                self.serving_keys,
                [feature for feature in self.features if feature.name in read],
                self.labels,
            )
            self._compiled_vector_plan = plan
        return plan

    def _helper_plan(self) -> serving.ServingPlan:
        plan = getattr(self, "_compiled_helper_plan", None)
        if plan is None:
            helpers = set(self.inference_helper_columns)
            plan = serving.compile_plan(
                self.resolved,
                self.serving_keys,
                [feature for feature in self.features if feature.name in helpers],
                self.labels,
            )
            self._compiled_helper_plan = plan
        return plan

    def _online_connection(self) -> Connection:
        connection = self.connection or self.resolved.root.table._connection
        if connection is None:
            raise errors.FeatureViewError(
                "the feature view has no connection to read from: make it with a connection, "
                "or over tables that have one"
            )
        return connection

    def _transform_rows(
        self,
        rows: list[dict[str, Any]],
        online: bool = True,
        *,
        entries: Sequence[Mapping[str, Any]] | None = None,
        request_parameters: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
        transform: bool = True,
        transformation_context: Mapping[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Where transformation functions apply: `rows` are the feature
        vectors of a read, each a dict of the vector features in order and of
        the helper columns the functions read, final but for the
        transformations. What is returned is given to the caller in the return
        type asked for, with the keys of the first row as the columns.

        A view without functions calls this with the rows alone."""
        return self._transformations.apply_rows(
            rows,
            entries=entries,
            request_parameters=request_parameters,
            context=transformation_context,
            transform=transform,
            online=online,
        )

    def _transformed_vectors(
        self,
        plan: serving.ServingPlan,
        rows: list[dict[str, Any]],
        entries: Sequence[Mapping[str, Any]],
        request_parameters: Any,
        transform: bool,
        transformation_context: Mapping[str, Any] | None,
    ) -> tuple[list[dict[str, Any]], list[str]]:
        """The vectors of a read after transformation, and their columns."""
        if not len(self._transformations):
            return self._transform_rows(rows), list(plan.features)
        rows = self._transform_rows(
            rows,
            entries=entries,
            request_parameters=request_parameters,
            transform=transform,
            transformation_context=transformation_context,
        )
        return rows, self._transformations.columns(plan.features, transform=transform)

    def get_feature_vector(
        self,
        entry: Mapping[str, Any] | None = None,
        *,
        return_type: str = "list",
        allow_missing: bool = False,
        timeout: float | None = None,
        serving_keys: Mapping[str, Any] | None = None,
        request_parameters: Mapping[str, Any] | None = None,
        transform: bool = True,
        transformation_context: Mapping[str, Any] | None = None,
    ) -> Any:
        """Reads the feature vector of one entry: the vector features of the
        view in order, without labels and helper columns, and with the
        transformation functions of the view applied: `transformed_features`.

        `request_parameters` gives the inputs of functions that come with the
        request, by name (`FeatureView.request_parameters`); one with the name
        of a feature replaces the value that was read. With `transform=False`
        the model-dependent functions do not run, and the vector holds the
        features with the on-demand features. `transformation_context` is
        passed to the functions that have a `context` parameter. A function
        whose input no source gives, or whose statistics are not fitted,
        raises `hops.transformation.TransformationError`.

        `return_type` is `"list"` for the values, `"numpy"` for an array of
        them (of numbers when NumPy holds every value exactly as one, of
        objects otherwise), and
        `"pandas"` or `"polars"` for a DataFrame of one row. A collected
        feature is a list of dicts, one per row, newest first unless the
        collect is ascending. An aggregate of an entity without rows in its
        window is 0 for a count and None otherwise.

        Without `allow_missing`, `MissingFeaturesError` is raised when a table
        has no row for the entry, and `EntryError` when the entry lacks a key;
        with it, the features of that table are None. A feature that is a key
        column is the value of the entry's key whether or not the row exists,
        and a table that gives only key columns is not read.

        `timeout`, in seconds, bounds the requests of the read: each gets the
        time that is left, and `hops.UnavailableError` is raised when the read
        runs out of it. The transformation functions and the conversion to the
        return type come after the last answer and are not bounded. Without it
        each request has the connection's timeout.
        """
        _check(return_type, VECTOR_TYPES)
        plan = self._vector_plan()
        entries = [_alias(entry, serving_keys)]
        rows = plan.read(
            self._online_connection(), entries, allow_missing=allow_missing, timeout=timeout
        )
        rows, names = self._transformed_vectors(
            plan, rows, entries, request_parameters, transform, transformation_context
        )
        return _vectors(rows, names, return_type, batch=False)

    def get_feature_vectors(
        self,
        entries: Sequence[Mapping[str, Any]] | None = None,
        *,
        return_type: str = "list",
        allow_missing: bool = False,
        timeout: float | None = None,
        serving_keys: Sequence[Mapping[str, Any]] | None = None,
        request_parameters: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
        transform: bool = True,
        transformation_context: Mapping[str, Any] | None = None,
    ) -> Any:
        """Reads one feature vector per entry, in the order of the entries: a
        list of lists, a two-dimensional array, or a DataFrame with a row per
        entry. The arguments are those of `get_feature_vector`, and the
        aggregation windows of all entries end at one instant.
        `request_parameters` is one dict for every entry or a list with one
        for each.

        Tables read by primary key take one request for the whole batch, and
        an aggregate with an entity key of one column one statement for many
        entities. A collect is read entity by entity. A transformation
        function in arrow mode is called once with all vectors, one in python
        mode once for each, and one in pandas mode once for each with Series
        of one value, as in Hopsworks.
        """
        _check(return_type, VECTOR_TYPES)
        plan = self._vector_plan()
        entries = list(_alias(entries, serving_keys))
        rows: list[dict[str, Any]] = []
        if entries:
            rows = plan.read(
                self._online_connection(), entries, allow_missing=allow_missing, timeout=timeout
            )
        rows, names = self._transformed_vectors(
            plan, rows, entries, request_parameters, transform, transformation_context
        )
        return _vectors(rows, names, return_type, batch=True)

    def get_inference_helper(
        self,
        entry: Mapping[str, Any] | None = None,
        return_type: str = "pandas",
        *,
        timeout: float | None = None,
        serving_keys: Mapping[str, Any] | None = None,
    ) -> Any:
        """Reads the inference helper columns of one entry: a DataFrame of one
        row, or with `return_type="dict"` a dict. A helper whose row does not
        exist is None. `timeout` is that of `get_feature_vector`."""
        _check(return_type, HELPER_TYPES)
        plan = self._helper_plan()
        rows = plan.read(
            self._online_connection(),
            [_alias(entry, serving_keys)],
            allow_missing=True,
            timeout=timeout,
        )
        return rows[0] if return_type == "dict" else _frame(rows, plan.features, return_type)

    def get_inference_helpers(
        self,
        entries: Sequence[Mapping[str, Any]] | None = None,
        return_type: str = "pandas",
        *,
        timeout: float | None = None,
        serving_keys: Sequence[Mapping[str, Any]] | None = None,
    ) -> Any:
        """Reads the inference helper columns of each entry: a DataFrame with a
        row per entry, or with `return_type="dict"` a list of dicts. `timeout`
        is that of `get_feature_vector`."""
        _check(return_type, HELPER_TYPES)
        plan = self._helper_plan()
        entries = list(_alias(entries, serving_keys))
        rows: list[dict[str, Any]] = []
        if entries:
            rows = plan.read(
                self._online_connection(), entries, allow_missing=True, timeout=timeout
            )
        return rows if return_type == "dict" else _frame(rows, plan.features, return_type)

    def scan_vectors(
        self,
        entry: Mapping[str, Any] | None = None,
        limit: int | None = None,
        return_type: str = "pandas",
        *,
        timeout: float | None = None,
        serving_keys: Mapping[str, Any] | None = None,
    ) -> Any:
        """Reads the most recent rows of one entity, as a DataFrame or with
        `return_type="list"` as a list of dicts.

        Of a view with one collected table these are the rows that
        `get_feature_vector` folds into the collected feature, in the same
        order, with the columns of the table's primary key and the collected
        fields under their own names; `limit` keeps the most recent of them.
        Of a view of one table without joins, whose primary key ends in its
        event time and has an ordered index, these are the `limit` most recent
        rows of the entity as feature vectors, newest first, read with the
        connection of the table.

        The entry gives the entity key: the primary key without the order
        column. `timeout`, in seconds, bounds the request in place of the
        connection's timeout. The rows are as they are stored: transformation
        functions are not applied. Raises `FeatureViewError` for a view of
        any other shape.
        """
        _check(return_type, SCAN_TYPES)
        names, rows = serving.scan_rows(
            self.resolved,
            self.serving_keys,
            self.vector_features,
            self._online_connection(),
            _alias(entry, serving_keys),
            limit,
            timeout,
        )
        return rows if return_type == "list" else _frame(rows, names, return_type)


def _alias(entry: Any, serving_keys: Any) -> Any:
    if entry is not None and serving_keys is not None:
        raise TypeError("entry and serving_keys are two names of one argument: give one")
    given = entry if entry is not None else serving_keys
    if given is None:
        raise TypeError("an entry is required: the values of the serving keys")
    return given


def _check(return_type: str, allowed: Sequence[str]) -> None:
    if return_type not in allowed:
        raise ValueError(f"return_type is one of {', '.join(allowed)}, not {return_type!r}")


def _frame(rows: list[dict[str, Any]], names: Sequence[str], return_type: str) -> Any:
    columns = list(rows[0]) if rows else list(names)
    if return_type == "pandas":
        import pandas

        return pandas.DataFrame(rows, columns=columns)
    import polars

    # Not strict, and inferred from every row: the first value of a column can
    # be None, and the REST server writes a whole-number double without a fraction.
    return polars.DataFrame(
        [[row.get(name) for name in columns] for row in rows],
        schema=columns,
        orient="row",
        strict=False,
        infer_schema_length=None,
    )


def _vectors(
    rows: list[dict[str, Any]], names: Sequence[str], return_type: str, batch: bool
) -> Any:
    if return_type in ("pandas", "polars"):
        return _frame(rows, names, return_type)
    columns = list(rows[0]) if rows else list(names)
    values = [[row.get(name) for name in columns] for row in rows]
    if return_type == "list":
        return values if batch else values[0]
    import numpy

    if _numbers(values):
        array = numpy.array(values)
    else:
        # Cell by cell: NumPy would turn numbers beside a string into strings,
        # read a collected feature, a list of dicts, as further dimensions,
        # and refuse lists of different lengths.
        array = numpy.empty((len(values), len(columns)), dtype=object)
        for at, row in enumerate(values):
            for position, value in enumerate(row):
                array[at, position] = value
    return array if batch else array[0]


def _numbers(values: list[list[Any]]) -> bool:
    """Whether NumPy holds every value as it is in one array of numbers:
    integers of 64 bits, or floats with integers that a double holds exactly.
    It makes doubles of integers beyond 64 bits and of integers beside a float."""
    cells = [value for row in values for value in row]
    if not cells or not all(isinstance(value, (int, float)) for value in cells):
        return False
    whole = [value for value in cells if isinstance(value, int)]
    if len(whole) == len(cells):
        return all(-(2**63) <= value < 2**63 for value in whole)
    return all(abs(value) <= 2**53 for value in whole)
