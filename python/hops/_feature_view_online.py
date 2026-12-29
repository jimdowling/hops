# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""Online reads of a feature view: the part of `hops.feature_view.FeatureView`
that reads feature vectors from RonDB."""

from __future__ import annotations

import asyncio
import math
import warnings
from collections.abc import Collection, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from hops import errors, serving
from hops._unsupported import refuse
from hops.sql.model import COLLECT
from hops.transformation import MODEL_DEPENDENT, ON_DEMAND

if TYPE_CHECKING:
    from hops.connection import Connection
    from hops.sql.model import ResolvedQuery, ServingKey
    from hops.transformation import Transformations

VECTOR_TYPES = ("list", "pandas", "polars", "numpy")
VALUE_TYPES = ("list", "numpy")
HELPER_TYPES = ("pandas", "dict", "polars")
SCAN_TYPES = ("pandas", "list", "polars")


class FeatureViewOnline:
    """Mixed into `FeatureView`, which provides the names below.

    The methods have the names, arguments and results of the feature view of
    Hopsworks. A read takes `serving_keys`: a dict that gives each required
    serving key of the view a value (`FeatureView.serving_keys`, under
    `ServingKey.required_serving_key`). `entry` is an older name of the same
    argument. The key of a table that is joined on a column of the root table
    outside the root's key may be left out: it is then taken from the root's
    row.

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
    passed features that are no feature of a vector, then from the serving
    keys. An inference helper column that a function reads is read with the
    vector. A model-dependent function that reads a label does not run.

    There is one client. `external`, `force_rest_client` and `n_processes`,
    which choose clients and processes of Hopsworks, have no effect;
    `force_sql_client` and `logging_data` raise
    `hops.errors.NotSupportedError`.
    """

    if TYPE_CHECKING:
        connection: Connection | None
        resolved: ResolvedQuery
        labels: list[str]
        inference_helper_columns: list[str]
        serving_keys: list[ServingKey]
        _transformations: Transformations

        def _vector_names(self) -> list[str]: ...
        def _bound_functions(self, batch: bool = False) -> Transformations: ...

    def _compile(self) -> None:
        """Compiles the serving plans of the view now. Sends nothing."""
        self._vector_plan()
        self._helper_plan()

    def _vector_plan(self, transform: bool = True, on_demand: bool = True) -> serving.ServingPlan:
        """The plan that reads the vector features and what the functions that
        run read besides them."""
        chosen = self.__dict__.setdefault("_chosen_vector_plans", {})
        plan = chosen.get((transform, on_demand))
        if plan is not None:
            return plan
        read = set(self._vector_names())
        if on_demand:
            read.update(self._transformations.inputs(online=True, transform=transform))
        plans = self.__dict__.setdefault("_compiled_vector_plans", {})
        names = frozenset(read)
        plan = plans.get(names)
        if plan is None:
            plan = serving.compile_plan(
                self.resolved,
                self.serving_keys,
                [feature for feature in self.resolved.features if feature.name in read],
                self.labels,
            )
            plans[names] = plan
        chosen[transform, on_demand] = plan
        return plan

    def _helper_plan(self) -> serving.ServingPlan:
        plan = getattr(self, "_compiled_helper_plan", None)
        if plan is None:
            helpers = set(self.inference_helper_columns)
            plan = serving.compile_plan(
                self.resolved,
                self.serving_keys,
                [feature for feature in self.resolved.features if feature.name in helpers],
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
        if self.__dict__.get("_checked_connection") is not connection:
            self._checked_connection = connection
            server = getattr(connection, "_server", None)
            for node in self.resolved.nodes:
                other = getattr(node.table._connection, "_server", None)
                if server is not None and other is not None and other != server:
                    warnings.warn(
                        f"table {node.table.database}.{node.table.name} was made with a "
                        f"connection to {other}; the feature view reads all its tables through "
                        f"its own, to {server}",
                        stacklevel=4,
                    )
        return connection

    def _read_vectors(
        self,
        entries: Sequence[Mapping[str, Any]],
        passed: Sequence[Mapping[str, Any]] | None,
        allow_missing: bool,
        timeout: float | None,
        request_parameters: Any,
        transform: bool,
        on_demand_features: bool,
        context: Mapping[str, Any] | None,
    ) -> tuple[list[dict[str, Any]], list[str]]:
        """The vectors of a read after transformation, and their columns."""
        # As in Hopsworks: with the model-dependent features come the
        # on-demand ones, which they can be computed from.
        on_demand = on_demand_features or transform
        plan = self._vector_plan(transform, on_demand)
        rows: list[dict[str, Any]] = []
        if entries:
            rows = plan.read(
                self._online_connection(),
                entries,
                allow_missing=allow_missing,
                timeout=timeout,
                passed=passed,
            )
        if not self._transformations.runs(transform=transform, on_demand=on_demand):
            return rows, list(plan.features)
        functions = self._bound_functions() if transform else self._transformations
        if passed:
            entries = [
                {**entry, **{name: value for name, value in given.items() if name not in row}}
                for entry, given, row in zip(entries, passed, rows)
            ]
        rows = functions.apply_rows(
            rows,
            entries=entries,
            request_parameters=request_parameters,
            context=context,
            transform=transform,
            on_demand=on_demand,
        )
        return rows, functions.columns(plan.features, transform=transform, on_demand=on_demand)

    def _read_values(
        self,
        entries: Sequence[Mapping[str, Any]],
        allow_missing: bool,
        timeout: float | None,
        transform: bool,
        on_demand_features: bool,
    ) -> list[list[Any]] | None:
        """The vectors of a read as lists of values, None when the read is one for
        `_read_vectors`: when a function runs, or the plan reads more than rows of one table."""
        on_demand = on_demand_features or transform
        if not entries or self._transformations.runs(transform=transform, on_demand=on_demand):
            return None
        return self._vector_plan(transform, on_demand).read_values(
            self._online_connection(), entries, allow_missing=allow_missing, timeout=timeout
        )

    def get_feature_vector(
        self,
        serving_keys: Mapping[str, Any] | None = None,
        passed_features: Mapping[str, Any] | None = None,
        external: bool | None = None,
        return_type: str = "list",
        allow_missing: bool = False,
        force_rest_client: bool = False,
        force_sql_client: bool = False,
        transform: bool | None = True,
        on_demand_features: bool | None = True,
        request_parameters: Mapping[str, Any] | None = None,
        transformation_context: Mapping[str, Any] | None = None,
        logging_data: bool = False,
        n_processes: int | None = None,
        timeout: float | None = None,
        entry: Mapping[str, Any] | None = None,
    ) -> Any:
        """Reads the feature vector of one entry: the vector features of the
        view in order, without labels and helper columns, and with the
        transformation functions of the view applied: `transformed_features`.

        `passed_features` gives values of features by name. They replace what
        is read, and a feature that is passed is never missing; a table whose
        features are all passed is not read and its key can be left out.

        `request_parameters` gives the inputs of functions that come with the
        request, by name (`FeatureView.request_parameters`); one with the name
        of a feature replaces the value that was read or passed, unless no
        function is to run. With
        `transform=False` the model-dependent functions do not run, and the
        vector holds the features with the on-demand features; with
        `on_demand_features=False` as well it holds the features alone.
        `transformation_context` is passed to the functions that have a
        `context` parameter. A function whose input no source gives, or whose
        statistics are not fitted, raises
        `hops.transformation.TransformationError`.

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
        refuse("get_feature_vector", force_sql_client=force_sql_client, logging_data=logging_data)
        _check(return_type, VECTOR_TYPES)
        given = _alias(serving_keys, entry, "get_feature_vector", optional=bool(passed_features))
        if return_type in VALUE_TYPES and not passed_features:
            values = self._read_values(
                [given], allow_missing, timeout, bool(transform), bool(on_demand_features)
            )
            if values is not None:
                return _returned(values, return_type, batch=False, width=len(values[0]))
        rows, names = self._read_vectors(
            [given or {}],
            [passed_features] if passed_features else None,
            allow_missing,
            timeout,
            request_parameters,
            bool(transform),
            bool(on_demand_features),
            transformation_context,
        )
        return _vectors(rows, names, return_type, batch=False)

    def get_feature_vectors(
        self,
        serving_keys: Sequence[Mapping[str, Any]] | None = None,
        passed_features: Sequence[Mapping[str, Any] | None] | None = None,
        external: bool | None = None,
        return_type: str = "list",
        allow_missing: bool = False,
        force_rest_client: bool = False,
        force_sql_client: bool = False,
        transform: bool | None = True,
        on_demand_features: bool | None = True,
        request_parameters: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
        transformation_context: Mapping[str, Any] | None = None,
        logging_data: bool = False,
        n_processes: int | None = None,
        timeout: float | None = None,
        entry: Sequence[Mapping[str, Any]] | None = None,
    ) -> Any:
        """Reads one feature vector per entry, in the order of the entries: a
        list of lists, a two-dimensional array, or a DataFrame with a row per
        entry. The arguments are those of `get_feature_vector`, and the
        aggregation windows of all entries end at one instant.
        `passed_features` is a list with a dict or None for each entry.
        `request_parameters` is one dict for every entry or a list with one
        for each.

        Tables read by primary key take one request per `batch_size` rows of
        the connection, all sent at once, and an aggregate with an entity key
        of one column one statement for many entities. A collect is read entity by entity. A transformation
        function in arrow mode is called once with all vectors, one in python
        mode once for each, and one in pandas mode once for each with Series
        of one value, as in Hopsworks.
        """
        refuse("get_feature_vectors", force_sql_client=force_sql_client, logging_data=logging_data)
        _check(return_type, VECTOR_TYPES)
        given = _alias(serving_keys, entry, "get_feature_vectors", optional=bool(passed_features))
        passed = [each or {} for each in passed_features] if passed_features else None
        entries = [{} for _ in passed or ()] if given is None else list(given)
        if passed is not None and len(passed) != len(entries):
            raise errors.EntryError(
                f"passed_features has one dict for each entry: {len(passed)} were given for "
                f"{len(entries)} entries"
            )
        if return_type in VALUE_TYPES and not passed:
            values = self._read_values(
                entries, allow_missing, timeout, bool(transform), bool(on_demand_features)
            )
            if values is not None:
                return _returned(values, return_type, batch=True, width=len(values[0]))
        rows, names = self._read_vectors(
            entries,
            passed,
            allow_missing,
            timeout,
            request_parameters,
            bool(transform),
            bool(on_demand_features),
            transformation_context,
        )
        return _vectors(rows, names, return_type, batch=True)

    async def get_feature_vector_async(self, **kwargs: Any) -> Any:
        """`get_feature_vector` in a thread, so that the event loop goes on
        while it waits for the server."""
        return await asyncio.to_thread(self.get_feature_vector, **kwargs)

    async def get_feature_vectors_async(self, **kwargs: Any) -> Any:
        """`get_feature_vectors` in a thread: see `get_feature_vector_async`."""
        return await asyncio.to_thread(self.get_feature_vectors, **kwargs)

    def get_inference_helper(
        self,
        serving_keys: Mapping[str, Any] | None = None,
        external: bool | None = None,
        return_type: str = "pandas",
        force_rest_client: bool = False,
        force_sql_client: bool = False,
        entry: Mapping[str, Any] | None = None,
        *,
        timeout: float | None = None,
    ) -> Any:
        """Reads the inference helper columns of one entry: a DataFrame of one
        row, or with `return_type="dict"` a dict. A helper whose row does not
        exist is None. `timeout` is that of `get_feature_vector`."""
        refuse("get_inference_helper", force_sql_client=force_sql_client)
        given = _alias(serving_keys, entry, "get_inference_helper")
        rows = self._read_helpers([given], return_type, timeout)
        return rows[0] if return_type == "dict" else rows

    def get_inference_helpers(
        self,
        serving_keys: Sequence[Mapping[str, Any]] | None = None,
        external: bool | None = None,
        return_type: str = "pandas",
        force_sql_client: bool = False,
        force_rest_client: bool = False,
        entry: Sequence[Mapping[str, Any]] | None = None,
        *,
        timeout: float | None = None,
    ) -> Any:
        """Reads the inference helper columns of each entry: a DataFrame with a
        row per entry, or with `return_type="dict"` a list of dicts. `timeout`
        is that of `get_feature_vector`."""
        refuse("get_inference_helpers", force_sql_client=force_sql_client)
        given = _alias(serving_keys, entry, "get_inference_helpers")
        return self._read_helpers(list(given), return_type, timeout)

    def _read_helpers(
        self, entries: list[Mapping[str, Any]], return_type: str, timeout: float | None
    ) -> Any:
        _check(return_type, HELPER_TYPES)
        plan = self._helper_plan()
        rows: list[dict[str, Any]] = []
        if entries:
            rows = plan.read(
                self._online_connection(), entries, allow_missing=True, timeout=timeout
            )
        return rows if return_type == "dict" else _frame(rows, plan.features, return_type)

    # Functions on data the caller has.

    def compute_on_demand_features(
        self,
        feature_vector: Any = None,
        request_parameters: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
        transformation_context: Mapping[str, Any] | None = None,
        return_type: str | None = None,
        n_processes: int | None = None,
    ) -> Any:
        """Computes the on-demand features of feature vectors that were read
        with `transform=False` and `on_demand_features=False`, and returns the
        vectors with them.

        `feature_vector` is one vector, a list of vectors, or a DataFrame, and
        None for a view whose features are all on-demand. The result has the
        same form unless `return_type` says otherwise; that of a single vector
        is a single vector. The columns of a DataFrame are found by name, and
        the result has the features of the view in their order."""
        if not self._transformations.on_demand_functions:
            warnings.warn(
                "Feature view does not have any on-demand features. Returning input feature "
                "vectors.",
                stacklevel=2,
            )
            return feature_vector
        if feature_vector is None:
            several = isinstance(request_parameters, Sequence)
            rows: list[dict[str, Any]] = [{} for _ in request_parameters] if several else [{}]
            form, names = "list", []
        else:
            names = self._vector_names()
            rows, form, several = _rows_of(
                feature_vector, names, self.labels, self._collected(), request_parameters
            )
        return self._computed(
            self._transformations,
            rows,
            names,
            return_type or form,
            several,
            request_parameters=request_parameters,
            context=transformation_context,
            transform=False,
        )

    def transform(
        self,
        feature_vector: Any,
        external: bool | None = None,
        transformation_context: Mapping[str, Any] | None = None,
        return_type: str | None = None,
        n_processes: int | None = None,
    ) -> Any:
        """Applies the model-dependent functions to feature vectors that were
        read with `transform=False`: they hold the on-demand features. See
        `compute_on_demand_features` for their form."""
        if not self._transformations.transformation_functions:
            warnings.warn(
                "Feature view does not have any attached model-dependent transformations. "
                "Returning input feature vectors.",
                stacklevel=2,
            )
            return feature_vector
        names = self._transformations.columns(self._vector_names(), transform=False)
        rows, form, several = _rows_of(feature_vector, names, self.labels, self._collected())
        return self._computed(
            self._bound_functions(),
            rows,
            names,
            return_type or form,
            several,
            context=transformation_context,
            on_demand=False,
        )

    def _collected(self) -> frozenset[str]:
        return frozenset(f.name for f in self.resolved.features if f.kind == COLLECT)

    @staticmethod
    def _computed(
        functions: Transformations,
        rows: list[dict[str, Any]],
        names: list[str],
        return_type: str,
        several: bool,
        *,
        context: Mapping[str, Any] | None,
        request_parameters: Any = None,
        transform: bool = True,
        on_demand: bool = True,
    ) -> Any:
        _check(return_type, VECTOR_TYPES)
        rows = functions.apply_rows(
            rows,
            request_parameters=request_parameters,
            context=context,
            transform=transform,
            on_demand=on_demand,
        )
        columns = functions.columns(names, transform=transform, on_demand=on_demand)
        rows = [{name: row[name] for name in columns} for row in rows]
        return _vectors(rows, columns, return_type, batch=several)

    def execute_odts(
        self,
        data: Any,
        online: bool | None = None,
        transformation_context: Mapping[str, Any] | None = None,
        request_parameters: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
        n_processes: int | None = None,
    ) -> Any:
        """Applies the on-demand functions to `data`, for testing them: a dict,
        a list of dicts or a DataFrame with the inputs of the functions. What
        is returned is of the same type, with the outputs added and the
        dropped features left out. `online` chooses the form of a function in
        default mode; without it dicts are online data and DataFrames are not.
        """
        return self._execute(
            self._transformations,
            ON_DEMAND,
            data,
            online,
            transformation_context,
            request_parameters,
        )

    def execute_mdts(
        self,
        data: Any,
        online: bool | None = None,
        transformation_context: Mapping[str, Any] | None = None,
        request_parameters: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
        n_processes: int | None = None,
    ) -> Any:
        """Applies the model-dependent functions to `data`, with the statistics
        that a read has: see `execute_odts`."""
        return self._execute(
            self._bound_functions(),
            MODEL_DEPENDENT,
            data,
            online,
            transformation_context,
            request_parameters,
        )

    @staticmethod
    def _execute(
        functions: Transformations,
        kind: str,
        data: Any,
        online: bool | None,
        context: Mapping[str, Any] | None,
        request_parameters: Any,
    ) -> Any:
        if online is None:
            online = isinstance(data, (Mapping, list))
        return functions.execute(
            kind, data, online=online, context=context, request_parameters=request_parameters
        )

    def scan_vectors(
        self,
        serving_keys: Mapping[str, Any] | None = None,
        limit: int | None = None,
        return_type: str = "pandas",
        *,
        timeout: float | None = None,
    ) -> Any:
        """Reads the most recent rows of one entity, as a DataFrame or with
        `return_type="list"` as a list of dicts.

        Of a view with one collected table these are the rows that
        `get_feature_vector` folds into the collected feature, in the same
        order, with the columns of the table's primary key and the collected
        fields under their own names; `limit` keeps the most recent of them.
        Of a view of one table without joins, whose primary key ends in its
        event time and has an ordered index, these are the `limit` most recent
        rows of the entity as feature vectors, newest first.

        `serving_keys` gives the entity key: the primary key without the order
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
            _alias(serving_keys, None, "scan_vectors"),
            limit,
            timeout,
        )
        return rows if return_type == "list" else _frame(rows, names, return_type)


def _alias(serving_keys: Any, entry: Any, method: str, optional: bool = False) -> Any:
    """Ported from FeatureView._resolve_serving_keys."""
    if entry is not None:
        if serving_keys is not None:
            raise TypeError(
                f"{method}() received both serving_keys and entry, which name the same argument"
            )
        warnings.warn(
            f"`entry` is deprecated in {method}(). Use `serving_keys` instead; it takes the same "
            "value.",
            DeprecationWarning,
            stacklevel=3,
        )
        serving_keys = entry
    if serving_keys is None and not optional:
        raise TypeError(f"{method}() needs serving_keys: the values of the serving keys")
    return serving_keys


def _rows_of(
    data: Any,
    names: Sequence[str],
    labels: Collection[str],
    collected: Collection[str],
    request_parameters: Any = None,
) -> tuple[list[dict[str, Any]], str, bool]:
    """Feature vectors of the features `names` as dicts, the return type that
    has their form, and whether they are several: not for one vector and not
    for a DataFrame of one row. A DataFrame can have further columns, for the
    functions to read, and lack those that every row has a request parameter
    for.
    Ported from VectorServer._check_feature_vectors_type_and_convert_to_dict."""
    module = type(data).__module__.partition(".")[0]
    if module == "pandas":
        rows = [
            {name: None if _is_nan(value) else value for name, value in row.items()}
            for row in data.to_dict(orient="records")
        ]
        rows = _named_rows(rows, data.columns, names, labels, request_parameters)
        return rows, "pandas", len(rows) != 1
    if module == "polars":
        rows = data.to_dicts()
        rows = _named_rows(rows, data.columns, names, labels, request_parameters)
        return rows, "polars", len(rows) != 1
    if module == "numpy":
        data = data.tolist()
    if not isinstance(data, (list, tuple)):
        raise errors.FeatureViewError(
            "a feature vector is a list of values, a list of such lists, or a DataFrame, not "
            f"{type(data).__name__}"
        )
    several = bool(data) and all(isinstance(each, (list, tuple)) for each in data)
    if several and len(data) == len(names) and collected.issuperset(names):
        # One vector of collected features, each a list of dicts.
        several = not all(isinstance(row, Mapping) for each in data for row in each)
    vectors = data if several else [data]
    for vector in vectors:
        if len(vector) != len(names):
            raise errors.FeatureViewError(
                f"a feature vector has {len(vector)} values where the features are {list(names)}"
            )
    return [dict(zip(names, vector)) for vector in vectors], "list", several


def _named_rows(
    rows: list[dict[str, Any]],
    columns: Sequence[str],
    names: Sequence[str],
    labels: Collection[str],
    request_parameters: Any,
) -> list[dict[str, Any]]:
    parameters = request_parameters or {}
    if isinstance(parameters, Mapping):
        parameters = [parameters]
    missing = [
        name
        for name in names
        if name not in columns and not all(name in given for given in parameters)
    ]
    if missing:
        raise errors.FeatureViewError(
            f"the DataFrame has no columns for the features {missing}; it has {list(columns)}"
        )
    order = [*names, *(name for name in columns if name not in names and name not in labels)]
    return [{name: row.get(name) for name in order} for row in rows]


def _is_nan(value: Any) -> bool:
    # NaN, NaT and pandas.NA: what a DataFrame has for a missing value.
    return type(value).__name__ in ("NaTType", "NAType") or (
        isinstance(value, float) and math.isnan(value)
    )


def _check(return_type: str, allowed: Sequence[str]) -> None:
    if return_type not in allowed:
        raise ValueError(f"return_type is one of {', '.join(allowed)}, not {return_type!r}")


def _frame(rows: list[dict[str, Any]], names: Sequence[str], return_type: str) -> Any:
    columns = list(rows[0]) if rows else list(names)
    if return_type == "pandas":
        import pandas

        frame = pandas.DataFrame(rows, columns=columns)
        for name in columns:
            if frame[name].dtype.kind != "f":
                continue
            # pandas makes doubles of integers beside a missing value.
            values = [row.get(name) for row in rows]
            whole = [value for value in values if value is not None]
            if all(type(value) is int for value in whole) and any(
                abs(value) > 2**53 for value in whole
            ):
                frame[name] = pandas.Series(
                    values, dtype="UInt64" if max(whole) >= 2**63 else "Int64", index=frame.index
                )
        return frame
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
    try:
        values = [[*map(row.__getitem__, columns)] for row in rows]
    except KeyError:
        values = [[row.get(name) for name in columns] for row in rows]
    return _returned(values, return_type, batch, len(columns))


def _returned(values: list[list[Any]], return_type: str, batch: bool, width: int) -> Any:
    """Vectors of `width` values as a list or an array. Without `batch` there is one, returned
    by itself."""
    if return_type == "list":
        return values if batch else values[0]
    import numpy

    if _numbers(values):
        array = numpy.array(values)
    else:
        # Cell by cell: NumPy would turn numbers beside a string into strings,
        # read a collected feature, a list of dicts, as further dimensions,
        # and refuse lists of different lengths.
        array = numpy.empty((len(values), width), dtype=object)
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
