# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""A feature view: a query over tables with the roles of its features."""

from __future__ import annotations

import contextlib
import copy
import json
import os
import uuid
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from hops import errors
from hops._feature_view_offline import FeatureViewOffline
from hops._feature_view_online import FeatureViewOnline
from hops.query import Query
from hops.resolve import AliasConvention, resolve, serving_keys
from hops.sql.model import COLUMN, ResolvedFeature, ResolvedQuery, ServingKey
from hops.transformation import TransformationFunction, Transformations, TransformedFeature
from hops.udf import Udf

if TYPE_CHECKING:
    from hops.connection import Connection

FORMAT_VERSION = 2
# Version 1 has no transformation functions and no statistics.
READABLE_VERSIONS = (1, 2)


def _own_copy(query: Query) -> Query:
    """A copy of `query` that calls on the given query, and on the queries
    joined in it, do not change. Tables, features and filters are shared:
    nothing changes those in place."""
    copied = copy.copy(query)
    copied._left_features = list(query._left_features)
    copied._joins = []
    for join in query._joins:
        joined = copy.copy(join)
        joined._query = _own_copy(join._query)
        joined._on = list(join._on)
        joined._left_on = list(join._left_on)
        joined._right_on = list(join._right_on)
        copied._joins.append(joined)
    if query._aggregate is not None:
        copied._aggregate = {key: list(names) for key, names in query._aggregate.items()}
    return copied


class FeatureView(FeatureViewOnline, FeatureViewOffline):
    """A query, and which of its features are labels and helper columns.

    The features of the view are the outputs of the query, in its order, under
    their output names (with join prefixes). `labels` are read for training and
    never served. `inference_helper_columns` are served only on request and are
    not part of a feature vector. `training_helper_columns` are read for
    training only on request and are not part of a feature vector.

    `transformation_functions` are the model-dependent functions of the view
    and `on_demand_functions` its on-demand ones, each made with `hops.udf`.
    They are applied to every read, to feature vectors and to batch and
    training data alike: see `hops.transformation.Transformations`.

    The query is copied and resolved when the view is made, so a view that
    exists is one whose statements can be generated, and it stays the view of
    the query as it was then: what is done to that query afterwards does not
    reach the view, its reads or the file it is saved to. Raises
    `hops.errors.QueryError` for a query that does not resolve,
    `hops.errors.FeatureViewError` for a role given to a name that is not a
    feature of the query, and `hops.errors.TransformationError`, which is one
    of those, for functions that cannot work on the view.
    """

    def __init__(
        self,
        name: str,
        version: int,
        query: Query,
        *,
        labels: Sequence[str] = (),
        inference_helper_columns: Sequence[str] = (),
        training_helper_columns: Sequence[str] = (),
        transformation_functions: Sequence[Udf] = (),
        on_demand_functions: Sequence[Udf] = (),
        description: str = "",
        connection: Connection | None = None,
    ):
        if not name or not isinstance(name, str):
            raise errors.FeatureViewError("a feature view needs a name")
        if not isinstance(version, int) or isinstance(version, bool) or version < 1:
            raise errors.FeatureViewError("a feature view's version is a positive integer")
        self._name = name
        self._version = version
        self._description = description
        self._connection = connection
        # The given query is resolved, not the copy: a feature in a filter can
        # name the join it was taken from, and does so by the object.
        self._resolved = resolve(query, AliasConvention.PERSISTED)
        self._query = _own_copy(query)
        by_name = {feature.name: feature for feature in self._resolved.features}

        roles = {
            "label": tuple(labels),
            "inference helper column": tuple(inference_helper_columns),
            "training helper column": tuple(training_helper_columns),
        }
        seen: dict[str, str] = {}
        for role, names in roles.items():
            for feature_name in names:
                feature = by_name.get(feature_name)
                if feature is None:
                    raise errors.FeatureViewError(
                        f"{role} {feature_name!r} is not a feature of the query; "
                        f"its features are {sorted(by_name)}"
                    )
                if feature.kind != COLUMN:
                    # Ported from TrainingDatasetController (COLLECT_ON_LABEL): a
                    # collected or aggregated value is computed per read and has
                    # no stored value to learn from or to help with.
                    raise errors.FeatureViewError(
                        f"{role} {feature_name!r} is a collected or aggregated feature"
                    )
                if feature_name in seen:
                    raise errors.FeatureViewError(
                        f"{feature_name!r} is given as {seen[feature_name]} and as {role}"
                    )
                seen[feature_name] = role
        self._labels = roles["label"]
        self._inference_helper_columns = roles["inference helper column"]
        self._training_helper_columns = roles["training helper column"]

        label_names = set(self._labels)
        label_only = [
            node.id
            for node in self._resolved.nodes
            if node.outputs and all(output.name in label_names for output in node.outputs)
        ]
        self._serving_keys = serving_keys(self._resolved, label_only)
        self._transformations = Transformations(
            {feature.name: feature.type for feature in self._resolved.features},
            labels=self._labels,
            inference_helper_columns=self._inference_helper_columns,
            training_helper_columns=self._training_helper_columns,
            transformation_functions=transformation_functions,
            on_demand_functions=on_demand_functions,
        )

    @property
    def name(self) -> str:
        return self._name

    @property
    def version(self) -> int:
        return self._version

    @property
    def description(self) -> str:
        return self._description

    @property
    def connection(self) -> Connection | None:
        return self._connection

    @property
    def query(self) -> Query:
        """The query of the view as it was when the view was made, as a copy:
        changing it does not change the view."""
        return _own_copy(self._query)

    @property
    def resolved(self) -> ResolvedQuery:
        """The query resolved with the alias convention of a stored view."""
        return self._resolved

    @property
    def features(self) -> tuple[ResolvedFeature, ...]:
        """Every feature of the view, labels and helper columns included."""
        return self._resolved.features

    @property
    def labels(self) -> tuple[str, ...]:
        return self._labels

    @property
    def inference_helper_columns(self) -> tuple[str, ...]:
        return self._inference_helper_columns

    @property
    def training_helper_columns(self) -> tuple[str, ...]:
        return self._training_helper_columns

    @property
    def vector_features(self) -> tuple[ResolvedFeature, ...]:
        """The features of a feature vector, in order: every feature that is
        neither a label nor a helper column."""
        excluded = {*self._labels, *self._inference_helper_columns, *self._training_helper_columns}
        return tuple(feature for feature in self.features if feature.name not in excluded)

    @property
    def serving_keys(self) -> tuple[ServingKey, ...]:
        return self._serving_keys

    @property
    def transformation_functions(self) -> tuple[TransformationFunction, ...]:
        """The model-dependent functions, in the order given, each with the
        names of its outputs."""
        return self._transformations.transformation_functions

    @property
    def on_demand_functions(self) -> tuple[TransformationFunction, ...]:
        """The on-demand functions, in the order given, each with the names
        of its outputs."""
        return self._transformations.on_demand_functions

    @property
    def request_parameters(self) -> tuple[str, ...]:
        """The inputs of the functions that an online read takes from its
        `request_parameters`: those that are no feature of a vector, no
        inference helper column and no output of a function."""
        return self._transformations.request_parameters

    @property
    def transformed_features(self) -> tuple[TransformedFeature, ...]:
        """The features of a feature vector after transformation, in order,
        with their types: `vector_features` for a view without functions."""
        return self._transformations.features([feature.name for feature in self.vector_features])

    @property
    def statistics(self) -> dict[str, dict[str, Any]]:
        """The statistics that the model-dependent functions read, by feature.
        Empty until they are fitted, or set here from a dict such as
        `{"amount": {"mean": 3.0, "std_dev": 1.5}}`."""
        return self._transformations.statistics

    @statistics.setter
    def statistics(self, statistics: Mapping[str, Mapping[str, Any]] | None) -> None:
        self._transformations.statistics = statistics

    def fit_statistics(self, data: Any) -> dict[str, dict[str, Any]]:
        """Computes the statistics that the model-dependent functions read
        from training rows, keeps them for every later read and returns them.

        `data` is a pyarrow Table, a pandas or polars DataFrame or a list of
        dicts with the features as a read with `transformed=False` gives them,
        and with the labels when a function reads statistics of one.
        `train_test_split` and `train_validation_test_split` do this with
        their training part when no statistics are there yet.
        `hops.transformation.compute_statistics` says what is computed.
        """
        return self._transformations.fit(data)

    def to_dict(self) -> dict[str, Any]:
        """A JSON document of the view that `from_dict` reads back.

        A transformation function is in it as the text of its definition with
        the import statements it uses, its mode, the features it is bound to,
        the features it drops and the names and types of its outputs; the
        fitted statistics are in it as they are, and so are the snapshots of
        the last training read (`training_snapshots`). Raises
        `hops.errors.TransformationError` for a function that cannot be
        rebuilt from its text: see `Udf.source`.
        """
        return {
            "formatVersion": FORMAT_VERSION,
            "name": self._name,
            "version": self._version,
            "description": self._description,
            "query": self._query.to_dict(),
            "labels": list(self._labels),
            "inferenceHelperColumns": list(self._inference_helper_columns),
            "trainingHelperColumns": list(self._training_helper_columns),
            "transformationFunctions": [
                function.to_dict() for function in self.transformation_functions
            ],
            "onDemandFunctions": [function.to_dict() for function in self.on_demand_functions],
            "statistics": self.statistics,
            "trainingSnapshots": [
                {"database": database, "table": table, "snapshot": snapshot}
                for (database, table), snapshot in self.training_snapshots.items()
            ],
        }

    @classmethod
    def from_dict(
        cls, value: Mapping[str, Any], *, connection: Connection | None = None
    ) -> FeatureView:
        """The view of a document of `to_dict`.

        This executes the code the document holds for the transformation
        functions of the view: their import statements, with what the imported
        modules do when they load, and their definitions. A document is to be
        trusted like code, and one from a source that is not trusted must not
        be loaded.
        """
        if value.get("formatVersion") not in READABLE_VERSIONS:
            raise errors.FeatureViewError(
                f"cannot read a feature view of format version {value.get('formatVersion')!r}"
            )
        view = cls(
            value["name"],
            value["version"],
            Query.from_dict(value["query"], connection=connection),
            labels=value.get("labels", ()),
            inference_helper_columns=value.get("inferenceHelperColumns", ()),
            training_helper_columns=value.get("trainingHelperColumns", ()),
            transformation_functions=[
                Udf.from_dict(function) for function in value.get("transformationFunctions", ())
            ],
            on_demand_functions=[
                Udf.from_dict(function) for function in value.get("onDemandFunctions", ())
            ],
            description=value.get("description", ""),
            connection=connection,
        )
        view.statistics = value.get("statistics")
        view._training_snapshots = {
            (each["database"], each["table"]): each["snapshot"]
            for each in value.get("trainingSnapshots", ())
        }
        return view

    def save(self, path: str | os.PathLike[str]) -> None:
        """Writes the view to `path` as the JSON of `to_dict`, for
        `Connection.load_feature_view` to read where the view is served.

        A file at `path` is replaced. The file is written under another name
        beside it and then renamed, so that a reader finds the old file or the
        whole new one. Raises, before anything is written, TypeError for a
        filter value or a statistic that has no JSON form and
        `hops.errors.TransformationError` for a transformation function that
        cannot be saved."""
        text = json.dumps(self.to_dict(), indent=2) + "\n"
        path = os.fspath(path)
        temporary = f"{path}.{uuid.uuid4().hex}.tmp"
        try:
            with open(temporary, "x", encoding="utf-8") as file:
                file.write(text)
                file.flush()
                os.fsync(file.fileno())
            os.replace(temporary, path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(temporary)
            raise

    def __repr__(self) -> str:
        return f"FeatureView({self._name}, version {self._version})"
