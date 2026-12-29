# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""A feature view: a query over tables with the roles of its features."""

from __future__ import annotations

import contextlib
import copy
import json
import os
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from hops import errors, training_dataset
from hops._feature_view_offline import FeatureViewOffline
from hops._feature_view_online import FeatureViewOnline
from hops._unsupported import add_unsupported, refuse, reject_unknown
from hops.query import Query
from hops.registry import Registry, write_document
from hops.resolve import AliasConvention, FilterScope, resolve, serving_keys
from hops.sql.model import COLUMN, ResolvedFeature, ResolvedQuery, ServingKey
from hops.training_dataset import TrainingDataset, TrainingDatasetFeature
from hops.transformation import (
    TransformationFunction,
    TransformationGraph,
    Transformations,
    TransformedFeature,
)
from hops.udf import Udf

if TYPE_CHECKING:
    from hops.connection import Connection
    from hops.feature import Feature

FORMAT_VERSION = 3
# Version 1 has no transformation functions and no statistics, and version 2 no
# training datasets.
READABLE_VERSIONS = (1, 2, 3)


def check_format(document: Mapping[str, Any]) -> None:
    if document.get("formatVersion") not in READABLE_VERSIONS:
        raise errors.FeatureViewError(
            f"cannot read a feature view of format version {document.get('formatVersion')!r}"
        )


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


@add_unsupported
class FeatureView(FeatureViewOnline, FeatureViewOffline):
    """A query, and which of its features are labels and helper columns.

    The features of the view are the outputs of the query, in its order, under
    their output names (with join prefixes). `labels` are read for training and
    never served. `inference_helper_columns` are served only on request and are
    not part of a feature vector. `training_helper_columns` are read for
    training only on request and are not part of a feature vector.

    The methods and properties are those of the feature view of Hopsworks,
    with the same arguments. The ones that need a service of Hopsworks raise
    `hops.errors.NotSupportedError`. Views are made with
    `Connection.create_feature_view`. A transformation function of the view is
    also read by its name, `view["name"]` or `view.name`.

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
        query: Query,
        version: int = 1,
        *,
        labels: Sequence[str] = (),
        inference_helper_columns: Sequence[str] = (),
        training_helper_columns: Sequence[str] = (),
        transformation_functions: Sequence[Udf | TransformationFunction] = (),
        on_demand_functions: Sequence[Udf | TransformationFunction] = (),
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
        self._filter_scope = FilterScope(self._query, query)
        # Set for a view that is kept in a registry.
        self._registry: Registry | None = None
        self._registry_id: str | None = None
        self._datasets: dict[int, TrainingDataset] = {}
        # The functions with the statistics of the training dataset version
        # that was chosen for feature vectors, and for batch data.
        self._serving_functions: Transformations | None = None
        self._batch_functions: Transformations | None = None
        self._serving_version: int | None = None
        self._batch_version: int | None = None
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

    @description.setter
    def description(self, description: str) -> None:
        self._description = description or ""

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

    def _feature_schema(self) -> list[TrainingDatasetFeature]:
        return [
            TrainingDatasetFeature(
                feature.name,
                feature.type,
                index,
                label=feature.name in self._labels,
                inference_helper_column=feature.name in self._inference_helper_columns,
                training_helper_column=feature.name in self._training_helper_columns,
            )
            for index, feature in enumerate(self._resolved.features)
        ]

    @property
    def features(self) -> list[TrainingDatasetFeature]:
        """Every feature of the view, labels and helper columns included, as
        they are read: before transformation."""
        return self._feature_schema()

    @property
    def schema(self) -> list[TrainingDatasetFeature]:
        """The same as `features`."""
        return self._feature_schema()

    def get_feature(self, name: str) -> Feature:
        """A feature of the query by its name, for an `extra_filter`. Raises
        `hops.errors.FeatureNotFoundError` for one that is not selected."""
        return self._query.get_feature(name)

    @property
    def labels(self) -> list[str]:
        return list(self._labels)

    @property
    def inference_helper_columns(self) -> list[str]:
        return list(self._inference_helper_columns)

    @property
    def training_helper_columns(self) -> list[str]:
        return list(self._training_helper_columns)

    @property
    def vector_features(self) -> list[ResolvedFeature]:
        """The features of a feature vector before transformation, in order:
        every feature that is neither a label nor a helper column."""
        excluded = {*self._labels, *self._inference_helper_columns, *self._training_helper_columns}
        return [feature for feature in self._resolved.features if feature.name not in excluded]

    def _vector_names(self) -> list[str]:
        return [feature.name for feature in self.vector_features]

    @property
    def serving_keys(self) -> list[ServingKey]:
        return list(self._serving_keys)

    @property
    def primary_keys(self) -> set[str]:
        """The names of the serving keys that an online read takes."""
        return {key.required_serving_key for key in self._serving_keys}

    @property
    def transformation_functions(self) -> list[TransformationFunction]:
        """The model-dependent functions in the order of their first output
        names, each with the names of its outputs."""
        return list(self._transformations.transformation_functions)

    @property
    def on_demand_functions(self) -> list[TransformationFunction]:
        """The on-demand functions, in the order given, each with the names
        of its outputs."""
        return list(self._transformations.on_demand_functions)

    @property
    def model_dependent_transformations(self) -> dict[str, Callable[..., Any]]:
        """The model-dependent functions as functions of values, for testing
        them, by the name of their first output. They have the statistics that
        a read has."""
        functions = self._bound_functions(warn=False)
        return {
            (function.output_names or (function.name,))[0]: functions.callable(function)
            for function in functions.transformation_functions
        }

    @property
    def on_demand_transformations(self) -> dict[str, Callable[..., Any]]:
        """The on-demand functions as functions of values, by their name."""
        functions = self._transformations
        return {
            function.name: functions.callable(function)
            for function in functions.on_demand_functions
        }

    @property
    def request_parameters(self) -> list[str]:
        """The inputs of the functions that an online read takes from its
        `request_parameters`: those that are no feature of a vector, no
        inference helper column and no output of a function."""
        return list(self._transformations.request_parameters)

    @property
    def transformed_features(self) -> list[TransformedFeature]:
        """The features of a feature vector after transformation, in order,
        with their types: `vector_features` for a view without functions. The
        outputs of `one_hot_encoder` are known once there is a training
        dataset version."""
        return list(self._bound_functions(warn=False).features(self._vector_names()))

    @property
    def logging_enabled(self) -> bool:
        return False

    @property
    def max_feature_age(self) -> None:
        return None

    @property
    def missing_mandatory_tags(self) -> list[Any]:
        return []

    def __getitem__(self, name: str) -> Udf:
        if not isinstance(name, str):
            raise TypeError(
                f"Expected type `str`, got `{type(name)}`. Transformations are accessible by name."
            )
        transformations = self._transformations
        found = [
            function.udf
            for function in (
                *transformations.transformation_functions,
                *transformations.on_demand_functions,
            )
            if function.name == name
        ]
        if len(found) != 1:
            raise KeyError(f"'FeatureView' object has no transformation function called '{name}'.")
        return found[0]

    def __getattr__(self, name: str) -> Any:
        # Copying probes names before there are attributes.
        if "_transformations" in self.__dict__:
            try:
                return self[name]
            except KeyError:
                pass
        raise AttributeError(f"'FeatureView' object has no attribute '{name}'.")

    def visualize_transformations(
        self, kind: str = "all", mode: str = "auto", orient: str = "LR"
    ) -> None:
        """Prints the transformation functions in the order they run, or shows
        them as a Mermaid flowchart in a notebook. `kind` is `"all"`,
        `"on_demand"` or `"model_dependent"`, `mode` `"auto"`, `"text"` or
        `"mermaid"`, and `orient` the direction of the flowchart."""
        kinds = ("all", "on_demand", "model_dependent")
        if kind not in kinds:
            raise ValueError(f"Invalid kind '{kind}'. Must be one of {kinds}.")
        sections: list[tuple[str, TransformationGraph]] = []
        if kind != "on_demand":
            sections.append(
                ("Model-Dependent Transformations", self._transformations.model_dependent_graph)
            )
        if kind != "model_dependent":
            sections.append(("On-Demand Transformations", self._transformations.on_demand_graph))
        sections = [(title, graph) for title, graph in sections if len(graph)]
        if not sections:
            print("No transformation functions attached to this feature view.")
        for title, graph in sections:
            print(title)
            graph.show(mode, orient)

    # Statistics and the versions they come from.

    @property
    def statistics(self) -> dict[str, dict[str, Any]]:
        """The statistics that the model-dependent functions read when a
        feature vector is read, by feature: those of the training dataset
        version that `init_serving` chose, those set here, or those of
        version 1. Set them from a dict such as
        `{"amount": {"mean": 3.0, "std_dev": 1.5}}`: every read uses them
        then, of training data too, until a version is chosen."""
        return self._bound_functions(warn=False).statistics

    @statistics.setter
    def statistics(self, statistics: Mapping[str, Mapping[str, Any]] | None) -> None:
        self._transformations.statistics = statistics
        self._serving_functions = self._batch_functions = None
        self._serving_version = self._batch_version = None

    def fit_statistics(self, data: Any) -> dict[str, dict[str, Any]]:
        """Computes the statistics that the model-dependent functions read
        from training rows, sets them as `statistics` and returns them.

        `data` is a pyarrow Table, a pandas or polars DataFrame or a list of
        dicts with the features as a read with `transformed=False` gives them,
        and with the labels when a function reads statistics of one. A read of
        training data does this by itself for the version it makes.
        `hops.transformation.compute_statistics` says what is computed.
        """
        self.statistics = self._transformations.bound(None).fit(data)
        return self.statistics

    def init_serving(
        self,
        training_dataset_version: int | None = None,
        external: bool | None = None,
        options: Mapping[str, Any] | None = None,
        init_sql_client: bool | None = None,
        init_rest_client: bool = False,
        reset_rest_client: bool = False,
        config_rest_client: Mapping[str, Any] | None = None,
        default_client: str | None = None,
        feature_logger: Any = None,
        n_processes: int | None = None,
        **kwargs: Any,
    ) -> None:
        """Prepares the view for online reads: compiles its reads, and chooses
        the training dataset version whose statistics the transformation
        functions use, for batch data too.

        Without a version, and when a function reads statistics and none were
        set by hand, version 1 is used and a `hops.errors.VersionWarning` says
        so. Choosing a version ends the use of statistics that were set by
        hand. The arguments that choose and configure clients of Hopsworks have
        no effect."""
        reject_unknown(
            "init_serving",
            kwargs,
            ("init_online_store_sql_client", "init_online_store_rest_client"),
        )
        refuse("init_serving", feature_logger=feature_logger)
        self._compile()
        functions, version = self._functions_of(training_dataset_version, "initialise serving")
        self._serving_functions = self._batch_functions = functions
        self._serving_version = self._batch_version = version
        if version is not None:
            self._transformations.statistics = None

    def init_batch_scoring(
        self, training_dataset_version: int | None = None, n_processes: int | None = None
    ) -> None:
        """Chooses the training dataset version whose statistics the
        transformation functions use for batch data; other reads keep theirs.
        Without one, see `init_serving`."""
        self._batch_functions, self._batch_version = self._functions_of(
            training_dataset_version, "initialise batch scoring"
        )

    def _functions_of(
        self, version: int | None, purpose: str
    ) -> tuple[Transformations, int | None]:
        functions = self._transformations
        if version is None:
            if not functions.statistics_features or functions.statistics:
                return functions, None
            errors.warn_version(
                f"No training dataset version was provided to {purpose}. Defaulting to version 1."
            )
            version = 1
        return functions.bound(self._training_dataset(version).statistics), version

    def _bound_functions(self, batch: bool = False, warn: bool = True) -> Transformations:
        """The functions as a read uses them. Without a version that was
        chosen, one is chosen here, as `init_serving` does; while there is
        none, the functions have no statistics and raise when they run."""
        chosen = self._batch_functions if batch else self._serving_functions
        if chosen is not None:
            return chosen
        functions = self._transformations
        if functions.statistics_features and not functions.statistics:
            if 1 not in self._training_datasets():
                return functions
            if not warn:
                return functions.bound(self._training_dataset(1).statistics)
        if batch:
            self.init_batch_scoring()
            return self._batch_functions
        self._serving_functions, self._serving_version = self._functions_of(
            None, "initialise serving"
        )
        return self._serving_functions

    @property
    def training_snapshots(self) -> dict[tuple[str, str], int | None]:
        """The Iceberg snapshot of each table at the training dataset version
        that was made or read last, by (database, table) of RonDB; empty before
        the first."""
        version = self.get_last_accessed_training_dataset()
        dataset = None if version is None else self._training_datasets().get(version)
        return dict(dataset.snapshots or {}) if dataset else {}

    # Where the training dataset versions are kept.

    def _training_datasets(self) -> dict[int, TrainingDataset]:
        if self._registry is None:
            # Without those that are taken and being written.
            return {
                version: dataset
                for version, dataset in list(self._datasets.items())
                if dataset.read_at is not None
            }
        self._registered()
        tables = {(table.database, table.name): table for table in self._query.tables}
        documents = self._registry.read_training_datasets(self._name, self._version)
        return {
            version: TrainingDataset.from_dict(document, tables)
            for version, document in documents.items()
        }

    def _training_dataset(self, version: int) -> TrainingDataset:
        datasets = self._training_datasets()
        if version not in datasets:
            raise errors.FeatureViewError(
                f"feature view {self._name}, version {self._version}, has no training dataset "
                f"version {version}; it has {sorted(datasets)}"
            )
        return datasets[version]

    def _claim_training_dataset(self) -> int:
        if self._registry is not None:
            with self._locked() as registry:
                return registry.claim_training_dataset(self._name, self._version)
        while True:
            version = max(list(self._datasets), default=0) + 1
            taken = TrainingDataset(self._name, version)
            # One step, so that of two threads one gets the version.
            if self._datasets.setdefault(version, taken) is taken:
                return version

    def _last_training_dataset_version(self) -> int:
        if self._registry is not None:
            return self._registry.last_training_dataset(self._name, self._version)
        return max(list(self._datasets), default=0)

    def _keep_training_dataset(self, dataset: TrainingDataset) -> None:
        if self._registry is None:
            self._datasets[dataset.version] = dataset
            return
        document = dataset.to_dict()
        with self._locked() as registry:
            registry.write_training_dataset(self._name, self._version, dataset.version, document)

    def _forget_training_dataset(self, version: int) -> None:
        """Gives back the number of a version that was not made."""
        if self._registry is None:
            self._datasets.pop(version, None)
            return
        # The number is another view's when this one was replaced.
        with contextlib.suppress(errors.FeatureViewError), self._locked() as registry:
            registry.forget_training_dataset(self._name, self._version, version)

    def _delete_training_dataset(self, version: int) -> None:
        if self._registry is None:
            # Its number stays taken.
            self._datasets[version] = TrainingDataset(self._name, version)
        else:
            with self._locked() as registry:
                registry.delete_training_dataset(self._name, self._version, version)

    # The view in the registry.

    def update(self) -> FeatureView:
        """Writes the description of the view, which can be set, to the
        registry of its connection."""
        self._in_registry("update")
        with self._locked() as registry:
            document = {**self._registered(), "description": self._description}
            registry.write_view(self._name, self._version, document)
        return self

    def delete(self, force: bool = False) -> None:
        """Deletes the view from the registry of its connection, with its
        training dataset versions and their files."""
        self._in_registry("delete")
        self.delete_all_training_datasets()
        with self._locked() as registry:
            training_dataset.delete_unfinished(
                self._default_location(), self._name, self._version, self._registry_id
            )
            registry.delete_view(self._name, self._version)

    @staticmethod
    def clean(
        feature_store_id: Connection,
        feature_view_name: str,
        feature_view_version: int,
        force: bool = False,
    ) -> None:
        """Deletes a view from the registry of a connection, with its training
        dataset versions and their files, without reading the view: also one
        that `get_feature_view` cannot load. Nothing is done when the registry
        has no such view.

        `feature_store_id` is the connection: it stands where Hopsworks takes
        the id of a feature store, which hops has none of."""
        needs_registry = getattr(feature_store_id, "_needs_registry", None)
        if needs_registry is None:
            raise TypeError(
                "FeatureView.clean takes the connection whose registry has the view as "
                f"feature_store_id, not a {type(feature_store_id).__name__}: hops has no "
                "feature store ids"
            )
        registry = needs_registry("clean")
        name, version = feature_view_name, feature_view_version
        if not os.path.isdir(registry.view_directory(name, version)):
            return
        with registry.locked(name, version):
            identity = (registry.read_view(name, version) or {}).get("id")
            training_dataset.delete_unfinished(
                f"{registry.path}/training_data", name, version, identity
            )
            for number, document in registry.read_training_datasets(name, version).items():
                if document.get("files"):
                    training_dataset.delete_files(
                        TrainingDataset(
                            name, number, location=document["location"], files=document["files"]
                        )
                    )
            registry.delete_view(name, version)

    @contextlib.contextmanager
    def _locked(self) -> Iterator[Registry]:
        """The registry, in which this view is and stays while the lock is
        held. Raises `FeatureViewError` when it is not there any more."""
        with self._registry.locked(self._name, self._version):
            self._registered()
            yield self._registry

    def _in_registry(self, action: str) -> None:
        if self._registry is None:
            raise errors.FeatureViewError(
                f"cannot {action} {self!r}: it is not kept in a registry. Give hops.connect one"
            )
        self._registered()

    def _registered(self) -> dict[str, Any]:
        """The document of this view in the registry. Another view can have
        its name and version by now, which this object must not touch."""
        document = self._registry.read_view(self._name, self._version)
        if document is None or document.get("id") != self._registry_id:
            state = "is not in the registry any more" if document is None else "was replaced"
            raise errors.FeatureViewError(
                f"feature view {self._name}, version {self._version}, {state} since this object "
                "was made: get it again with get_feature_view"
            )
        return document

    def json(self) -> str:
        """`to_dict` as text."""
        return json.dumps(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        """A JSON document of the view that `from_dict` reads back.

        A transformation function is in it as the text of its definition with
        the import statements it uses, its mode, the features it is bound to,
        the features it drops and the names and types of its outputs. The
        statistics that were set by hand are in it as they are, and so are the
        training dataset versions, with their statistics, and the version
        chosen with `init_serving`. The rows of a version are not in it.
        Raises `hops.errors.TransformationError` for a function that cannot
        be rebuilt from its text: see `Udf.source`.
        """
        return {
            **self._document(),
            "trainingDatasets": [dataset.to_dict() for dataset in self.get_training_datasets()],
            # Counts the deleted versions too, whose numbers are not used again.
            "lastTrainingDatasetVersion": self._last_training_dataset_version(),
        }

    def _document(self) -> dict[str, Any]:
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
            "statistics": self._transformations.statistics,
            "servingVersion": self._serving_version,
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

        The formats 1 and 2 have no training dataset versions, and the
        snapshots that format 2 has of the last read are not kept.
        """
        check_format(value)
        view = cls(
            value["name"],
            Query.from_dict(value["query"], connection=connection),
            value["version"],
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
        tables = {(table.database, table.name): table for table in view._query.tables}
        for each in value.get("trainingDatasets", ()):
            dataset = TrainingDataset.from_dict(each, tables)
            view._datasets[dataset.version] = dataset
        version = value.get("servingVersion")
        if version in view._datasets:
            view._serving_functions, view._serving_version = view._functions_of(version, "")
            view._batch_functions, view._batch_version = view._serving_functions, version
        elif version is not None:
            # The version was deleted, and its statistics with it. Functions that need them
            # raise; with those of another version they would return other values.
            view._serving_functions = view._batch_functions = view._transformations
            view._serving_version = view._batch_version = version
        last = value.get("lastTrainingDatasetVersion") or 0
        if last > max(view._datasets, default=0):
            view._datasets[last] = TrainingDataset(view._name, last)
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
        write_document(os.fspath(path), self.to_dict())

    def __repr__(self) -> str:
        return f"FeatureView({self._name}, version {self._version})"
