# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""A feature view: a query over tables with the roles of its features."""

from __future__ import annotations

import contextlib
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

if TYPE_CHECKING:
    from hops.connection import Connection

FORMAT_VERSION = 1


class FeatureView(FeatureViewOnline, FeatureViewOffline):
    """A query, and which of its features are labels and helper columns.

    The features of the view are the outputs of the query, in its order, under
    their output names (with join prefixes). `labels` are read for training and
    never served. `inference_helper_columns` are served only on request and are
    not part of a feature vector. `training_helper_columns` are read for
    training only on request and are not part of a feature vector.

    The query is resolved when the view is made, so a view that exists is one
    whose statements can be generated. Raises `hops.errors.QueryError` for a
    query that does not resolve and `hops.errors.FeatureViewError` for a role
    given to a name that is not a feature of the query.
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
        self._query = query
        self._resolved = resolve(query, AliasConvention.PERSISTED)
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
        return self._query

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

    def to_dict(self) -> dict[str, Any]:
        """A JSON document of the view that `from_dict` reads back."""
        return {
            "formatVersion": FORMAT_VERSION,
            "name": self._name,
            "version": self._version,
            "description": self._description,
            "query": self._query.to_dict(),
            "labels": list(self._labels),
            "inferenceHelperColumns": list(self._inference_helper_columns),
            "trainingHelperColumns": list(self._training_helper_columns),
        }

    @classmethod
    def from_dict(
        cls, value: Mapping[str, Any], *, connection: Connection | None = None
    ) -> FeatureView:
        if value.get("formatVersion") != FORMAT_VERSION:
            raise errors.FeatureViewError(
                f"cannot read a feature view of format version {value.get('formatVersion')!r}"
            )
        return cls(
            value["name"],
            value["version"],
            Query.from_dict(value["query"], connection=connection),
            labels=value.get("labels", ()),
            inference_helper_columns=value.get("inferenceHelperColumns", ()),
            training_helper_columns=value.get("trainingHelperColumns", ()),
            description=value.get("description", ""),
            connection=connection,
        )

    def save(self, path: str | os.PathLike[str]) -> None:
        """Writes the view to `path` as the JSON of `to_dict`, for
        `Connection.load_feature_view` to read where the view is served.

        A file at `path` is replaced. The file is written under another name
        beside it and then renamed, so that a reader finds the old file or the
        whole new one. Raises TypeError, before anything is written, for a
        filter value that has no JSON form."""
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
