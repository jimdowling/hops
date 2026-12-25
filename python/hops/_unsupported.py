# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""The names of the Hopsworks feature view API that this library does not
serve. They exist so that code written for Hopsworks fails with the reason."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from hops.errors import NotSupportedError

_STORE = "it is kept by the Hopsworks feature store, which this library does not use"
_MONITORING = "monitoring and scheduled statistics are jobs of Hopsworks"
_LOGGING = "feature logging is a service of Hopsworks"
_MODELS = "models, deployments and provenance are in the registries of Hopsworks"
_BACKEND = "it reads or changes documents of the Hopsworks backend"

VIEW_METHODS = {
    **dict.fromkeys(
        (
            "add_keywords",
            "add_tag",
            "add_training_dataset_keywords",
            "add_training_dataset_tag",
            "delete_keyword",
            "delete_tag",
            "delete_training_dataset_keyword",
            "delete_training_dataset_tag",
            "get_keywords",
            "get_keywords_metadata",
            "get_tag",
            "get_tag_metadata",
            "get_tags",
            "get_tags_metadata",
            "get_training_dataset_keywords",
            "get_training_dataset_keywords_metadata",
            "get_training_dataset_tag",
            "get_training_dataset_tag_metadata",
            "get_training_dataset_tags",
            "get_training_dataset_tags_metadata",
            "set_keywords",
            "set_training_dataset_keywords",
        ),
        _STORE,
    ),
    **dict.fromkeys(
        (
            "create_alert",
            "create_feature_monitoring",
            "create_model_monitoring",
            "create_scheduled_statistics",
            "get_alert",
            "get_alerts",
            "get_feature_monitoring_configs",
            "get_feature_monitoring_history",
        ),
        _MONITORING,
    ),
    **dict.fromkeys(
        (
            "create_feature_logger",
            "delete_log",
            "enable_logging",
            "get_log_timeline",
            "init_feature_logger",
            "log",
            "materialize_log",
            "pause_logging",
            "read_log",
            "resume_logging",
            "set_log_materialization_interval",
        ),
        _LOGGING,
    ),
    **dict.fromkeys(
        (
            "deploy",
            "get_models",
            "get_models_provenance",
            "get_newest_model",
            "get_parent_feature_groups",
        ),
        _MODELS,
    ),
    "find_neighbors": "RonDB tables have no vector index",
    "get_root_fg": "a view reads tables, not feature groups: see `query.tables`",
    "clean": _BACKEND,
    "from_response_json": _BACKEND,
    "update_from_response_json": _BACKEND,
}

VIEW_PROPERTIES = {
    "id": _BACKEND,
    "featurestore_id": _BACKEND,
    "feature_store_name": _BACKEND,
    "feature_logging": _LOGGING,
}


def add_unsupported(cls: type) -> type:
    """Gives a class the names above; each raises `NotSupportedError`."""

    def method(name: str, reason: str) -> Any:
        def unsupported(*args: Any, **kwargs: Any) -> Any:
            raise NotSupportedError(f"hops has no {name}: {reason}")

        unsupported.__name__ = name
        unsupported.__qualname__ = f"{cls.__qualname__}.{name}"
        unsupported.__doc__ = f"Not supported: {reason}."
        return unsupported

    for name, reason in VIEW_METHODS.items():
        setattr(cls, name, method(name, reason))
    for name, reason in VIEW_PROPERTIES.items():
        setattr(cls, name, property(method(name, reason)))
    return cls


def refuse(method: str, **arguments: Any) -> None:
    """Raises `NotSupportedError` for an argument that has a value."""
    for name, value in arguments.items():
        if value is not None and value is not False:
            raise NotSupportedError(f"{method}() of hops does not support `{name}`")


def reject_unknown(method: str, given: Iterable[str], known: Iterable[str] = ()) -> None:
    unknown = sorted(set(given) - set(known))
    if unknown:
        raise TypeError(f"{method}() got an unexpected keyword argument {unknown[0]!r}")
