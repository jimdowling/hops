# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""The names, arguments, order and defaults of the Hopsworks API.

`fixtures/hopsworks_api.json` has the signatures of the Hopsworks Python client, read from
the source it names. Each has to be here too, but for the differences below."""

import ast
import inspect
import json
import pathlib

import pytest

import hops
from hops import errors
from hops._unsupported import VIEW_METHODS, VIEW_PROPERTIES
from hops.transformation import TransformationFunction

FIXTURE = pathlib.Path(__file__).parent / "fixtures" / "hopsworks_api.json"
HOPSWORKS = json.loads(FIXTURE.read_text(encoding="utf-8"))["classes"]
HERE = {
    "FeatureView": hops.FeatureView,
    "FeatureStore": hops.Connection,
    "TransformationFunction": TransformationFunction,
}
# What a view is made of does not change after it is made.
READ_ONLY = {
    "inference_helper_columns",
    "labels",
    "logging_enabled",
    "name",
    "query",
    "schema",
    "serving_keys",
    "training_helper_columns",
    "transformation_functions",
    "version",
}
SUPPORTED = [
    (cls, name, spec)
    for cls, members in HOPSWORKS.items()
    for name, spec in members.items()
    if not (cls == "FeatureView" and name in {*VIEW_METHODS, *VIEW_PROPERTIES})
    and name != "search_feature_views"
]
ids = [f"{cls}.{name}" for cls, name, _ in SUPPORTED]


@pytest.mark.parametrize(("cls", "name", "spec"), SUPPORTED, ids=ids)
def test_a_member_is_that_of_hopsworks(cls, name, spec):
    found = inspect.getattr_static(HERE[cls], name, None)
    if spec.get("property"):
        annotated = getattr(HERE[cls], "__dataclass_fields__", {})
        assert isinstance(found, property) or name in annotated
        settable = name in annotated or found.fset is not None
        assert settable or not spec.get("setter") or name in READ_ONLY
        return
    assert callable(found), name
    assert inspect.iscoroutinefunction(found) == spec.get("async", False)
    parameters = [*inspect.signature(found).parameters.values()]
    if not isinstance(found, staticmethod):
        parameters = parameters[1:]
    positional = [p for p in parameters if p.kind is p.POSITIONAL_OR_KEYWORD]
    wanted = spec["parameters"]

    assert [p.name for p in positional[: len(wanted)]] == [each[0] for each in wanted]
    for parameter, each in zip(positional, wanted):
        if len(each) == 1:
            assert parameter.default is parameter.empty, parameter.name
        else:
            assert parameter.default == ast.literal_eval(each[1]), parameter.name
    # What is added has a default, so that a call written for Hopsworks works.
    added = positional[len(wanted) :] + [p for p in parameters if p.kind is p.KEYWORD_ONLY]
    assert all(p.default is not p.empty for p in added)
    if spec.get("kwargs"):
        assert any(p.kind is p.VAR_KEYWORD for p in parameters)


def test_every_unsupported_name_is_one_of_hopsworks():
    assert {*VIEW_METHODS, *VIEW_PROPERTIES} <= set(HOPSWORKS["FeatureView"])


@pytest.mark.parametrize("name", sorted(VIEW_METHODS))
def test_an_unsupported_method_says_why(name):
    table = hops.Table.declare("shop", "t", {"id": "bigint"}, ["id"])
    view = hops.FeatureView("v", table.select(["id"]))

    with pytest.raises(errors.NotSupportedError, match=f"hops has no {name}: "):
        getattr(view, name)("any", argument=1)


@pytest.mark.parametrize("name", sorted(VIEW_PROPERTIES))
def test_an_unsupported_property_says_why(name):
    table = hops.Table.declare("shop", "t", {"id": "bigint"}, ["id"])
    view = hops.FeatureView("v", table.select(["id"]))

    with pytest.raises(errors.NotSupportedError, match=f"hops has no {name}: "):
        getattr(view, name)
