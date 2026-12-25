# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
import pytest

import hops
from hops.errors import FeatureViewError


def tables():
    labels = hops.Table.declare(
        "shop",
        "chargebacks",
        {"user_id": "bigint", "ts": "datetime(6)", "is_fraud": "int"},
        ["user_id", "ts"],
        event_time="ts",
    )
    customers = hops.Table.declare(
        "shop",
        "customers",
        {"user_id": "bigint", "updated": "datetime(6)", "country": "varchar(2)", "tier": "int"},
        ["user_id"],
        event_time="updated",
    )
    return labels, customers


def view(**roles):
    labels, customers = tables()
    query = labels.select(["user_id", "ts", "is_fraud"]).join(
        customers.select(["country", "tier"]), on=["user_id"]
    )
    return hops.FeatureView("fraud", 1, query, **roles)


def test_roles_split_the_features():
    fv = view(labels=["is_fraud"], inference_helper_columns=["tier"])
    assert [f.name for f in fv.features] == ["user_id", "ts", "is_fraud", "country", "tier"]
    assert [f.name for f in fv.vector_features] == ["user_id", "ts", "country"]
    assert fv.labels == ("is_fraud",)


def test_a_role_must_name_a_feature():
    with pytest.raises(FeatureViewError, match="not a feature"):
        view(labels=["missing"])


def test_a_feature_has_one_role():
    with pytest.raises(FeatureViewError, match="given as label and as"):
        view(labels=["is_fraud"], training_helper_columns=["is_fraud"])


def test_round_trip():
    fv = view(labels=["is_fraud"])
    again = hops.FeatureView.from_dict(fv.to_dict())
    assert again.to_dict() == fv.to_dict()
    assert [f.name for f in again.vector_features] == [f.name for f in fv.vector_features]


def test_version_is_a_positive_integer():
    labels, _ = tables()
    with pytest.raises(FeatureViewError):
        hops.FeatureView("fraud", 0, labels.select(["is_fraud"]))


def test_a_view_keeps_the_query_it_was_made_with():
    labels, customers = tables()
    joined = customers.select(["country", "tier"])
    query = labels.select(["user_id", "ts", "is_fraud"]).join(joined, on=["user_id"])
    fv = hops.FeatureView("fraud", 1, query)
    saved = fv.to_dict()

    query.filter(labels.is_fraud == 1)
    joined.filter(customers.tier > 1)
    query.join(customers.select(["tier"]), on=["user_id"], prefix="again_")
    query.left_features.pop()
    query.joins[0].on.append("ts")

    assert fv.to_dict() == saved
    loaded = hops.FeatureView.from_dict(fv.to_dict())
    names = ["user_id", "ts", "is_fraud", "country", "tier"]
    assert [f.name for f in loaded.features] == [f.name for f in fv.features] == names
    assert loaded.resolved.root.filter is None and fv.resolved.root.filter is None


def test_the_query_of_a_view_is_a_copy():
    fv = view()
    saved = fv.to_dict()

    fv.query.filter(fv.query.table.is_fraud == 1)
    fv.query.joins.clear()
    fv.query.left_features.clear()

    assert fv.query is not fv.query
    assert fv.to_dict() == saved
    assert [f.name for f in fv.query.features] == [f.name for f in fv.features]
    assert fv.query.table is fv.resolved.root.table
