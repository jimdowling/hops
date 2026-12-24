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
