# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
import copy
import pickle
from datetime import datetime

import pytest

import hops
from hops import Feature, Filter, Query


def transactions():
    return hops.Table.declare(
        "shop",
        "transactions",
        {
            "user_id": "bigint",
            "ts": "datetime(6)",
            "amount": "decimal(10,2)",
            "category": "varchar(32)",
            "name": "varchar(64)",
            "_gci": "bigint unsigned",
        },
        primary_key=["user_id", "ts"],
        event_time="ts",
    )


def customers():
    return hops.Table.declare(
        "shop", "customers", {"user_id": "bigint", "country": "varchar(2)"}, ["user_id"]
    )


class TestFeature:
    @pytest.mark.parametrize(
        ("compare", "condition"),
        [
            (lambda f: f < 5, Filter.LT),
            (lambda f: f <= 5, Filter.LE),
            (lambda f: f == 5, Filter.EQ),
            (lambda f: f != 5, Filter.NE),
            (lambda f: f >= 5, Filter.GE),
            (lambda f: f > 5, Filter.GT),
        ],
    )
    def test_comparisons_give_filters(self, compare, condition):
        f = Feature("amount", "double")

        filter_obj = compare(f)

        assert isinstance(filter_obj, Filter)
        assert filter_obj.feature is f
        assert filter_obj.condition == condition
        assert filter_obj.value == 5

    def test_condition_names_are_those_of_the_hopsworks_client(self):
        assert (Filter.GE, Filter.GT, Filter.NE, Filter.EQ, Filter.LE, Filter.LT) == (
            "GREATER_THAN_OR_EQUAL",
            "GREATER_THAN",
            "NOT_EQUALS",
            "EQUALS",
            "LESS_THAN_OR_EQUAL",
            "LESS_THAN",
        )
        assert (Filter.IN, Filter.LK) == ("IN", "LIKE")

    def test_the_value_is_kept_as_given(self):
        when = datetime(2026, 1, 1, 12, 30, 0, 250000)

        assert (Feature("ts", "timestamp") > when).value is when

    def test_comparison_with_a_feature(self):
        tx, cu = transactions(), customers()

        filter_obj = tx.user_id == cu.user_id

        assert filter_obj.condition == Filter.EQ
        assert filter_obj.value.name == "user_id"
        assert filter_obj.value.table is cu

    def test_comparison_with_none(self):
        assert (Feature("amount") == None).value is None
        assert (Feature("amount") != None).condition == Filter.NE

    def test_like(self):
        f = Feature("feature_name")

        filter_obj = f.like("max%")

        assert filter_obj.feature is f
        assert filter_obj.condition == filter_obj.LK
        assert filter_obj.value == "max%"

    def test_isin(self):
        f = Feature("category", "string")

        assert f.isin(["a", "b"]).condition == Filter.IN
        assert f.isin(["a", "b"]).value == ["a", "b"]
        assert f.isin(("a", None)).value == ["a", None]
        assert f.isin("a").value == ["a"]

    def test_hash(self):
        tx, cu = transactions(), customers()

        assert hash(tx.user_id) == hash(tx["user_id"])
        assert hash(tx.user_id) != hash(cu.user_id)
        assert hash(tx.user_id) != hash(tx.amount)
        assert hash(Feature("a")) == hash(Feature("a"))
        assert len({tx.user_id: 1, tx.amount: 2}) == 2

    def test_names_are_kept_as_the_table_spells_them(self):
        assert Feature("Bravo Col").name == "Bravo Col"

    def test_a_name_is_required(self):
        with pytest.raises(TypeError):
            Feature("")
        with pytest.raises(TypeError):
            Feature(None)

    def test_to_dict_round_trip(self):
        tx = transactions()

        document = tx.ts.to_dict()
        restored = Feature.from_dict(document, {("shop", "transactions"): tx})

        assert document == {
            "name": "ts",
            "type": "timestamp",
            "primary": True,
            "eventTime": True,
            "table": {"database": "shop", "name": "transactions"},
        }
        assert (restored.name, restored.type, restored.primary, restored.event_time) == (
            "ts",
            "timestamp",
            True,
            True,
        )
        assert restored.table is tx

    def test_from_dict_basic_info(self):
        f = Feature.from_dict({"name": "intt"})

        assert f.name == "intt"
        assert f.type is None
        assert f.primary is False
        assert f.event_time is False
        assert f.table is None

    def test_from_dict_refuses_a_table_outside_the_query(self):
        with pytest.raises(ValueError, match="not part of the query"):
            Feature.from_dict(transactions().ts.to_dict(), {})


class TestTableFeatures:
    def test_features_follow_the_schema(self):
        tx = transactions()

        features = tx.features

        assert [f.name for f in features] == ["user_id", "ts", "amount", "category", "name", "_gci"]
        assert [f.type for f in features] == [
            "bigint",
            "timestamp",
            "decimal(10,2)",
            "string",
            "string",
            "decimal(20,0)",
        ]
        assert [f.primary for f in features] == [True, True, False, False, False, False]
        assert [f.event_time for f in features] == [False, True, False, False, False, False]
        assert all(f.table is tx for f in features)

    def test_access_by_attribute_index_and_method(self):
        tx = transactions()

        assert tx.amount.name == "amount"
        assert tx["amount"].type == "decimal(10,2)"
        assert tx.get_feature("amount").table is tx

    def test_attributes_of_the_table_win_over_columns(self):
        tx = transactions()

        assert tx.name == "transactions"
        assert tx["name"].type == "string"
        assert tx.database == "shop"
        assert tx.primary_key == ("user_id", "ts")

    def test_a_column_that_starts_with_an_underscore_is_reached_by_index(self):
        tx = transactions()

        with pytest.raises(AttributeError):
            _ = tx._gci
        assert tx["_gci"].name == "_gci"

    def test_unknown_names(self):
        tx = transactions()

        assert tx.get_feature("nope") is None
        with pytest.raises(KeyError):
            tx["nope"]
        with pytest.raises(AttributeError, match="get_feature"):
            _ = tx.nope
        with pytest.raises(TypeError):
            tx[0]
        assert not hasattr(tx, "nope")

    def test_copy_and_pickle_keep_working(self):
        tx = transactions()

        for clone in (copy.copy(tx), copy.deepcopy(tx), pickle.loads(pickle.dumps(tx))):
            assert clone.name == "transactions"
            assert clone.event_time == "ts"
            assert clone.amount.type == "decimal(10,2)"
            assert clone.amount.table is clone

    def test_a_table_without_state_raises_attribute_errors(self):
        blank = hops.Table.__new__(hops.Table)

        with pytest.raises(AttributeError):
            _ = blank.amount
        with pytest.raises(AttributeError):
            _ = blank.__setstate__missing__


class TestTableSelections:
    def test_select(self):
        tx = transactions()

        query = tx.select(["amount", tx.category])

        assert isinstance(query, Query)
        assert query.table is tx
        assert [f.name for f in query.features] == ["amount", "category"]
        assert query.features[0].type == "decimal(10,2)"

    def test_select_all(self):
        tx = transactions()

        assert [f.name for f in tx.select_all().features] == [
            "user_id",
            "ts",
            "amount",
            "category",
            "name",
            "_gci",
        ]
        assert [f.name for f in tx.select_all(include_primary_key=False).features] == [
            "amount",
            "category",
            "name",
            "_gci",
        ]
        assert [f.name for f in tx.select_all(include_event_time=False).features] == [
            "user_id",
            "amount",
            "category",
            "name",
            "_gci",
        ]

    def test_select_all_without_event_time_on_a_table_that_has_none(self):
        assert [f.name for f in customers().select_all(include_event_time=False).features] == [
            "user_id",
            "country",
        ]

    def test_select_except(self):
        tx = transactions()

        assert [f.name for f in tx.select_except(["ts", tx["name"], "_gci"]).features] == [
            "user_id",
            "amount",
            "category",
        ]
        assert len(tx.select_except().features) == 6
        assert len(tx.select_except([]).features) == 6

    def test_select_features(self):
        assert [f.name for f in transactions().select_features().features] == [
            "amount",
            "category",
            "name",
            "_gci",
        ]

    def test_filter(self):
        tx = transactions()

        query = tx.filter(tx.amount > 0)

        assert len(query.features) == 6
        assert query._filter.type == "SINGLE"
        assert query._filter.get_left_filter_or_logic().condition == Filter.GT

    def test_select_refuses_a_feature_of_another_table(self):
        with pytest.raises(ValueError, match="belongs to table customers"):
            transactions().select([customers().country])
