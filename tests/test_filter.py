# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
import json
from datetime import date, datetime
from decimal import Decimal

import numpy as np
import pytest

import hops
from hops import Feature, Filter, Logic


def transactions():
    return hops.Table.declare(
        "shop",
        "transactions",
        {"user_id": "bigint", "ts": "datetime(6)", "amount": "decimal(10,2)"},
        primary_key=["user_id", "ts"],
        event_time="ts",
    )


class TestFilter:
    def test_from_dict(self):
        f = Filter.from_dict(
            {"feature": {"name": "amount"}, "condition": "GREATER_THAN", "value": 5}
        )

        assert isinstance(f.feature, Feature)
        assert f.feature.name == "amount"
        assert f.condition == "GREATER_THAN"
        assert f.value == 5

    def test_an_unknown_condition_is_refused(self):
        with pytest.raises(ValueError, match="unknown filter condition"):
            Filter(Feature("amount"), "BETWEEN", 5)

    def test_and_of_two_filters(self):
        left, right = Feature("a") > 1, Feature("b") < 2

        logic = left & right

        assert logic.type == Logic.AND
        assert logic.get_left_filter_or_logic() is left
        assert logic.get_right_filter_or_logic() is right

    def test_or_of_two_filters(self):
        left, right = Feature("a") > 1, Feature("b") < 2

        logic = left | right

        assert logic.type == Logic.OR
        assert logic.get_left_filter_or_logic() is left
        assert logic.get_right_filter_or_logic() is right

    def test_filter_with_logic(self):
        single = Feature("a") > 1
        both = (Feature("b") < 2) | (Feature("c") == 3)

        assert (single & both).get_right_filter_or_logic() is both
        assert (single | both).type == Logic.OR
        assert (both & single).get_left_filter_or_logic() is both
        assert (both | single).get_right_filter_or_logic() is single
        assert (both & both).type == Logic.AND

    @pytest.mark.parametrize("other", [5, "a > 1", None, Feature("a")])
    def test_combining_with_anything_else_is_a_type_error(self, other):
        single = Feature("a") > 1
        both = single & single

        for left in (single, both):
            with pytest.raises(TypeError):
                left & other
            with pytest.raises(TypeError):
                left | other

    def test_to_dict_is_json_and_reads_back(self):
        tx = transactions()
        tables = {("shop", "transactions"): tx}
        values = [
            5,
            2.5,
            "x",
            True,
            None,
            Decimal("1.50"),
            datetime(2026, 1, 1, 12, 30, 0, 250000),
            date(2026, 1, 1),
            [1, None, 3],
            tx.user_id,
        ]
        for value in values:
            original = Filter(tx.amount, Filter.EQ, value)

            restored = Filter.from_dict(json.loads(json.dumps(original.to_dict())), tables)

            assert restored.feature.name == "amount"
            assert restored.feature.table is tx
            assert restored.condition == Filter.EQ
            if isinstance(value, Feature):
                assert restored.value.name == "user_id"
                assert restored.value.table is tx
            else:
                assert restored.value == value
                assert type(restored.value) is type(value)

    def test_to_dict_writes_numpy_values_as_python_values(self):
        document = Filter(Feature("a"), Filter.IN, [np.int64(7), np.float64(1.5)]).to_dict()

        assert json.loads(json.dumps(document))["value"] == [7, 1.5]

    def test_to_dict_refuses_a_value_json_cannot_carry(self):
        with pytest.raises(TypeError, match="cannot be saved"):
            Filter(Feature("a"), Filter.EQ, object()).to_dict()


class TestLogic:
    def test_from_dict(self):
        condition = {"feature": {"name": "amount"}, "condition": "EQUALS", "value": "1"}
        document = {
            "type": "AND",
            "leftFilter": None,
            "rightFilter": condition,
            "leftLogic": {
                "type": "SINGLE",
                "leftFilter": condition,
                "rightFilter": None,
                "leftLogic": None,
                "rightLogic": None,
            },
            "rightLogic": None,
        }

        logic = Logic.from_dict(document)

        assert logic.type == "AND"
        assert isinstance(logic.get_left_filter_or_logic(), Logic)
        assert logic.get_left_filter_or_logic().type == "SINGLE"
        assert isinstance(logic.get_right_filter_or_logic(), Filter)
        assert logic.to_dict() == {
            **document,
            "rightFilter": {**condition, "feature": Feature("amount").to_dict()},
            "leftLogic": {
                **document["leftLogic"],
                "leftFilter": {**condition, "feature": Feature("amount").to_dict()},
            },
        }

    def test_from_dict_of_nothing(self):
        assert Logic.from_dict(None) is None

    def test_tree_round_trip(self):
        tx = transactions()
        logic = (tx.amount > Decimal("0.5")) & ((tx.user_id == 7) | tx.ts.isin([date(2026, 1, 1)]))

        restored = Logic.from_dict(
            json.loads(json.dumps(logic.to_dict())), {("shop", "transactions"): tx}
        )

        assert restored.to_dict() == logic.to_dict()
        assert restored.get_right_filter_or_logic().type == Logic.OR
        assert restored.get_left_filter_or_logic().value == Decimal("0.5")


def test_a_filter_is_neither_true_nor_false():
    table = hops.Table.declare(
        "shop", "tx", {"id": "bigint", "amount": "double", "cat": "int"}, ["id"]
    )
    for broken in (
        lambda: (table.amount > 100) and (table.cat == 1),
        lambda: (table.amount > 100) or (table.cat == 1),
        lambda: 1 < table.cat < 3,
        lambda: bool(table.cat == 1),
        lambda: ((table.amount > 100) & (table.cat == 1)) and (table.cat == 2),
    ):
        with pytest.raises(TypeError, match="neither true nor false"):
            broken()
    assert ((table.amount > 100) & (table.cat == 1)).type == "AND"
