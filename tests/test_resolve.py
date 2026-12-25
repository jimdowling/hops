# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
import dataclasses
import json
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

import hops
from hops import Feature, Filter, Logic, validate
from hops.errors import (
    AggregateWithCollectError,
    AmbiguousFeatureError,
    FeatureNotFoundError,
    FilterError,
    JoinKeyCountError,
    JoinKeyNotPrimaryKeyError,
    JoinKeyPartialPrimaryKeyError,
    JoinKeyRepeatedError,
    JoinPrefixError,
    LiteralError,
    NoJoinKeysError,
    OutputNameCollisionError,
    QueryError,
)
from hops.resolve import (
    AliasConvention,
    aggregate_output_type,
    collect_output_name,
    resolve,
    serving_keys,
)
from hops.schema import TableSchema
from hops.sql.literals import render_literal
from hops.sql.model import (
    AGGREGATE,
    COLLECT,
    COLUMN,
    BoolOp,
    ColumnComparison,
    ColumnRef,
    Comparison,
    InList,
    JoinKey,
    NullTest,
    ResolvedFeature,
    ServingKey,
    columns_read,
    conditions,
    conjunction,
    conjuncts,
    flatten,
    history_filter_parts,
)

AD_HOC = AliasConvention.AD_HOC
PERSISTED = AliasConvention.PERSISTED

tx = hops.Table.declare(
    "shop",
    "transactions",
    {
        "user_id": "bigint",
        "ts": "datetime(6)",
        "amount": "decimal(10,2)",
        "fee": "int",
        "tip": "bigint",
        "score": "double",
        "category": "varchar(32)",
    },
    primary_key=["user_id", "ts"],
    event_time="ts",
)
labels = hops.Table.declare(
    "shop",
    "chargebacks",
    {"user_id": "bigint", "ts": "datetime(6)", "is_fraud": "boolean"},
    primary_key=["user_id", "ts"],
    event_time="ts",
)
customers = hops.Table.declare(
    "shop",
    "customers",
    {"user_id": "bigint", "country": "varchar(2)", "tier": "int", "updated": "datetime"},
    primary_key=["user_id"],
    event_time="updated",
)
events = hops.Table.declare(
    "shop",
    "events",
    {"user_id": "bigint", "device_id": "bigint", "ts": "datetime", "clicks": "int"},
    primary_key=["user_id", "device_id", "ts"],
    event_time="ts",
)
# A snowflake without event times.
orders = hops.Table.declare(
    "shop", "orders", {"order_id": "bigint", "buyer": "bigint", "total": "double"}, ["order_id"]
)
profiles = hops.Table.declare(
    "shop", "profiles", {"user_id": "bigint", "region_id": "int", "age": "int"}, ["user_id"]
)
regions = hops.Table.declare(
    "shop",
    "regions",
    {"region_id": "int", "country_id": "int", "region_name": "varchar(64)"},
    ["region_id"],
)
countries = hops.Table.declare(
    "shop", "countries", {"country_id": "int", "country_name": "varchar(64)"}, ["country_id"]
)


def spend(window=None):
    return tx.select(["amount"]).aggregate({"amount": ["sum"]}, window=window)


def snowflake():
    return profiles.select(["age"]).join(
        regions.select(["region_name"]).join(countries.select(["country_name"]), on=["country_id"]),
        on=["region_id"],
    )


class TestAliases:
    def test_ad_hoc_numbers_the_joined_nodes_first(self):
        q = (
            labels.select(["is_fraud"])
            .join(spend(), on=["user_id"])
            .join(customers.select(["tier"]), on=["user_id"])
        )

        resolved = resolve(q)

        assert resolved.convention is AD_HOC
        assert [(n.table.name, n.alias) for n in resolved.nodes] == [
            ("chargebacks", "fg2"),
            ("transactions", "fg0"),
            ("customers", "fg1"),
        ]

    def test_ad_hoc_numbers_a_nested_join_before_the_join_it_hangs_on(self):
        resolved = resolve(
            snowflake().join(orders.select(["total"]), left_on=["user_id"], right_on=["order_id"])
        )

        assert [(n.table.name, n.alias) for n in resolved.nodes] == [
            ("profiles", "fg3"),
            ("regions", "fg1"),
            ("countries", "fg0"),
            ("orders", "fg2"),
        ]

    def test_persisted_numbers_by_join_index_from_the_root(self):
        resolved = resolve(
            snowflake().join(orders.select(["total"]), left_on=["user_id"], right_on=["order_id"]),
            PERSISTED,
        )

        assert [(n.table.name, n.alias) for n in resolved.nodes] == [
            ("profiles", "fg0"),
            ("regions", "fg1"),
            ("countries", "fg2"),
            ("orders", "fg3"),
        ]

    def test_the_convention_can_be_given_by_name(self):
        assert resolve(tx.select(["amount"]), "persisted").convention is PERSISTED
        with pytest.raises(ValueError):
            resolve(tx.select(["amount"]), "other")

    def test_resolve_takes_a_query(self):
        with pytest.raises(TypeError, match="takes a Query"):
            resolve(tx)


class TestNodes:
    def test_ids_follow_the_joins_and_parents_point_up(self):
        resolved = resolve(snowflake())

        assert [n.id for n in resolved.nodes] == [0, 1, 2]
        assert [n.parent_id for n in resolved.nodes] == [None, 0, 1]
        assert resolved.root is resolved.node(0)
        assert resolved.root.is_root
        assert resolved.root.joins[0].right is resolved.node(1)
        assert resolved.node(1).joins[0].right is resolved.node(2)
        assert flatten(resolved.root) == resolved.nodes

    def test_a_table_joined_twice_is_two_nodes(self):
        q = tx.select(["amount"]).join(tx.select(["fee"]), on=["user_id", "ts"])

        resolved = resolve(q)

        assert [n.table for n in resolved.nodes] == [tx, tx]
        assert [n.alias for n in resolved.nodes] == ["fg1", "fg0"]

    def test_a_query_object_joined_twice_is_two_nodes(self):
        tiers = customers.select(["tier"])
        q = (
            labels.select(["is_fraud"])
            .join(tiers, on=["user_id"], prefix="a_")
            .join(tiers, on=["user_id"], prefix="b_")
        )

        resolved = resolve(q)

        assert [n.id for n in resolved.nodes] == [0, 1, 2]
        assert [f.name for f in resolved.features] == ["is_fraud", "a_tier", "b_tier"]

    def test_facts_of_a_plain_node(self):
        node = resolve(tx.select(["amount", "category"])).root

        assert node.table is tx
        assert node.prefix is None
        assert node.selected == (
            ColumnRef(0, "amount", "decimal(10,2)"),
            ColumnRef(0, "category", "string"),
        )
        assert node.entity_key == ("user_id", "ts")
        assert node.event_time == ColumnRef(0, "ts", "timestamp")
        assert node.order_column is None
        assert not node.is_history
        assert node.folded_columns == frozenset()
        assert node.column("fee") == ColumnRef(0, "fee", "int")
        assert node.collect is None and node.aggregate is None
        assert node.joins == ()

    def test_a_table_without_event_time(self):
        assert resolve(orders.select(["total"])).root.event_time is None

    def test_the_tree_is_immutable(self):
        resolved = resolve(tx.select(["amount"]))

        with pytest.raises(dataclasses.FrozenInstanceError):
            resolved.limit = 5
        with pytest.raises(dataclasses.FrozenInstanceError):
            resolved.root.alias = "x"

    def test_limit(self):
        assert resolve(tx.select(["amount"])).limit is None
        assert resolve(tx.select(["amount"]).limit(10)).limit == 10

    def test_a_limit_on_a_joined_query_is_refused(self):
        q = labels.select(["is_fraud"]).join(customers.select(["tier"]).limit(5), on=["user_id"])

        with pytest.raises(QueryError, match="only the outermost query"):
            resolve(q)


class TestSelection:
    def test_a_feature_that_is_not_a_column(self):
        with pytest.raises(FeatureNotFoundError, match="nope not found in table: transactions"):
            resolve(tx.select(["amount", "nope"]))

    def test_a_query_without_features(self):
        with pytest.raises(QueryError, match="selects no features"):
            resolve(tx.select([]))

    def test_features_of_a_plain_query(self):
        resolved = resolve(tx.select(["user_id", "amount"]))

        assert resolved.features == (
            ResolvedFeature("user_id", "user_id", "bigint", 0, COLUMN, True),
            ResolvedFeature("amount", "amount", "decimal(10,2)", 0, COLUMN, False),
        )
        assert resolved.root.outputs == resolved.features

    def test_features_come_root_first_then_each_join_with_its_own(self):
        resolved = resolve(
            snowflake().join(orders.select(["total"]), left_on=["user_id"], right_on=["order_id"])
        )

        assert [(f.name, f.node_id) for f in resolved.features] == [
            ("age", 0),
            ("region_name", 1),
            ("country_name", 2),
            ("total", 3),
        ]


class TestJoinKeys:
    def test_on(self):
        q = labels.select(["is_fraud"]).join(
            customers.select(["tier"]), on=["user_id"], join_type="inner"
        )

        join = resolve(q).root.joins[0]

        assert join.type == "INNER"
        assert join.on == (
            JoinKey(ColumnRef(0, "user_id", "bigint"), ColumnRef(1, "user_id", "bigint")),
        )

    def test_left_on_right_on(self):
        q = orders.select(["total"]).join(
            customers.select(["tier"]), left_on=["buyer"], right_on=["user_id"]
        )

        join = resolve(q).root.joins[0]

        assert join.type == "LEFT"
        assert join.on == (
            JoinKey(ColumnRef(0, "buyer", "bigint"), ColumnRef(1, "user_id", "bigint")),
        )

    def test_without_keys_the_shared_primary_key_columns(self):
        q = labels.select(["is_fraud"]).join(customers.select(["tier"]))

        assert [(k.left.name, k.right.name) for k in resolve(q).root.joins[0].on] == [
            ("user_id", "user_id")
        ]

    def test_without_keys_a_point_in_time_join_leaves_out_the_event_time(self):
        q = labels.select(["is_fraud"]).join(tx.select(["amount"]))

        resolved = resolve(q)

        assert resolved.point_in_time
        assert [(k.left.name, k.right.name) for k in resolved.root.joins[0].on] == [
            ("user_id", "user_id")
        ]
        # The row of the joined table is then named by its own event time.
        assert resolved.serving_keys[3].required_serving_key == "transactions_1_ts"

    def test_without_keys_the_event_time_in_the_key_of_one_side_is_left_out_too(self):
        # `ts` is part of both keys and the event time of only one of the two tables.
        visits = hops.Table.declare(
            "shop",
            "visits",
            {"user_id": "bigint", "ts": "datetime(6)", "seen": "datetime(6)", "page": "int"},
            primary_key=["user_id", "ts"],
            event_time="seen",
        )

        for q in (
            visits.select(["page"]).join(tx.select(["amount"])),
            labels.select(["is_fraud"]).join(visits.select(["page"])),
        ):
            resolved = resolve(q)

            assert resolved.point_in_time
            assert [(k.left.name, k.right.name) for k in resolved.root.joins[0].on] == [
                ("user_id", "user_id")
            ]

    def test_without_keys_outside_point_in_time_every_shared_key_column_is_equated(self):
        untimed = hops.Table.declare(
            "shop",
            "untimed",
            {"user_id": "bigint", "ts": "datetime(6)", "note": "int"},
            primary_key=["user_id", "ts"],
        )

        resolved = resolve(untimed.select(["note"]).join(tx.select(["amount"])))

        assert not resolved.point_in_time
        assert [(k.left.name, k.right.name) for k in resolved.root.joins[0].on] == [
            ("user_id", "user_id"),
            ("ts", "ts"),
        ]

    def test_without_keys_a_point_in_time_join_needs_a_key_besides_the_event_time(self):
        def ticks(name):
            return hops.Table.declare(
                "shop", name, {"ts": "datetime", "price": "double"}, ["ts"], event_time="ts"
            )

        with pytest.raises(NoJoinKeysError, match="besides an event time"):
            resolve(ticks("bids").select(["price"]).join(ticks("asks").select(["price"])))

    def test_explicit_keys_can_still_equate_the_event_time(self):
        q = labels.select(["is_fraud"]).join(tx.select(["amount"]), on=["user_id", "ts"])

        resolved = resolve(q)

        assert resolved.point_in_time
        assert [(k.left.name, k.right.name) for k in resolved.root.joins[0].on] == [
            ("user_id", "user_id"),
            ("ts", "ts"),
        ]

    def test_keys_of_a_nested_join_are_columns_of_its_parent(self):
        join = resolve(snowflake()).node(1).joins[0]

        assert join.on == (
            JoinKey(ColumnRef(1, "country_id", "int"), ColumnRef(2, "country_id", "int")),
        )

    def test_no_shared_primary_key_column(self):
        with pytest.raises(NoJoinKeysError, match="orders and customers"):
            resolve(orders.select(["total"]).join(customers.select(["tier"])))

    def test_left_on_and_right_on_of_different_length(self):
        with pytest.raises(JoinKeyCountError):
            resolve(
                orders.select(["total"]).join(
                    customers.select(["tier"]), left_on=["buyer", "order_id"], right_on=["user_id"]
                )
            )
        with pytest.raises(JoinKeyCountError):
            resolve(orders.select(["total"]).join(customers.select(["tier"]), right_on=["user_id"]))

    def test_a_column_of_the_joined_table_named_twice(self):
        pairs = hops.Table.declare("shop", "pairs", {"a": "bigint", "b": "bigint"}, ["a", "b"])
        q = pairs.select(["a"]).join(
            customers.select(["tier"]), left_on=["a", "b"], right_on=["user_id", "user_id"]
        )

        with pytest.raises(JoinKeyRepeatedError, match="user_id"):
            resolve(q)

    def test_a_column_of_the_left_table_can_be_named_twice(self):
        both = hops.Table.declare(
            "shop", "both", {"x": "bigint", "y": "bigint", "v": "int"}, ["x", "y"]
        )
        q = orders.select(["total"]).join(
            both.select(["v"]), left_on=["buyer", "buyer"], right_on=["x", "y"]
        )

        assert [(k.left.name, k.right.name) for k in resolve(q).root.joins[0].on] == [
            ("buyer", "x"),
            ("buyer", "y"),
        ]

    def test_a_join_key_that_is_not_a_column(self):
        with pytest.raises(FeatureNotFoundError, match="join feature user_id in table: orders"):
            resolve(orders.select(["total"]).join(customers.select(["tier"]), on=["user_id"]))
        with pytest.raises(FeatureNotFoundError, match="join feature nope in table: customers"):
            resolve(
                orders.select(["total"]).join(
                    customers.select(["tier"]), left_on=["buyer"], right_on=["nope"]
                )
            )

    def test_a_right_key_outside_the_primary_key(self):
        with pytest.raises(JoinKeyNotPrimaryKeyError, match="tier is not primary key"):
            resolve(
                orders.select(["total"]).join(
                    customers.select(["country"]), left_on=["buyer"], right_on=["tier"]
                )
            )

    def test_right_keys_that_leave_out_a_primary_key_column(self):
        q = orders.select(["total"]).join(
            tx.select(["amount"]), left_on=["buyer"], right_on=["user_id"]
        )

        with pytest.raises(JoinKeyPartialPrimaryKeyError, match="ts is not included"):
            resolve(q)

    def test_point_in_time_join_can_leave_out_the_event_time_of_the_right_key(self):
        q = labels.select(["is_fraud"]).join(tx.select(["amount"]), on=["user_id"])

        resolved = resolve(q)

        assert resolved.point_in_time
        assert [(k.left.name, k.right.name) for k in resolved.root.joins[0].on] == [
            ("user_id", "user_id")
        ]

    def test_point_in_time_join_cannot_leave_out_another_key_column(self):
        q = labels.select(["is_fraud"]).join(events.select(["clicks"]), on=["user_id"])

        with pytest.raises(JoinKeyPartialPrimaryKeyError, match="device_id is not included"):
            resolve(q)

    def test_the_order_column_of_a_history_is_dropped_from_the_keys(self):
        q = labels.select(["is_fraud"]).join(spend(), on=["user_id", "ts"])

        assert [(k.left.name, k.right.name) for k in resolve(q).root.joins[0].on] == [
            ("user_id", "user_id")
        ]

    def test_without_keys_a_history_is_joined_on_its_entity_key(self):
        q = labels.select(["is_fraud"]).join(spend())

        assert [(k.left.name, k.right.name) for k in resolve(q).root.joins[0].on] == [
            ("user_id", "user_id")
        ]

    def test_a_history_has_to_be_joined_on_its_whole_entity_key(self):
        clicks = events.select(["clicks"]).aggregate({"clicks": ["sum"]})

        with pytest.raises(JoinKeyPartialPrimaryKeyError, match="device_id"):
            resolve(labels.select(["is_fraud"]).join(clicks, on=["user_id"]))
        with pytest.raises(JoinKeyPartialPrimaryKeyError, match="device_id"):
            resolve(labels.select(["is_fraud"]).join(clicks))


class TestPrefixes:
    def test_the_prefix_of_the_join(self):
        q = labels.select(["is_fraud"]).join(
            customers.select(["country"]), on=["user_id"], prefix="c_"
        )

        resolved = resolve(q)

        assert resolved.node(1).prefix == "c_"
        assert resolved.root.joins[0].prefix == "c_"
        assert resolved.features[1] == ResolvedFeature("c_country", "country", "string", 1)

    def test_a_taken_name_gives_the_node_the_table_name_as_prefix(self):
        a = hops.Table.declare("fs", "test1", {"id": "bigint", "label": "int", "tf": "int"}, ["id"])
        b = hops.Table.declare("fs", "test2", {"id": "bigint", "tf1": "int"}, ["id"])
        c = hops.Table.declare(
            "fs", "test3", {"id": "bigint", "tf": "int", "tf1": "int", "tf3": "int"}, ["id"]
        )

        resolved = resolve(a.select_all().join(b.select_all()).join(c.select_all()))

        assert [n.prefix for n in resolved.nodes] == [None, "test2_", "test3_"]
        assert [f.name for f in resolved.features] == [
            "id",
            "label",
            "tf",
            "test2_id",
            "test2_tf1",
            "test3_id",
            "test3_tf",
            "test3_tf1",
            "test3_tf3",
        ]

    def test_the_automatic_prefix_replaces_the_one_of_the_join(self):
        a = hops.Table.declare("fs", "a", {"id": "bigint", "x_y": "int"}, ["id"])
        b = hops.Table.declare("fs", "b", {"id": "bigint", "y": "int"}, ["id"])

        resolved = resolve(a.select(["x_y"]).join(b.select(["y"]), prefix="x_"))

        assert resolved.node(1).prefix == "b_"
        assert [f.name for f in resolved.features] == ["x_y", "b_y"]

    def test_the_outputs_of_a_history_get_the_automatic_prefix(self):
        counted = tx.select([]).aggregate({"*": ["count"]})
        q = (
            labels.select(["is_fraud"])
            .join(counted, on=["user_id"])
            .join(tx.select([]).aggregate({"*": ["count"]}), on=["user_id"])
        )

        resolved = resolve(q)

        assert [f.name for f in resolved.features] == ["is_fraud", "count", "transactions_count"]

    def test_history_outputs_taken_even_with_the_automatic_prefix(self):
        q = labels.select(["is_fraud"])
        for _ in range(3):
            q.join(tx.select([]).aggregate({"*": ["count"]}), on=["user_id"])

        with pytest.raises(OutputNameCollisionError, match="give its join a prefix"):
            resolve(q)

    def test_two_features_with_one_name(self):
        q = (
            labels.select(["user_id"])
            .join(customers.select(["user_id"]), on=["user_id"])
            .join(customers.select(["user_id"]), on=["user_id"])
        )

        with pytest.raises(OutputNameCollisionError, match="'customers_user_id'"):
            resolve(q)

    def test_a_feature_selected_twice_is_one_output(self):
        resolved = resolve(
            labels.select(["is_fraud"]).join(customers.select(["tier", "tier"]), on=["user_id"])
        )

        assert [f.name for f in resolved.features] == ["is_fraud", "customers_tier"]


class TestAggregate:
    def query(self):
        return tx.select(["user_id", "amount", "fee", "tip", "score"]).aggregate(
            {
                "amount": ["count", "sum", "min", "max", "avg"],
                "fee": ["sum", "avg"],
                "score": ["sum", "avg"],
                "*": ["count"],
                "fee,tip": ["greatest", "least"],
            },
            window=timedelta(days=30),
        )

    def test_output_names_and_types(self):
        node = resolve(self.query()).root

        assert [(o.name, o.type) for o in node.aggregate.outputs] == [
            ("amount_count", "bigint"),
            ("amount_sum", "decimal(20,2)"),
            ("amount_min", "decimal(10,2)"),
            ("amount_max", "decimal(10,2)"),
            ("amount_avg", "decimal(14,6)"),
            ("fee_sum", "bigint"),
            ("fee_avg", "double"),
            ("score_sum", "double"),
            ("score_avg", "double"),
            ("count", "bigint"),
            ("fee_tip_greatest", "bigint"),
            ("fee_tip_least", "bigint"),
        ]

    def test_operands(self):
        spec = resolve(self.query()).root.aggregate

        assert spec.output("amount_sum").key == "amount"
        assert spec.output("amount_sum").function == "sum"
        assert spec.output("amount_sum").columns == (ColumnRef(0, "amount", "decimal(10,2)"),)
        assert spec.output("count").key == "*"
        assert spec.output("count").columns == ()
        assert spec.output("fee_tip_least").key == "fee,tip"
        assert spec.output("fee_tip_least").columns == (
            ColumnRef(0, "fee", "int"),
            ColumnRef(0, "tip", "bigint"),
        )
        with pytest.raises(KeyError):
            spec.output("nope")

    def test_window_and_event_time(self):
        spec = resolve(self.query()).root.aggregate

        assert spec.window_seconds == 30 * 24 * 3600
        assert spec.event_time == ColumnRef(0, "ts", "timestamp")
        assert resolve(spend()).root.aggregate.window_seconds is None

    def test_the_entity_key_is_the_primary_key_without_the_event_time(self):
        node = resolve(self.query()).root

        assert node.is_history
        assert node.entity_key == ("user_id",)
        assert node.order_column == "ts"
        assert node.folded_columns == {"amount", "fee", "tip", "score", "ts"}

    def test_outputs_are_the_selected_keys_and_the_aggregates(self):
        resolved = resolve(self.query(), PERSISTED)

        assert resolved.features[0] == ResolvedFeature(
            "user_id", "user_id", "bigint", 0, COLUMN, True
        )
        assert resolved.features[1] == ResolvedFeature(
            "amount_count", "amount_count", "bigint", 0, AGGREGATE
        )
        assert len(resolved.features) == 13

    def test_a_single_feature_key_names_the_column_to_the_letter(self):
        spaced = hops.Table.declare(
            "shop",
            "spaced",
            {"id": "bigint", "ts": "datetime", "amount": "int", " amount": "int"},
            ["id", "ts"],
            event_time="ts",
        )

        spec = resolve(spaced.select([]).aggregate({" amount": ["sum"]})).root.aggregate

        assert spec.outputs[0].columns == (ColumnRef(0, " amount", "int"),)
        assert spec.outputs[0].name == " amount_sum"

    def test_the_event_time_is_never_an_output(self):
        q = tx.select(["user_id", "ts", "amount"]).aggregate({"amount": ["sum"]})

        assert [f.name for f in resolve(q).features] == ["user_id", "amount_sum"]

    def test_outputs_carry_the_prefix_and_their_name_without_it(self):
        q = labels.select(["is_fraud"]).join(spend(), on=["user_id"], prefix="d30_")

        assert resolve(q).features[1] == ResolvedFeature(
            "d30_amount_sum", "amount_sum", "decimal(20,2)", 1, AGGREGATE
        )

    @pytest.mark.parametrize(
        ("function", "source", "expected"),
        [
            ("count", "string", "bigint"),
            ("avg", "int", "double"),
            ("avg", "decimal(10,2)", "decimal(14,6)"),
            ("avg", "decimal(38,36)", "decimal(38,38)"),
            ("sum", "int", "bigint"),
            ("sum", "bigint", "bigint"),
            ("sum", "float", "double"),
            ("sum", "double", "double"),
            ("sum", "decimal(10,2)", "decimal(20,2)"),
            ("sum", "decimal(30,2)", "decimal(38,2)"),
            ("sum", "decimal", "decimal(20,0)"),
            ("min", "timestamp", "timestamp"),
            ("max", "string", "string"),
            ("greatest", "bigint", "bigint"),
        ],
    )
    def test_aggregate_output_type(self, function, source, expected):
        assert aggregate_output_type(function, source) == expected

    def test_a_query_loaded_with_a_collect_and_an_aggregate(self):
        q = tx.select(["amount"]).collect(3)
        q._aggregate = {"amount": ["sum"]}

        with pytest.raises(AggregateWithCollectError):
            resolve(q)


class TestCollect:
    def test_spec(self):
        node = resolve(tx.select(["user_id", "amount", "category"]).collect(3)).root

        assert node.collect.n == 3
        assert node.collect.order_by == ColumnRef(0, "ts", "timestamp")
        assert node.collect.ascending is False
        assert node.collect.fields == (
            ColumnRef(0, "ts", "timestamp"),
            ColumnRef(0, "amount", "decimal(10,2)"),
            ColumnRef(0, "category", "string"),
        )
        assert node.collect.output_name == "transactions_collect"
        assert node.collect.output_name == collect_output_name("transactions")
        assert node.collect.output_type == (
            "array<struct<ts:timestamp,amount:decimal(10,2),category:string>>"
        )

    def test_a_selected_order_column_is_one_field(self):
        node = resolve(tx.select(["user_id", "ts", "amount"]).collect(3, ascending=True)).root

        assert [f.name for f in node.collect.fields] == ["ts", "amount"]
        assert node.collect.ascending is True
        assert [o.name for o in node.outputs] == ["user_id", "transactions_collect"]

    def test_the_entity_key_is_the_primary_key_without_the_order_column(self):
        node = resolve(tx.select(["amount"]).collect(3)).root

        assert node.is_history
        assert node.entity_key == ("user_id",)
        assert node.order_column == "ts"
        assert node.folded_columns == {"ts", "amount"}

    def test_output(self):
        q = labels.select(["is_fraud"]).join(
            tx.select(["amount"]).collect(3), on=["user_id"], prefix="last_"
        )

        assert resolve(q).features[1] == ResolvedFeature(
            "last_transactions_collect",
            "transactions_collect",
            "array<struct<ts:timestamp,amount:decimal(10,2)>>",
            1,
            COLLECT,
        )


class TestFeatureOrder:
    def test_ad_hoc_puts_the_outputs_where_the_first_folded_feature_was_selected(self):
        q = tx.select(["amount", "user_id", "category"]).collect(3)

        assert [f.name for f in resolve(q, AD_HOC).features] == ["transactions_collect", "user_id"]

    def test_persisted_puts_the_outputs_after_the_keys(self):
        q = tx.select(["amount", "user_id", "category"]).collect(3)

        assert [f.name for f in resolve(q, PERSISTED).features] == [
            "user_id",
            "transactions_collect",
        ]

    def test_ad_hoc_lists_an_aggregate_that_folds_no_selected_feature_last(self):
        q = (
            labels.select(["is_fraud"])
            .join(tx.select(["user_id"]).aggregate({"*": ["count"]}), on=["user_id"])
            .join(customers.select(["country"]), on=["user_id"])
        )

        assert [f.name for f in resolve(q, AD_HOC).features] == [
            "is_fraud",
            "user_id",
            "country",
            "count",
        ]
        assert [f.name for f in resolve(q, PERSISTED).features] == [
            "is_fraud",
            "user_id",
            "count",
            "country",
        ]
        assert [o.name for o in resolve(q, AD_HOC).node(1).outputs] == ["user_id", "count"]


class TestFilters:
    def test_values_have_the_type_of_the_column(self):
        q = tx.select(["amount"]).filter(
            (tx.amount > "1.5") & (tx.ts >= "2026-01-01") & (tx.fee == 3.0) & (tx.score < 2)
        )

        found = conditions(resolve(q).root.filter)

        assert found == (
            Comparison(ColumnRef(0, "amount", "decimal(10,2)"), "GREATER_THAN", Decimal("1.5")),
            Comparison(
                ColumnRef(0, "ts", "timestamp"), "GREATER_THAN_OR_EQUAL", datetime(2026, 1, 1)
            ),
            Comparison(ColumnRef(0, "fee", "int"), "EQUALS", 3),
            Comparison(ColumnRef(0, "score", "double"), "LESS_THAN", 2.0),
        )
        assert [type(c.value) for c in found] == [Decimal, datetime, int, float]

    def test_the_tree_keeps_the_grouping(self):
        a, b, c = tx.fee > 1, tx.tip > 2, tx.score > 3

        tree = resolve(tx.select(["amount"]).filter(a & (b | c))).root.filter

        assert isinstance(tree, BoolOp) and tree.op == "AND"
        assert tree.left.column.name == "fee"
        assert isinstance(tree.right, BoolOp) and tree.right.op == "OR"
        assert [c.column.name for c in conditions(tree.right)] == ["tip", "score"]
        assert len(conjuncts(tree)) == 2

    def test_a_second_filter_call_is_anded(self):
        tree = resolve(tx.select(["amount"]).filter(tx.fee > 1).filter(tx.tip > 2)).root.filter

        assert tree.op == "AND"
        assert [c.column.name for c in conjuncts(tree)] == ["fee", "tip"]

    def test_comparison_of_two_columns(self):
        q = (
            labels.select(["is_fraud"])
            .join(customers.select(["tier"]), on=["user_id"])
            .filter(labels.ts >= customers.updated)
        )

        assert resolve(q).root.filter == ColumnComparison(
            ColumnRef(0, "ts", "timestamp"),
            "GREATER_THAN_OR_EQUAL",
            ColumnRef(1, "updated", "timestamp"),
        )
        assert [c.name for c in columns_read(resolve(q).root.filter)] == ["ts", "updated"]

    def test_isin(self):
        column = ColumnRef(0, "fee", "int")

        def resolved(values):
            return resolve(tx.select(["amount"]).filter(tx.fee.isin(values))).root.filter

        assert resolved([1, "2"]) == InList(column, (1, 2), False)
        assert resolved([1, None]) == InList(column, (1,), True)
        assert resolved([None]) == NullTest(column, True)
        with pytest.raises(FilterError, match="needs a list of values"):
            resolved([])

    def test_none_is_a_null_test(self):
        column = ColumnRef(0, "fee", "int")

        assert resolve(tx.select(["amount"]).filter(tx.fee == None)).root.filter == NullTest(
            column, True
        )
        assert resolve(tx.select(["amount"]).filter(tx.fee != None)).root.filter == NullTest(
            column, False
        )
        with pytest.raises(FilterError, match="cannot be compared with None"):
            resolve(tx.select(["amount"]).filter(tx.fee > None))

    def test_like(self):
        tree = resolve(tx.select(["amount"]).filter(tx.category.like("gro%"))).root.filter

        assert tree == Comparison(ColumnRef(0, "category", "string"), "LIKE", "gro%")
        with pytest.raises(FilterError, match="needs a string column"):
            resolve(tx.select(["amount"]).filter(tx.fee.like("1%")))
        with pytest.raises(FilterError, match="needs a pattern"):
            resolve(tx.select(["amount"]).filter(tx.category.like(5)))

    def test_isin_and_like_do_not_take_a_feature(self):
        with pytest.raises(FilterError, match="cannot compare two features"):
            resolve(tx.select(["amount"]).filter(Filter(tx.fee, Filter.IN, tx.tip)))
        with pytest.raises(FilterError, match="cannot compare two features"):
            resolve(tx.select(["amount"]).filter(tx.category.like(tx.category)))

    def test_a_value_outside_the_range_of_the_column_itself(self):
        # RonSQL refuses the statement of such a comparison, so the query is
        # refused before one is made.
        narrow = hops.Table.declare(
            "shop",
            "narrow",
            {
                "id": "bigint",
                "ts": "datetime",
                "amount": "tinyint",
                "qty": "int unsigned",
                "price": "decimal(10,2) unsigned",
            },
            ["id", "ts"],
            event_time="ts",
        )

        def counted(condition):
            return resolve(narrow.select([]).filter(condition).aggregate({"*": ["count"]}))

        assert counted(narrow.amount == 127).root.filter.value == 127
        assert counted(narrow.qty.isin([0, 2**32 - 1])).root.filter.values == (0, 2**32 - 1)
        with pytest.raises(LiteralError, match="filter on narrow.amount: 200 is outside"):
            counted(narrow.amount == 200)
        with pytest.raises(LiteralError, match="filter on narrow.qty"):
            counted(narrow.qty > -1)
        with pytest.raises(LiteralError, match="filter on narrow.qty"):
            counted(narrow.qty.isin([1, 2**32]))
        with pytest.raises(LiteralError, match="filter on narrow.price"):
            counted(narrow.price >= "-0.01")

    def test_a_value_that_does_not_fit_the_column(self):
        with pytest.raises(LiteralError, match="filter on transactions.fee"):
            resolve(tx.select(["amount"]).filter(tx.fee > "abc"))
        with pytest.raises(LiteralError, match="filter on transactions.category"):
            resolve(tx.select(["amount"]).filter(tx.category.isin(["a", "b\\c"])))

    def test_each_node_keeps_its_own_filter(self):
        q = (
            labels.select(["is_fraud"])
            .filter(labels.is_fraud == True)
            .join(customers.select(["tier"]).filter(customers.tier > 1), on=["user_id"])
        )

        resolved = resolve(q)

        assert resolved.root.filter == Comparison(
            ColumnRef(0, "is_fraud", "boolean"), "EQUALS", True
        )
        assert resolved.node(1).filter == Comparison(ColumnRef(1, "tier", "int"), "GREATER_THAN", 1)

    def test_a_feature_of_the_nodes_own_table_is_that_nodes_column(self):
        q = (
            tx.select(["amount"])
            .filter(tx.amount > 0)
            .join(tx.select(["fee"]).filter(tx.fee > 0), on=["user_id", "ts"], prefix="b_")
        )

        resolved = resolve(q)

        assert resolved.root.filter.column == ColumnRef(0, "amount", "decimal(10,2)")
        assert resolved.node(1).filter.column == ColumnRef(1, "fee", "int")

    def test_a_feature_of_another_table_is_a_column_of_its_first_node(self):
        q = (
            labels.select(["is_fraud"])
            .join(customers.select(["tier"]), on=["user_id"], prefix="a_")
            .join(customers.select(["tier"]), on=["user_id"], prefix="b_")
            .filter(customers.tier == 1)
        )

        assert resolve(q).root.filter.column == ColumnRef(1, "tier", "int")

    def test_a_feature_taken_from_the_query_is_the_column_of_its_join(self):
        q = (
            labels.select(["is_fraud"])
            .join(customers.select(["tier"]), on=["user_id"], prefix="a_")
            .join(customers.select(["tier"]), on=["user_id"], prefix="b_")
        )

        assert resolve(q.filter(q["a_tier"] == 1)).root.filter.column == ColumnRef(1, "tier", "int")

    def test_a_feature_taken_from_another_join_of_its_table_is_refused(self):
        # The filter of the root reads a table of the first node that has it,
        # which is not the join the feature was taken from.
        q = (
            labels.select(["is_fraud"])
            .join(customers.select(["tier"]), on=["user_id"], prefix="a_")
            .join(customers.select(["tier"]), on=["user_id"], prefix="b_")
        )
        q.filter(q["b_tier"] == 1)

        with pytest.raises(AmbiguousFeatureError, match="on the query of that join"):
            resolve(q)

    def test_a_feature_taken_from_a_join_of_the_roots_own_table_is_refused(self):
        q = (
            tx.select(["amount"])
            .aggregate({"amount": ["sum"]})
            .join(tx.select(["fee"]), on=["user_id", "ts"], prefix="j_")
        )
        q.filter(q["j_fee"] > 0)

        with pytest.raises(AmbiguousFeatureError, match="on the query of that join"):
            resolve(q)

    def test_the_filter_of_a_join_can_be_written_on_its_own_query(self):
        second = customers.select(["tier"]).filter(customers.tier == 1)
        q = (
            labels.select(["is_fraud"])
            .join(customers.select(["tier"]), on=["user_id"], prefix="a_")
            .join(second, on=["user_id"], prefix="b_")
        )

        assert resolve(q).node(2).filter.column == ColumnRef(2, "tier", "int")

    def test_a_feature_without_a_table_is_found_by_name(self):
        q = (
            labels.select(["is_fraud"])
            .join(customers.select(["country"]), on=["user_id"])
            .filter((Feature("tier") == 1) & (Feature("user_id") == 2))
        )

        assert [c.column for c in conditions(resolve(q).root.filter)] == [
            ColumnRef(1, "tier", "int"),
            ColumnRef(0, "user_id", "bigint"),
        ]

    def test_a_filtered_feature_that_does_not_exist(self):
        base = labels.select(["is_fraud"])

        with pytest.raises(FeatureNotFoundError, match="`nope` not found in any of the tables"):
            resolve(labels.select(["is_fraud"]).filter(Feature("nope") == 1))
        with pytest.raises(FeatureNotFoundError, match="of table customers not found in main"):
            resolve(base.filter(customers.tier == 1))
        with pytest.raises(FeatureNotFoundError, match="`nope` not found in table chargebacks"):
            resolve(labels.select(["is_fraud"]).filter(Feature("nope", table=labels) == 1))

    @pytest.mark.parametrize(
        "logic",
        [
            Logic(Logic.AND, left_f=Feature("fee") > 1),
            Logic(Logic.SINGLE, left_f=Feature("fee") > 1, right_f=Feature("fee") > 1),
            Logic(Logic.SINGLE, left_l=Logic._Single(Feature("fee") > 1)),
            Logic("XOR", left_f=Feature("fee") > 1, right_f=Feature("fee") > 1),
            Logic(
                Logic.OR,
                left_f=Feature("fee") > 1,
                left_l=Logic._Single(Feature("fee") > 1),
                right_f=Feature("fee") > 1,
            ),
        ],
    )
    def test_a_malformed_filter(self, logic):
        with pytest.raises(FilterError):
            resolve(tx.select(["amount"]).filter(logic))

    def test_filter_helpers(self):
        a = Comparison(ColumnRef(0, "a", "int"), "EQUALS", 1)
        b = Comparison(ColumnRef(1, "b", "int"), "EQUALS", 2)
        c = ColumnComparison(ColumnRef(0, "a", "int"), "LESS_THAN", ColumnRef(1, "b", "int"))

        assert conjunction([]) is None
        assert conjunction([a]) is a
        assert conjuncts(conjunction([a, b, c])) == (a, b, c)
        assert conjuncts(BoolOp("OR", a, b)) == (BoolOp("OR", a, b),)
        assert conjuncts(None) == ()
        assert conditions(BoolOp("OR", a, BoolOp("AND", b, c))) == (a, b, c)

    def test_the_filter_of_a_history_splits_by_the_columns_it_reads(self):
        own = tx.amount > 0
        other = customers.tier == 1
        q = (
            tx.select(["amount"])
            .aggregate({"amount": ["sum"]})
            .filter(own & other)
            .join(customers.select(["country"]), on=["user_id"])
        )

        inside, outside, mixed = history_filter_parts(resolve(q).root)

        assert [c.column.name for c in inside] == ["amount"]
        assert [c.column.name for c in outside] == ["tier"]
        assert mixed == ()


class TestPointInTime:
    def test_root_and_every_direct_join_have_an_event_time(self):
        q = (
            labels.select(["is_fraud"])
            .join(spend(), on=["user_id"])
            .join(customers.select(["tier"]), on=["user_id"])
        )

        assert resolve(q).point_in_time

    def test_not_without_joins(self):
        assert not resolve(tx.select(["amount"])).point_in_time

    def test_not_when_the_root_has_no_event_time(self):
        q = orders.select(["total"]).join(
            customers.select(["tier"]), left_on=["buyer"], right_on=["user_id"]
        )

        assert not resolve(q).point_in_time

    def test_not_when_a_direct_join_has_no_event_time(self):
        q = (
            labels.select(["is_fraud"])
            .join(customers.select(["tier"]), on=["user_id"])
            .join(profiles.select(["age"]), on=["user_id"])
        )

        assert not resolve(q).point_in_time


class TestServingKeys:
    def test_the_primary_key_of_the_root(self):
        assert resolve(tx.select(["amount"])).serving_keys == (
            ServingKey("user_id", 0, "bigint", True, "", None),
            ServingKey("ts", 0, "timestamp", True, "", None),
        )

    def test_without_the_order_column_of_a_history(self):
        assert resolve(tx.select(["amount"]).collect(3)).serving_keys == (
            ServingKey("user_id", 0, "bigint", True, "", None),
        )
        assert resolve(spend()).serving_keys == (
            ServingKey("user_id", 0, "bigint", True, "", None),
        )

    def test_a_join_on_a_key_column_of_the_root_takes_its_value_from_there(self):
        q = labels.select(["is_fraud"]).join(
            customers.select(["tier"]), on=["user_id"], prefix="c_"
        )

        keys = resolve(q).serving_keys

        assert keys[2] == ServingKey("user_id", 1, "bigint", False, "c_", "user_id")
        assert [k.required_serving_key for k in keys] == ["user_id", "ts", "user_id"]

    def test_a_join_on_another_column_of_the_root_needs_its_key_from_the_caller(self):
        q = orders.select(["total"]).join(
            customers.select(["tier"]), left_on=["buyer"], right_on=["user_id"], prefix="c_"
        )

        keys = resolve(q).serving_keys

        assert keys == (
            ServingKey("order_id", 0, "bigint", True, "", None),
            ServingKey("user_id", 1, "bigint", True, "c_", "buyer"),
        )
        assert [k.required_serving_key for k in keys] == ["order_id", "c_user_id"]

    def test_a_history_joined_on_its_entity_key(self):
        q = labels.select(["is_fraud"]).join(spend(), on=["user_id"])

        assert resolve(q).serving_keys[2:] == (
            ServingKey("user_id", 1, "bigint", False, "", "user_id"),
        )

    def test_a_key_column_the_join_leaves_out_is_required_under_a_free_name(self):
        q = labels.select(["is_fraud"]).join(tx.select(["amount"]), on=["user_id"])

        keys = resolve(q).serving_keys

        assert keys[2:] == (
            ServingKey("user_id", 1, "bigint", False, "", "user_id"),
            ServingKey("ts", 1, "timestamp", True, "transactions_1_", None),
        )
        assert keys[3].required_serving_key == "transactions_1_ts"

    def test_the_free_name_is_not_one_that_is_taken_too(self):
        accounts = hops.Table.declare(
            "shop",
            "accounts",
            {"id": "bigint", "owners_1_id": "bigint", "owner_id": "bigint"},
            ["id", "owners_1_id"],
        )
        owners = hops.Table.declare("shop", "owners", {"id": "bigint", "tier": "int"}, ["id"])
        q = accounts.select(["owner_id"]).join(
            owners.select(["tier"]), left_on=["owner_id"], right_on=["id"]
        )

        keys = resolve(q).serving_keys

        assert [key.required_serving_key for key in keys] == ["id", "owners_1_id", "owners_1_2_id"]
        assert keys[2] == ServingKey("id", 1, "bigint", True, "owners_1_2_", "owner_id")

    def test_the_prefix_of_the_join_frees_the_name(self):
        q = labels.select(["is_fraud"]).join(tx.select(["amount"]), on=["user_id"], prefix="t_")

        assert resolve(q).serving_keys[3] == ServingKey("ts", 1, "timestamp", True, "t_", None)

    def test_tables_under_a_nested_join_give_no_keys(self):
        assert resolve(snowflake()).serving_keys == (
            ServingKey("user_id", 0, "bigint", True, "", None),
            ServingKey("region_id", 1, "int", True, "", "region_id"),
        )

    def test_a_node_with_only_labels_gives_no_keys(self):
        q = tx.select(["amount"]).collect(3).join(labels.select(["is_fraud"]), on=["user_id", "ts"])
        resolved = resolve(q, PERSISTED)

        assert len(resolved.serving_keys) == 3
        assert serving_keys(resolved, label_only_nodes={1}) == (
            ServingKey("user_id", 0, "bigint", True, "", None),
        )

    def test_of_a_root_with_only_labels_the_keys_others_join_on_are_kept(self):
        resolved = resolve(labels.select(["is_fraud"]).join(spend(), on=["user_id"]))

        assert serving_keys(resolved, label_only_nodes=[0]) == (
            ServingKey("user_id", 0, "bigint", True, "", None),
            ServingKey("user_id", 1, "bigint", False, "", "user_id"),
        )


class TestBackendNames:
    def test_the_root_can_be_given_a_prefix(self):
        resolved = resolve(spend(), PERSISTED, root_prefix="f_")

        assert resolved.root.prefix == "f_"
        assert resolved.features == (
            ResolvedFeature("f_amount_sum", "amount_sum", "decimal(20,2)", 0, AGGREGATE),
        )
        assert resolved.serving_keys == (ServingKey("user_id", 0, "bigint", True, "", None),)

    def test_a_root_prefix_is_checked_like_the_prefix_of_a_join(self):
        with pytest.raises(JoinPrefixError):
            resolve(spend(), root_prefix="f`")
        assert resolve(spend(), root_prefix="").root.prefix is None

    def test_derived_names_can_use_another_name_than_the_tables(self):
        events_1 = hops.Table.declare(
            "fs",
            "events_1",
            {"entity_id": "bigint", "event_time": "datetime", "amount": "bigint"},
            ["entity_id", "event_time"],
            event_time="event_time",
        )
        q = (
            events_1.select(["amount"])
            .join(events_1.select(["amount"]).collect(5), on=["entity_id"])
            .join(events_1.select(["amount"]), on=["entity_id", "event_time"])
        )

        plain = resolve(q)
        named = resolve(q, name_of=lambda table: table.name.rsplit("_", 1)[0])

        assert [f.name for f in plain.features] == ["amount", "events_1_collect", "events_1_amount"]
        assert [f.name for f in named.features] == ["amount", "events_collect", "events_amount"]
        assert named.node(1).collect.output_name == "events_collect"
        assert named.node(2).prefix == "events_"
        assert named.node(1).table.name == "events_1"


class TestBooleans:
    """A boolean column is a tinyint to the server and can be declared a boolean."""

    def flags(self, kind):
        schema = TableSchema.from_json(
            {
                "database": "shop",
                "table": "flags",
                "columns": [
                    {"name": "id", "type": {"kind": "integer", "bits": 64}, "nullable": False},
                    {"name": "on", "type": kind},
                ],
                "primaryKey": ["id"],
            }
        )
        return hops.Table(schema)

    @pytest.mark.parametrize(
        ("kind", "feature_type", "value"),
        [({"kind": "integer", "bits": 8}, "int", 1), ({"kind": "boolean"}, "boolean", True)],
    )
    def test_a_filter_on_true(self, kind, feature_type, value):
        flags = self.flags(kind)

        tree = resolve(flags.select(["id"]).filter(flags.on == True)).root.filter

        assert tree == Comparison(ColumnRef(0, "on", feature_type), "EQUALS", value)
        assert type(tree.value) is type(value)
        for dialect in ("ronsql", "duckdb", "spark"):
            assert render_literal(tree.value, tree.column.type, dialect) == "1"

    @pytest.mark.parametrize("kind", [{"kind": "integer", "bits": 8}, {"kind": "boolean"}])
    def test_a_list_of_both_values(self, kind):
        flags = self.flags(kind)

        tree = resolve(flags.select(["id"]).filter(flags.on.isin([False, 1]))).root.filter

        assert [render_literal(v, tree.column.type, "ronsql") for v in tree.values] == ["0", "1"]


ONLINE_CASES = Path(__file__).parent / "fixtures" / "backend" / "online"
# A RonDB column for each feature type of the cases. A feature group keeps an
# array in a binary column online.
CASE_COLUMNS = {
    "bigint": "bigint",
    "int": "int",
    "string": "varchar(100)",
    "timestamp": "datetime(6)",
    "binary": "varbinary(100)",
    "array<string>": "varbinary(100)",
}
JOIN_CASES = sorted(
    path.stem
    for path in ONLINE_CASES.glob("*.json")
    if path.stem != "manifest" and not path.stem.startswith("definition_")
)
DEFINITION_CASES = sorted(path.stem for path in ONLINE_CASES.glob("definition_*.json"))


def backend_case(name):
    return json.loads((ONLINE_CASES / f"{name}.json").read_text())


def backend_tables(case):
    return {
        fg["id"]: hops.Table.declare(
            f"golden_{fg['featurestoreId']}_fs",
            f"{fg['name']}_{fg['version']}",
            {f["name"]: CASE_COLUMNS[f["type"]] for f in fg["features"]},
            [f["name"] for f in fg["features"] if f["primary"]],
            event_time=fg["eventTime"],
        )
        for fg in case["fgs"]
    }


def feature_group_name(table):
    return table.name.rsplit("_", 1)[0]


def collected_fields(feature_type):
    """Field names of `array<struct<name:type,...>>`, for types without commas."""
    return [field.split(":")[0] for field in feature_type[len("array<struct<") : -2].split(",")]


def backend_query(case):
    """The query behind the joins and filters of an exported case."""
    tables = backend_tables(case)
    joins = sorted(case["joins"], key=lambda join: join["index"])
    queries = {}
    for join in joins:
        table = tables[join["fg"]]
        if join["collectN"] is not None:
            values = collected_fields(join["features"][-1]["type"])[1:]
            query = table.select(values)
        elif join["aggregate"]:
            query = table.select([])
        else:
            query = table.select([feature["name"] for feature in join["features"]])
        queries[join["index"]] = query
    for row in case["filters"]:
        # A row without a join index is on the first join of its feature group.
        index = next(
            join["index"]
            for join in joins
            if join["fg"] == row["fg"] and row["joinIndex"] in (None, join["index"])
        )
        feature = tables[row["fg"]][row["feature"]]
        queries[index].filter(Filter(feature, row["condition"], row["value"]))
    for join in joins:
        query = queries[join["index"]]
        if join["collectN"] is not None:
            query.collect(join["collectN"], order_by=join["orderBy"], ascending=join["ascending"])
        elif join["aggregate"]:
            query.aggregate(join["aggregate"], window=join["window"])
        if join["index"] != 0:
            queries[join["parent"]].join(
                query,
                left_on=[left for left, _ in join["on"]],
                right_on=[right for _, right in join["on"]],
                join_type=join["type"].lower(),
                prefix=join["prefix"],
            )
    return queries[0], joins[0]["prefix"]


class TestBackendCases:
    """The inputs of the backend's exported serving cases can be written as
    queries, and resolve to the join rows, features and keys the cases state."""

    @pytest.fixture(autouse=True)
    def limits_of_the_cases(self, monkeypatch):
        monkeypatch.setattr(validate, "MAX_COLLECT_N", 50)
        monkeypatch.setattr(validate, "MAX_COLLECT_CELLS", 100)

    def test_the_cases_are_there(self):
        assert len(JOIN_CASES) == 31
        assert len(DEFINITION_CASES) == 14

    @pytest.mark.parametrize("name", DEFINITION_CASES)
    def test_definition(self, name):
        case = backend_case(name)
        definition = case["definition"]
        table = backend_tables(case)[definition["fg"]]
        assert (case["maxCollectN"], case["maxCollectCells"]) == (50, 100)

        def define():
            query = table.select(definition["sourceFeatures"])
            if definition["collectN"] is not None:
                query.collect(
                    definition["collectN"],
                    order_by=definition["orderBy"],
                    ascending=definition["ascending"],
                )
            if definition["aggregate"]:
                query.aggregate(definition["aggregate"], window=definition["window"])
            return resolve(query, PERSISTED)

        if case["expectedError"] is None:
            assert define().root.is_history
        else:
            with pytest.raises(QueryError) as refused:
                define()
            assert refused.value.code == case["expectedError"]

    @pytest.mark.parametrize("name", [name for name in JOIN_CASES if name != "filter_or_rejected"])
    def test_joins(self, name):
        case = backend_case(name)
        query, root_prefix = backend_query(case)

        def resolved_case():
            return resolve(query, PERSISTED, root_prefix=root_prefix, name_of=feature_group_name)

        if name in ("filter_backslash_rejected", "filter_control_rejected"):
            # The backend refuses these when it builds the online statement;
            # here no statement of any dialect takes such a string.
            with pytest.raises(LiteralError, match="control character or a backslash"):
                resolved_case()
            return
        if case["expectedError"] is not None:
            with pytest.raises(QueryError) as refused:
                resolved_case()
            assert refused.value.code == case["expectedError"]
            return

        resolved = resolved_case()
        stated = {join["index"]: join for join in case["joins"]}

        assert len(resolved.nodes) == len(stated)
        for join in stated.values():
            node = resolved.node(join["index"])
            assert node.alias == f"fg{join['index']}"
            assert node.parent_id == (None if join["index"] == 0 else join["parent"])
            assert node.prefix == (join["prefix"] or None)
            assert feature_group_name(node.table) == case["fgs"][join["fg"] - 1]["name"]
            assert [output.source for output in node.outputs] == [
                feature["name"] for feature in join["features"]
            ]
            for output, feature in zip(node.outputs, join["features"]):
                assert output.name == join["prefix"] + feature["name"]
                assert feature["type"] in (None, output.type)
            if join["collectN"] is not None:
                assert node.collect.n == join["collectN"]
                assert node.collect.order_by.name == join["orderBy"]
                assert node.collect.ascending == join["ascending"]
            if join["aggregate"]:
                assert node.aggregate.window_seconds == join["window"]
        for parent in resolved.nodes:
            for joined in parent.joins:
                join = stated[joined.right.id]
                assert joined.type == join["type"]
                if join["on"]:
                    assert [[key.left.name, key.right.name] for key in joined.on] == join["on"]
        label_only = {
            join["index"]
            for join in case["joins"]
            if join["features"] and all(feature["label"] for feature in join["features"])
        }
        keys = serving_keys(resolved, label_only)
        for statement in case["expected"]["statements"]:
            index = statement["preparedStatementIndex"]
            assert [key.feature_name for key in keys if key.node_id == index] == [
                parameter["name"] for parameter in statement["preparedStatementParameters"]
            ]

    def test_a_filter_on_one_of_two_joins_of_a_table_is_that_nodes(self):
        query, root_prefix = backend_query(backend_case("self_join_filter_scope"))

        resolved = resolve(query, PERSISTED, root_prefix=root_prefix, name_of=feature_group_name)

        assert resolved.root.filter is None
        assert resolved.node(1).filter == Comparison(
            ColumnRef(1, "amount", "bigint"), "GREATER_THAN", 10
        )
        assert history_filter_parts(resolved.node(1))[0] == (resolved.node(1).filter,)

    def test_a_filter_with_or_resolves_and_is_not_a_plain_conjunct(self):
        # filter_or_rejected states only that the filters hold an OR, without
        # its operands; refusing it is up to the plan of the online statement.
        case = backend_case("filter_or_rejected")
        assert case["filters"][0]["logic"] == "OR"
        events = backend_tables(case)[1]
        q = events.select([]).aggregate(case["joins"][0]["aggregate"])
        q.filter((events.amount > 1) | (events.fee > 1))

        inside = history_filter_parts(resolve(q, PERSISTED, root_prefix="f_").root)[0]

        assert len(inside) == 1
        assert isinstance(inside[0], BoolOp) and inside[0].op == "OR"
