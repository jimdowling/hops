# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""One refusal per rule of `hops.validate`, and the case next to it that passes."""

import dataclasses

import pytest

import hops
from hops import errors, validate
from hops.resolve import AliasConvention, resolve
from hops.sql.model import ColumnRef, JoinKey, ResolvedJoin, ResolvedQuery, flatten


def table(name, columns, primary_key, event_time="ts", **options):
    return hops.Table.declare("shop", name, columns, primary_key, event_time=event_time, **options)


TX_COLUMNS = {
    "user_id": "bigint",
    "ts": "datetime(6)",
    "amount": "decimal(10,2)",
    "fee": "int",
    "tip": "int",
    "category": "varchar(32)",
    "payload": "varbinary(64)",
    "day": "date",
}
tx = table("transactions", TX_COLUMNS, ["user_id", "ts"])
labels = table(
    "chargebacks",
    {"user_id": "bigint", "ts": "datetime(6)", "is_fraud": "boolean", "merchant": "bigint"},
    ["user_id", "ts"],
)
customers = table(
    "customers",
    {"user_id": "bigint", "tier": "int", "region_id": "int", "updated": "datetime"},
    ["user_id"],
    event_time="updated",
)
regions = table(
    "regions",
    {"region_id": "int", "name": "varchar(32)", "updated": "datetime"},
    ["region_id"],
    event_time="updated",
)
profiles = table("profiles", {"user_id": "bigint", "age": "int"}, ["user_id"], event_time=None)


def collected(n=3, **options):
    return tx.select(["amount"]).collect(n, **options)


def summed(window=None):
    return tx.select(["amount"]).aggregate({"amount": ["sum"]}, window=window)


class TestBase:
    def test_every_refusal_is_a_query_error(self):
        for name in dir(errors):
            cls = getattr(errors, name)
            if isinstance(cls, type) and name.startswith(("Collect", "Aggregate", "History")):
                assert issubclass(cls, errors.QueryError), name
        assert issubclass(errors.CollectTooWideError, errors.CollectError)
        assert issubclass(errors.AggregateTypeError, errors.AggregateError)
        assert issubclass(errors.NestedHistoryError, errors.PushdownShapeError)
        assert not issubclass(errors.QueryError, errors.RonDBError)

    def test_errors_carry_the_code_of_the_backend(self):
        assert errors.QueryError.code is None
        assert issubclass(errors.QueryError, ValueError)
        assert errors.CollectTooLargeError.code == "COLLECT_N_TOO_LARGE"
        assert errors.CollectKeyLayoutError.code == "COLLECT_NO_SERVABLE_INDEX"
        assert errors.AggregateTypeError.code == "AGGREGATE_INVALID"
        assert errors.AggregateWindowExceedsTtlError.code == "AGGREGATE_WINDOW_EXCEEDS_TTL"
        assert errors.NestedHistoryError.code == "PUSHDOWN_PIT_UNSUPPORTED"
        assert errors.JoinKeyPartialPrimaryKeyError.code == "JOIN_ON_PARTIAL_PRIMARY_KEY"
        assert errors.LiteralError.code is None

    def test_limits_are_the_defaults_of_the_backend(self):
        assert validate.MAX_COLLECT_N == 1000
        assert validate.MAX_COLLECT_CELLS == 20000
        assert validate.MAX_AGGREGATE_WINDOW_SECONDS == 100 * 365 * 24 * 3600


class TestCollect:
    def test_a_collect_that_passes(self):
        assert validate.check_collect(tx, ["user_id", "amount"], 3, None) == "ts"
        assert resolve(collected()).root.collect.n == 3

    @pytest.mark.parametrize("n", [0, -1, True, 2.5, "3"])
    def test_n_is_a_positive_integer(self, n):
        with pytest.raises(errors.CollectInvalidNError):
            validate.check_collect(tx, ["amount"], n, None)

    def test_n_above_the_maximum(self, monkeypatch):
        assert resolve(collected(1000)).root.collect.n == 1000
        with pytest.raises(errors.CollectTooLargeError, match="exceeds the maximum allowed"):
            resolve(collected(1001))

        monkeypatch.setattr(validate, "MAX_COLLECT_N", 5)
        with pytest.raises(errors.CollectTooLargeError):
            resolve(collected(6))

    def test_too_many_cells(self, monkeypatch):
        wide = table(
            "wide",
            {"user_id": "bigint", "ts": "datetime", **{f"f{i}": "int" for i in range(21)}},
            ["user_id", "ts"],
        )
        twenty = [f"f{i}" for i in range(20)]

        assert resolve(wide.select(twenty).collect(1000)) is not None
        with pytest.raises(errors.CollectTooWideError, match="21000 collected cells"):
            resolve(wide.select([*twenty, "f20"]).collect(1000))

        monkeypatch.setattr(validate, "MAX_COLLECT_CELLS", 8)
        with pytest.raises(errors.CollectTooWideError):
            resolve(tx.select(["amount", "fee", "tip"]).collect(3))

    def test_no_order_column(self):
        plain = table("plain", TX_COLUMNS, ["user_id", "ts"], event_time=None)

        with pytest.raises(errors.CollectNoOrderByError, match="has no event time"):
            resolve(plain.select(["amount"]).collect(3))
        assert resolve(plain.select(["amount"]).collect(3, order_by="ts")).root.order_column == "ts"

    def test_order_column_that_is_not_a_column(self):
        with pytest.raises(errors.CollectOrderByNotFoundError, match="'when' is not a column"):
            resolve(collected(order_by="when"))

    def test_nothing_to_collect(self):
        with pytest.raises(errors.CollectNoValueFeaturesError, match="nothing to collect"):
            resolve(tx.select(["user_id", "ts"]).collect(3))

    def test_a_binary_value_column(self):
        with pytest.raises(errors.CollectComplexTypeError, match="'payload' of type binary"):
            resolve(tx.select(["amount", "payload"]).collect(3))

    def test_the_order_column_has_to_end_the_primary_key(self):
        with pytest.raises(
            errors.CollectKeyLayoutError, match=r"found primary key \(user_id, ts\)"
        ):
            resolve(collected(order_by="day"))

        time_first = table("time_first", TX_COLUMNS, ["ts", "user_id"])
        with pytest.raises(errors.CollectKeyLayoutError):
            resolve(time_first.select(["amount"]).collect(3))

        only_time = table("only_time", TX_COLUMNS, ["ts"])
        with pytest.raises(errors.CollectKeyLayoutError):
            resolve(only_time.select(["amount"]).collect(3))


class TestAggregate:
    def test_an_aggregate_that_passes(self):
        validate.check_aggregate(tx, ["user_id", "amount"], {"amount": ["sum"]}, 3600)
        assert resolve(summed(3600)).root.aggregate.window_seconds == 3600

    def test_with_a_collect(self):
        resolved = resolve(collected())
        both = dataclasses.replace(resolved.root, aggregate=resolve(summed()).root.aggregate)

        with pytest.raises(errors.AggregateWithCollectError):
            validate.validate(dataclasses.replace(resolved, root=both, nodes=(both,)))

    def test_a_key_without_functions(self):
        with pytest.raises(errors.AggregateNoFunctionsError):
            validate.check_aggregate(tx, [], {"amount": []}, None)

    @pytest.mark.parametrize(
        ("spec", "message"),
        [
            ({"*": ["sum"]}, "supports only 'count'"),
            ({"fee,tip": ["sum"]}, "multi-feature keys support only"),
            ({"amount": ["median"]}, "unsupported aggregation function 'median'"),
            ({"amount": ["greatest"]}, "unsupported aggregation function 'greatest'"),
            ({"amount": [None]}, "unsupported aggregation function"),
        ],
    )
    def test_a_function_its_key_does_not_take(self, spec, message):
        with pytest.raises(errors.AggregateFunctionError, match=message):
            validate.check_aggregate(tx, [], spec, None)

    def test_a_key_of_several_features_names_two_or_more(self):
        with pytest.raises(errors.AggregateKeyError, match="two or more features"):
            validate.check_aggregate(tx, [], {"fee,": ["greatest"]}, None)

    def test_a_feature_that_is_not_a_column(self):
        with pytest.raises(errors.AggregateFeatureNotFoundError, match="'nope' is not a column"):
            resolve(tx.select(["amount"]).aggregate({"nope": ["sum"]}))
        with pytest.raises(errors.AggregateFeatureNotFoundError, match="'nope' is not a column"):
            resolve(tx.select([]).aggregate({"fee,nope": ["greatest"]}))

    @pytest.mark.parametrize(
        ("spec", "message"),
        [
            ({"category": ["sum"]}, "SUM requires a numeric feature"),
            ({"ts": ["avg"]}, "AVG requires a numeric feature"),
            ({"payload": ["min"]}, "MIN does not support the type 'binary'"),
            ({"payload": ["max"]}, "MAX does not support the type 'binary'"),
        ],
    )
    def test_a_function_that_does_not_apply_to_the_type(self, spec, message):
        with pytest.raises(errors.AggregateTypeError, match=message):
            resolve(tx.select([]).aggregate(spec))

    def test_min_max_and_count_take_any_ordered_type(self):
        q = tx.select([]).aggregate({"category": ["min", "max", "count"], "day": ["max"]})

        assert [o.type for o in resolve(q).root.aggregate.outputs] == [
            "string",
            "string",
            "bigint",
            "date",
        ]

    def test_greatest_and_least_take_integers(self):
        with pytest.raises(errors.AggregateOperandTypeError, match="operand 'amount'"):
            resolve(tx.select([]).aggregate({"fee,amount": ["greatest"]}))

    def test_two_outputs_with_one_name(self):
        named = table(
            "named",
            {
                "user_id": "bigint",
                "ts": "datetime",
                "a": "int",
                "b_c": "int",
                "a_b": "int",
                "c": "int",
            },
            ["user_id", "ts"],
        )
        spec = {"a,b_c": ["greatest"], "a_b,c": ["greatest"]}

        with pytest.raises(errors.AggregateDuplicateOutputError, match="'a_b_c_greatest'"):
            validate.check_aggregate(named, [], spec, None)
        with pytest.raises(errors.AggregateDuplicateOutputError, match="'amount_sum'"):
            validate.check_aggregate(tx, [], {"amount": ["sum", "SUM"]}, None)

    @pytest.mark.parametrize("window", [0, -60, True, 1.5, "60"])
    def test_the_window_is_a_positive_number_of_seconds(self, window):
        with pytest.raises(errors.AggregateWindowError):
            validate.check_aggregate(tx, [], {"amount": ["sum"]}, window)

    def test_window_above_the_maximum(self):
        longest = validate.MAX_AGGREGATE_WINDOW_SECONDS

        assert resolve(summed(longest)).root.aggregate.window_seconds == longest
        with pytest.raises(errors.AggregateWindowTooLongError, match="100 years"):
            resolve(summed(longest + 1))

    def test_no_event_time(self):
        plain = table("plain", TX_COLUMNS, ["user_id", "ts"], event_time=None)

        with pytest.raises(errors.AggregateNoEventTimeError, match="declare an event time"):
            resolve(plain.select(["amount"]).aggregate({"amount": ["sum"]}))
        with pytest.raises(errors.AggregateNoEventTimeError):
            resolve(plain.select(["amount"]).aggregate({"amount": ["sum"]}, window=60))

    def test_a_window_needs_a_timestamp_event_time(self):
        by_day = table("by_day", TX_COLUMNS, ["user_id", "day"], event_time="day")
        spec = {"amount": ["sum"]}

        assert resolve(by_day.select(["amount"]).aggregate(spec)).root.order_column == "day"
        with pytest.raises(errors.AggregateWindowEventTimeTypeError, match="has type 'date'"):
            resolve(by_day.select(["amount"]).aggregate(spec, window=86400))

    def test_window_longer_than_the_time_to_live(self):
        short = table("short", TX_COLUMNS, ["user_id", "ts"], ttl_seconds=3600, ttl_column="ts")
        spec = {"amount": ["sum"]}

        assert resolve(short.select(["amount"]).aggregate(spec, window=3600)) is not None
        with pytest.raises(errors.AggregateWindowExceedsTtlError, match="3600s"):
            resolve(short.select(["amount"]).aggregate(spec, window=3601))

    def test_the_event_time_has_to_end_the_primary_key(self):
        entity_only = table("entity_only", TX_COLUMNS, ["user_id"])
        with pytest.raises(errors.AggregateKeyLayoutError, match=r"found primary key \(user_id\)"):
            resolve(entity_only.select(["amount"]).aggregate({"amount": ["sum"]}))

        time_first = table("time_first", TX_COLUMNS, ["ts", "user_id"])
        with pytest.raises(errors.AggregateKeyLayoutError):
            resolve(time_first.select(["amount"]).aggregate({"amount": ["sum"]}))

    def test_a_selected_feature_without_a_function(self):
        with pytest.raises(errors.AggregateUncoveredFeatureError, match="'category'"):
            resolve(tx.select(["amount", "category"]).aggregate({"amount": ["sum"]}))

        covered = tx.select(["user_id", "ts", "fee", "tip"]).aggregate({"fee,tip": ["least"]})
        assert [f.name for f in resolve(covered).features] == ["user_id", "fee_tip_least"]


class TestShape:
    def test_shapes_that_pass(self):
        point_in_time = (
            labels.select(["is_fraud"])
            .join(summed(3600), on=["user_id"])
            .join(collected(), on=["user_id"], prefix="last_")
            .join(customers.select(["tier"]), on=["user_id"])
        )
        per_entity = summed(3600).join(profiles.select(["age"]), on=["user_id"])

        assert resolve(point_in_time).point_in_time
        assert not resolve(per_entity).point_in_time

    def test_a_history_under_a_nested_join(self):
        q = labels.select(["is_fraud"]).join(
            customers.select(["tier"]).join(summed(), on=["user_id"]), on=["user_id"]
        )

        with pytest.raises(errors.NestedHistoryError, match="join of table customers is nested"):
            resolve(q)

    def test_a_joined_history_with_joins_of_its_own(self):
        q = labels.select(["is_fraud"]).join(
            summed().join(customers.select(["tier"]), on=["user_id"]), on=["user_id"]
        )

        with pytest.raises(errors.NestedHistoryError, match="transactions is nested"):
            resolve(q)

    def test_a_history_root_can_have_joins(self):
        q = summed().join(customers.select(["tier"]), on=["user_id"])

        assert resolve(q).root.is_history

    def test_a_history_joined_on_a_column_outside_its_key(self):
        # The resolver refuses such keys, so the tree is changed by hand.
        resolved = resolve(labels.select(["is_fraud"]).join(summed(), on=["user_id"]))
        join = resolved.root.joins[0]
        off_key = ResolvedJoin(
            join.type,
            (JoinKey(ColumnRef(0, "merchant", "bigint"), ColumnRef(1, "fee", "int")),),
            join.right,
        )
        root = dataclasses.replace(resolved.root, joins=(off_key,))
        changed = dataclasses.replace(resolved, root=root, nodes=flatten(root))

        with pytest.raises(errors.HistoryJoinKeyError, match="cannot be joined on fee"):
            validate.validate(changed)
        validate.validate(resolved)

    def test_a_sibling_without_event_time(self):
        q = (
            labels.select(["is_fraud"])
            .join(summed(), on=["user_id"])
            .join(profiles.select(["age"]), on=["user_id"])
        )

        with pytest.raises(
            errors.HistorySiblingWithoutEventTimeError, match="table profiles has no event time"
        ):
            resolve(q)

    def test_a_condition_on_a_history_and_another_table(self):
        q = (
            summed()
            .filter((tx.fee > 0) | (customers.tier == 1))
            .join(customers.select(["tier"]), on=["user_id"])
        )

        with pytest.raises(errors.MixedHistoryFilterError, match="Combine the two with AND"):
            resolve(q)

    def test_the_root_filter_on_columns_of_a_joined_history(self):
        q = labels.select(["is_fraud"]).join(summed(), on=["user_id"]).filter(tx.fee > 0)

        with pytest.raises(
            errors.FilterOnHistoryColumnsError, match="Move the filter onto that table's own query"
        ):
            resolve(q)

        own = labels.select(["is_fraud"]).join(summed().filter(tx.fee > 0), on=["user_id"])
        assert resolve(own).node(1).filter.column == ColumnRef(1, "fee", "int")

    def test_the_filter_of_a_joined_history_on_another_table_in_a_point_in_time_query(self):
        q = labels.select(["is_fraud"]).join(
            summed().filter(labels.is_fraud == True), on=["user_id"]
        )

        with pytest.raises(errors.HistoryFilterForeignColumnsError):
            resolve(q)

    def test_a_history_root_joined_outside_its_entity_key(self):
        # profiles has no event time, so the query is not point-in-time.
        q = (
            tx.select(["fee"])
            .aggregate({"fee": ["sum"]})
            .join(profiles.select(["age"]), left_on=["fee"], right_on=["user_id"])
        )

        with pytest.raises(errors.HistoryRootJoinKeyError, match="no single value of the join key"):
            resolve(q)

    def test_a_point_in_time_collect_orders_by_the_event_time(self):
        by_day = table("by_day", TX_COLUMNS, ["user_id", "day"])
        q = labels.select(["is_fraud"]).join(
            by_day.select(["amount"]).collect(3, order_by="day"), on=["user_id"]
        )

        with pytest.raises(errors.CollectOrderNotEventTimeError, match=r"event time \('ts'\)"):
            resolve(q)
        assert resolve(by_day.select(["amount"]).collect(3, order_by="day")) is not None

    def test_a_history_root_with_nested_joins_in_a_point_in_time_query(self):
        q = collected().join(
            customers.select(["tier"]).join(regions.select(["name"]), on=["region_id"]),
            on=["user_id"],
        )

        with pytest.raises(errors.HistoryRootWithNestedJoinsError, match="nested joins of table"):
            resolve(q)

    def test_a_windowed_aggregate_joined_to_a_history_root(self):
        events = table(
            "events", {"user_id": "bigint", "ts": "datetime", "clicks": "int"}, ["user_id", "ts"]
        )
        clicks = events.select(["clicks"]).aggregate({"clicks": ["sum"]}, window=3600)

        with pytest.raises(errors.WindowedAggregateWithHistoryRootError):
            resolve(collected().join(clicks, on=["user_id"]))

        unbounded = events.select(["clicks"]).aggregate({"clicks": ["sum"]})
        assert resolve(collected().join(unbounded, on=["user_id"])).point_in_time

    def test_an_aggregate_with_a_time_to_live_joined_to_a_history_root(self):
        expiring = table(
            "expiring",
            {"user_id": "bigint", "ts": "datetime", "clicks": "int"},
            ["user_id", "ts"],
            ttl_seconds=86400,
            ttl_column="ts",
        )
        clicks = expiring.select(["clicks"]).aggregate({"clicks": ["sum"]})

        with pytest.raises(errors.WindowedAggregateWithHistoryRootError):
            resolve(collected().join(clicks, on=["user_id"]))


class TestValidate:
    def test_validate_runs_every_check_on_a_tree(self):
        resolved = resolve(
            labels.select(["is_fraud"]).join(collected(), on=["user_id"]),
            AliasConvention.PERSISTED,
        )

        validate.validate(resolved)
        assert isinstance(resolved, ResolvedQuery)

    def test_validate_refuses_a_tree_built_with_a_spec_that_is_not_allowed(self):
        resolved = resolve(collected())
        too_many = dataclasses.replace(resolved.root.collect, n=validate.MAX_COLLECT_N + 1)
        root = dataclasses.replace(resolved.root, collect=too_many)

        with pytest.raises(errors.CollectTooLargeError):
            validate.validate(dataclasses.replace(resolved, root=root, nodes=(root,)))
