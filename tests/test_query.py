# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
import copy
import json
import pickle
from datetime import datetime, timedelta
from decimal import Decimal

import pytest

import hops
from hops import Feature, Filter, Logic, Query
from hops.errors import (
    AggregateFunctionError,
    AggregateKeyError,
    AggregateNoFunctionsError,
    AggregateWindowError,
    AggregateWithCollectError,
    AmbiguousFeatureError,
    CollectInvalidNError,
    FeatureNotFoundError,
    JoinKeyConflictError,
    JoinPrefixError,
    UnsupportedJoinTypeError,
)
from hops.join import Join
from hops.resolve import resolve

fg1 = hops.Table.declare(
    "fs", "test1", {"id": "bigint", "label": "int", "tf_name": "int"}, primary_key=["id"]
)
fg2 = hops.Table.declare("fs", "test2", {"id": "bigint", "tf1_name": "int"}, primary_key=["id"])
fg3 = hops.Table.declare(
    "fs",
    "test3",
    {"id": "bigint", "tf_name": "int", "tf1_name": "int", "tf3_name": "int"},
    primary_key=["id"],
)
tx = hops.Table.declare(
    "shop",
    "transactions",
    {
        "user_id": "bigint",
        "ts": "datetime(6)",
        "amount": "decimal(10,2)",
        "fee": "int",
        "tip": "int",
        "category": "varchar(32)",
    },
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


def round_trip(query):
    return Query.from_dict(json.loads(json.dumps(query.to_dict())))


class TestFeatures:
    def test_features_of_a_join(self):
        q = fg1.select(["label"]).join(fg2.select(["tf1_name"]))

        assert [f.name for f in q.features] == ["label", "tf1_name"]
        assert [f.name for f in q.left_features] == ["label"]

    def test_features_include_nested_joins(self):
        q = fg1.select(["label"]).join(fg2.select(["tf1_name"]).join(fg3.select(["tf3_name"])))

        assert [f.name for f in q.features] == ["label", "tf1_name", "tf3_name"]

    def test_tables_lists_each_table_once(self):
        q = fg1.select(["label"]).join(fg2.select(["tf1_name"])).join(fg2.select(["tf1_name"]))

        assert q.tables == [fg1, fg2]

    def test_get_feature(self):
        q = fg1.select(fg1["label"]).join(fg2.select(fg2["tf1_name"]))

        assert q.get_feature("tf1_name").name == "tf1_name"
        assert q.get_feature("tf1_name").table is fg2

    def test_get_index(self):
        q = fg1.select(fg1["label"]).join(fg2.select(fg2["tf1_name"]))

        assert q["tf1_name"].table is fg2
        with pytest.raises(TypeError):
            q[0]

    def test_get_attr(self):
        q = fg1.select(fg1["label"]).join(fg2.select(fg2["tf1_name"]))

        assert q.tf1_name.table is fg2
        with pytest.raises(AttributeError, match="no attribute 'nope'"):
            _ = q.nope

    def test_get_feature_by_name(self):
        q = fg1.select_all().join(fg2.select_all()).join(fg3.select_all())

        feature, prefix, table = q._get_feature_by_name("tf3_name")

        assert feature.name == "tf3_name"
        assert prefix is None
        assert table is fg3

    def test_get_feature_by_name_prefix(self):
        q = fg1.select_all().join(fg2.select_all()).join(fg3.select_all(), prefix="fg3")

        # The root's feature wins over the joined one that has a prefix.
        assert q._get_feature_by_name("tf_name")[2] is fg1
        assert q._get_feature_by_name("fg3tf_name")[2] is fg3

    def test_get_feature_by_name_ambiguous(self):
        q = fg1.select_all().join(fg2.select_all()).join(fg3.select_all(), prefix="fg3")

        with pytest.raises(AmbiguousFeatureError) as e_info:
            q._get_feature_by_name("id")

        assert str(e_info.value) == Query.ERROR_MESSAGE_FEATURE_AMBIGUOUS.format("id")

    def test_a_feature_taken_from_the_query_knows_its_join(self):
        first, second = fg2.select(["tf1_name"]), fg2.select(["tf1_name"])
        q = fg1.select(["label"]).join(first, prefix="a_").join(second, prefix="b_")

        assert q["label"]._occurrence is q
        assert q["a_tf1_name"]._occurrence is q.joins[0]
        assert q["b_tf1_name"]._occurrence is q.joins[1]
        assert q["b_tf1_name"].name == "tf1_name"
        assert fg2["tf1_name"]._occurrence is None

    def test_get_feature_in_a_nested_join(self):
        q = fg1.select(["label"]).join(fg2.select(["tf1_name"]).join(fg3.select(["tf3_name"])))

        assert q.get_feature("tf3_name").table is fg3

    def test_build_feature_lookup_left_features_only(self):
        lookup = fg1.select_all()._build_feature_lookup()

        assert set(lookup.keys()) == {"id", "label", "tf_name"}
        for name in ("id", "label", "tf_name"):
            entries = lookup[name]
            assert len(entries) == 1
            feat, prefix, table = entries[0]
            assert feat.name == name
            assert prefix is None
            assert table is fg1

    def test_build_feature_lookup_with_joins(self):
        lookup = fg1.select_all().join(fg2.select_all())._build_feature_lookup()

        assert "label" in lookup
        assert "tf1_name" in lookup
        assert len(lookup["id"]) == 2

    def test_build_feature_lookup_with_prefix(self):
        lookup = fg1.select_all().join(fg3.select_all(), prefix="fg3_")._build_feature_lookup()

        assert "tf3_name" in lookup
        assert "fg3_tf3_name" in lookup
        feat, prefix, table = lookup["fg3_tf3_name"][0]
        assert feat.name == "tf3_name"
        assert prefix == "fg3_"
        assert table is fg3

    def test_resolve_feature_from_lookup_single_match(self):
        feat_obj = Feature("col_a")
        lookup = {"col_a": [(feat_obj, None, fg1)]}

        result_feat, result_prefix, result_table = Query._resolve_feature_from_lookup(
            "col_a", lookup
        )

        assert result_feat is feat_obj
        assert result_prefix is None
        assert result_table is fg1

    def test_resolve_feature_from_lookup_prefers_no_prefix(self):
        feat_no_prefix = Feature("col_a")
        feat_with_prefix = Feature("col_a")
        lookup = {"col_a": [(feat_with_prefix, "pfx_", fg2), (feat_no_prefix, None, fg1)]}

        result_feat, result_prefix, result_table = Query._resolve_feature_from_lookup(
            "col_a", lookup
        )

        assert result_feat is feat_no_prefix
        assert result_prefix is None
        assert result_table is fg1

    def test_resolve_feature_from_lookup_not_found(self):
        lookup = {"col_a": [(Feature("col_a"), None, fg1)]}

        with pytest.raises(FeatureNotFoundError, match="could not be found"):
            Query._resolve_feature_from_lookup("missing", lookup)

    def test_resolve_feature_from_lookup_ambiguous(self):
        lookup = {"col_a": [(Feature("col_a"), None, fg1), (Feature("col_a"), None, fg2)]}

        with pytest.raises(AmbiguousFeatureError, match="ambiguous"):
            Query._resolve_feature_from_lookup("col_a", lookup)


class TestJoin:
    def test_join_appends_and_returns_self(self):
        q = fg1.select_all()
        sub = fg2.select_all()

        result = q.join(sub, on=["id"], join_type="inner", prefix="r_")

        assert result is q
        assert len(q.joins) == 1
        assert isinstance(q.joins[0], Join)
        assert q.joins[0].query is sub
        assert q.joins[0].on == ["id"]
        assert q.joins[0].left_on == []
        assert q.joins[0].right_on == []
        assert q.joins[0].join_type == "INNER"
        assert q.joins[0].prefix == "r_"

    def test_defaults(self):
        j = fg1.select_all().join(fg2.select_all()).joins[0]

        assert j.on == []
        assert j.left_on == []
        assert j.right_on == []
        assert j.join_type == "LEFT"
        assert j.prefix is None

    def test_left_on_right_on_take_names_and_features(self):
        j = fg1.select_all().join(fg2.select_all(), left_on=[fg1.label], right_on=["id"]).joins[0]

        assert j.left_on == ["label"]
        assert j.right_on == ["id"]

    @pytest.mark.parametrize(
        "keys",
        [
            {"on": ["id"], "right_on": ["tf1_name"]},
            {"on": ["id"], "left_on": ["label"]},
            {"on": ["id"], "left_on": ["label"], "right_on": ["id"]},
        ],
    )
    def test_on_does_not_go_with_left_on_or_right_on(self, keys):
        with pytest.raises(JoinKeyConflictError, match="not both"):
            fg1.select_all().join(fg2.select_all(), **keys)

    def test_from_dict(self):
        document = fg1.select_all().join(fg2.select_all(), on=["id"], prefix="p_").to_dict()

        j = Query.from_dict(document).joins[0]

        assert isinstance(j.query, Query)
        assert j.on == ["id"]
        assert j.join_type == "LEFT"
        assert j.prefix == "p_"

    def test_from_dict_left_on_right_on(self):
        document = (
            fg1.select_all().join(fg2.select_all(), left_on=["label"], right_on=["id"]).to_dict()
        )

        j = Query.from_dict(document).joins[0]

        assert j.on == []
        assert j.left_on == ["label"]
        assert j.right_on == ["id"]

    @pytest.mark.parametrize("join_type", ["right", "full", "FULL", "cross", "left_semi_join"])
    def test_other_join_types_are_refused(self, join_type):
        with pytest.raises(UnsupportedJoinTypeError, match="inner or a left join"):
            fg1.select_all().join(fg2.select_all(), join_type=join_type)

    @pytest.mark.parametrize("prefix", ["a`b", "a b", "1a", "a.b", 'a"', "a" * 64])
    def test_a_prefix_that_is_not_the_start_of_a_name_is_refused(self, prefix):
        with pytest.raises(JoinPrefixError):
            fg1.select_all().join(fg2.select_all(), prefix=prefix)

    @pytest.mark.parametrize("prefix", ["r_", "R_", "avg_30d_", "_x", "a" * 63])
    def test_prefixes(self, prefix):
        assert fg1.select_all().join(fg2.select_all(), prefix=prefix).joins[0].prefix == prefix

    def test_an_empty_prefix_is_no_prefix(self):
        assert fg1.select_all().join(fg2.select_all(), prefix="").joins[0].prefix is None

    def test_join_takes_a_query(self):
        with pytest.raises(TypeError, match="takes a Query"):
            fg1.select_all().join(fg2)

    def test_a_query_cannot_contain_itself(self):
        q = fg1.select_all()
        sub = fg2.select_all()
        q.join(sub)

        with pytest.raises(ValueError, match="joined to itself"):
            q.join(q)
        with pytest.raises(ValueError, match="joined to itself"):
            sub.join(q)

    def test_a_table_can_be_joined_to_itself_through_two_queries(self):
        q = tx.select(["amount"]).join(tx.select(["fee"]), on=["user_id", "ts"])

        assert q.tables == [tx]
        assert len(q.joins) == 1


class TestFilter:
    def test_filter_wraps_a_single_filter(self):
        q = fg1.select_all().filter(fg1.label > 1)

        assert q._filter.type == Logic.SINGLE
        assert q._filter.get_left_filter_or_logic().condition == Filter.GT

    def test_filter_takes_a_logic(self):
        logic = (fg1.label > 1) | (fg1.label < 0)

        assert fg1.select_all().filter(logic)._filter is logic

    def test_a_second_filter_is_anded(self):
        q = fg1.select_all().filter(fg1.label > 1)
        first = q._filter
        second = fg1.tf_name == 2

        assert q.filter(second) is q
        assert q._filter.type == Logic.AND
        assert q._filter.get_left_filter_or_logic() is first
        assert q._filter.get_right_filter_or_logic() is second

    def test_filter_refuses_other_types(self):
        with pytest.raises(TypeError):
            fg1.select_all().filter("label > 1")


class TestLimit:
    def test_limit_sets_limit(self):
        assert fg1.select_all().limit(10)._limit == 10

    def test_limit_returns_self(self):
        q = fg1.select_all()

        assert q.limit(5) is q

    def test_limit_overrides_previous(self):
        assert fg1.select_all().limit(10).limit(20)._limit == 20

    def test_a_zero_limit_is_kept(self):
        assert fg1.select_all().limit(0)._limit == 0

    def test_limit_is_a_checked_integer(self):
        with pytest.raises(ValueError):
            fg1.select_all().limit(-1)
        for n in (2.5, "10", True, None):
            with pytest.raises(TypeError):
                fg1.select_all().limit(n)


class TestCollect:
    def test_collect_sets_state(self):
        q = fg1.select_all().collect(100)

        assert q._collect == 100
        assert q._collect_order_by is None
        assert q._collect_ascending is False

    def test_collect_returns_self(self):
        q = fg1.select_all()

        assert q.collect(5) is q

    def test_collect_with_order_by_and_ascending(self):
        q = fg1.select_all().collect(50, order_by="ts", ascending=True)

        assert q._collect == 50
        assert q._collect_order_by == "ts"
        assert q._collect_ascending is True

    def test_collect_rejects_non_positive(self):
        with pytest.raises(ValueError):
            fg1.select_all().collect(0)
        with pytest.raises(ValueError):
            fg1.select_all().collect(-3)

    @pytest.mark.parametrize("n", [True, 2.5, "3", None])
    def test_collect_rejects_what_is_not_an_int(self, n):
        with pytest.raises(TypeError):
            fg1.select_all().collect(n)

    def test_the_order_of_aggregates_survives_sorted_keys(self):
        query = fg1.select_all().aggregate({"label": ["max"], "*": ["count"], "id": ["sum"]})
        document = json.loads(json.dumps(query.to_dict(), sort_keys=True))

        assert list(Query.from_dict(document)._aggregate) == list(query._aggregate)
        del document["aggregateOrder"]
        assert set(Query.from_dict(document)._aggregate) == set(query._aggregate)

    def test_collect_to_dict(self):
        d = fg1.select_all().collect(100).to_dict()

        assert d["collect"] == 100
        assert d["collectOrderBy"] is None
        assert d["collectAscending"] is False

    def test_collect_to_dict_order_by_feature_serialized_to_name(self):
        d = fg1.select_all().collect(100, order_by=fg1["label"]).to_dict()

        assert d["collectOrderBy"] == "label"

    def test_collect_round_trip(self):
        original = fg1.select_all().collect(25, order_by="ts", ascending=True)

        restored = round_trip(original)

        assert restored._collect == 25
        assert restored._collect_order_by == "ts"
        assert restored._collect_ascending is True

    def test_collect_order_by_keeps_its_spelling(self):
        assert fg1.select_all().collect(5, order_by="TS")._collect_order_by == "TS"

    def test_collect_ascending_null_deserializes_false(self):
        payload = fg1.select_all().collect(5).to_dict()
        payload["collectAscending"] = None

        restored = Query.from_dict(payload)

        assert restored._collect == 5
        assert restored._collect_ascending is False


class TestAggregate:
    def test_aggregate_sets_state(self):
        q = fg1.select_all().aggregate({"label": ["count", "SUM"]}, window=timedelta(days=30))

        # functions normalized to lowercase, window normalized to seconds
        assert q._aggregate == {"label": ["count", "sum"]}
        assert q._aggregate_window == 30 * 24 * 3600
        assert q.aggregate({"label": ["min"]}) is q
        assert q._aggregate == {"label": ["min"]}
        assert q._aggregate_window is None

    def test_aggregate_rejects_unknown_function(self):
        with pytest.raises(ValueError, match="unsupported function"):
            fg1.select_all().aggregate({"label": ["median"]})

    def test_aggregate_rejects_empty(self):
        with pytest.raises(ValueError):
            fg1.select_all().aggregate({})
        with pytest.raises(ValueError):
            fg1.select_all().aggregate({"label": []})

    def test_aggregate_rejects_functions_that_are_not_a_list_of_names(self):
        with pytest.raises(TypeError):
            fg1.select_all().aggregate({"label": "sum"})
        with pytest.raises(TypeError):
            fg1.select_all().aggregate({"label": [None]})

    def test_aggregate_collect_mutually_exclusive(self):
        with pytest.raises(ValueError, match="mutually exclusive"):
            fg1.select_all().collect(10).aggregate({"label": ["count"]})
        with pytest.raises(ValueError, match="mutually exclusive"):
            fg1.select_all().aggregate({"label": ["count"]}).collect(10)

    def test_aggregate_count_star(self):
        q = fg1.select_all().aggregate({"*": ["count"]})
        assert q._aggregate == {"*": ["count"]}

        with pytest.raises(ValueError, match="COUNT"):
            fg1.select_all().aggregate({"*": ["sum"]})

    def test_aggregate_greatest_least_multi_feature(self):
        # spaces around the comma are normalized away
        q = fg1.select_all().aggregate({"label, tf_name": ["greatest", "LEAST"]})
        assert q._aggregate == {"label,tf_name": ["greatest", "least"]}

        # greatest/least require a multi-feature key
        with pytest.raises(ValueError, match="unsupported function"):
            fg1.select_all().aggregate({"label": ["greatest"]})
        # multi-feature keys support only greatest/least
        with pytest.raises(ValueError, match="multi-feature"):
            fg1.select_all().aggregate({"label,tf_name": ["sum"]})
        # a trailing comma is not a valid multi-feature key
        with pytest.raises(ValueError, match="two or more"):
            fg1.select_all().aggregate({"label,": ["greatest"]})

    def test_aggregate_round_trip(self):
        original = fg1.select_all().aggregate({"label": ["count", "avg"]}, window=3600)

        restored = round_trip(original)

        assert restored._aggregate == {"label": ["count", "avg"]}
        assert restored._aggregate_window == 3600

    def test_aggregate_keys_keep_their_spelling(self):
        q = fg1.select_all().aggregate(
            {"Amount": ["sum"], "Amount_In, Amount_Out": ["greatest"], "*": ["count"]}
        )

        assert q._aggregate == {
            "Amount": ["sum"],
            "Amount_In,Amount_Out": ["greatest"],
            "*": ["count"],
        }
        assert round_trip(q)._aggregate == q._aggregate

    def test_a_single_feature_key_is_kept_to_the_letter(self):
        # A column name can start with a space; only the spaces around the
        # commas of a list of features are not part of a name.
        q = fg1.select_all().aggregate({" amount": ["sum"], "a , b": ["greatest"]})

        assert q._aggregate == {" amount": ["sum"], "a,b": ["greatest"]}

    def test_aggregate_keys_spelled_two_ways_keep_every_function(self):
        q = fg1.select_all().aggregate({"a,b": ["greatest"], "a, b": ["least", "GREATEST"]})

        assert q._aggregate == {"a,b": ["greatest", "least"]}

    def test_aggregate_window(self):
        assert fg1.select_all().aggregate({"label": ["sum"]}, window=60.0)._aggregate_window == 60
        for window in (0, -5, 1.5, timedelta(milliseconds=1500)):
            with pytest.raises(ValueError):
                fg1.select_all().aggregate({"label": ["sum"]}, window=window)
        for window in ("60", True):
            with pytest.raises(TypeError):
                fg1.select_all().aggregate({"label": ["sum"]}, window=window)


class TestBuilderErrors:
    """What the builder refuses, it refuses with the error of the same rule in
    `hops.validate`, which is also a ValueError as in the Hopsworks client."""

    @pytest.mark.parametrize(
        ("build", "error", "code"),
        [
            (lambda q: q.collect(0), CollectInvalidNError, "COLLECT_INVALID_N"),
            (
                lambda q: q.collect(5).aggregate({"label": ["sum"]}),
                AggregateWithCollectError,
                "AGGREGATE_WITH_COLLECT",
            ),
            (
                lambda q: q.aggregate({"label": ["sum"]}).collect(5),
                AggregateWithCollectError,
                "AGGREGATE_WITH_COLLECT",
            ),
            (lambda q: q.aggregate({"label": []}), AggregateNoFunctionsError, "AGGREGATE_INVALID"),
            (lambda q: q.aggregate({"*": ["sum"]}), AggregateFunctionError, "AGGREGATE_INVALID"),
            (
                lambda q: q.aggregate({"label": ["median"]}),
                AggregateFunctionError,
                "AGGREGATE_INVALID",
            ),
            (
                lambda q: q.aggregate({"label,tf_name": ["sum"]}),
                AggregateFunctionError,
                "AGGREGATE_INVALID",
            ),
            (
                lambda q: q.aggregate({"label,": ["greatest"]}),
                AggregateKeyError,
                "AGGREGATE_INVALID",
            ),
            (
                lambda q: q.aggregate({"label": ["sum"]}, window=0),
                AggregateWindowError,
                "AGGREGATE_INVALID",
            ),
            (
                lambda q: q.aggregate({"label": ["sum"]}, window=1.5),
                AggregateWindowError,
                "AGGREGATE_INVALID",
            ),
        ],
    )
    def test_error_classes(self, build, error, code):
        with pytest.raises(error) as refused:
            build(fg1.select_all())

        assert isinstance(refused.value, ValueError)
        assert refused.value.code == code


class TestToDict:
    def query(self):
        return (
            tx.select(["amount", "category"])
            .filter((tx.amount > Decimal("0.50")) & (tx.ts >= datetime(2026, 1, 1)))
            .collect(10)
            .join(
                customers.select(["country", "tier"]).filter(customers.tier.isin([1, 2, None])),
                on=["user_id"],
                join_type="inner",
                prefix="c_",
            )
            .limit(100)
        )

    def test_to_dict_is_json(self):
        document = self.query().to_dict()

        assert json.loads(json.dumps(document)) == document
        assert document["table"]["schema"]["table"] == "transactions"
        assert document["table"]["eventTime"] == "ts"
        assert document["leftFeatures"] == ["amount", "category"]
        assert document["limit"] == 100
        assert document["collect"] == 10
        assert document["aggregate"] is None
        assert document["joins"][0]["type"] == "INNER"
        assert document["joins"][0]["prefix"] == "c_"
        assert document["joins"][0]["query"]["leftFeatures"] == ["country", "tier"]

    def test_round_trip_gives_the_same_document_and_the_same_tree(self):
        original = self.query()

        restored = round_trip(original)

        assert restored.to_dict() == original.to_dict()
        before, after = resolve(original), resolve(restored)
        assert after.features == before.features
        assert after.root.filter == before.root.filter
        assert after.root.joins[0].on == before.root.joins[0].on
        assert after.root.joins[0].right.filter == before.root.joins[0].right.filter
        assert after.serving_keys == before.serving_keys
        assert after.limit == 100

    def test_tables_are_rebuilt_without_a_connection(self):
        restored = round_trip(self.query())

        assert restored.table is not tx
        assert restored.table.schema == tx.schema
        assert restored.table.event_time == "ts"
        assert restored.joins[0].query.table.name == "customers"

    def test_a_table_that_occurs_twice_is_one_object(self):
        q = tx.select(["amount"]).join(
            tx.select(["fee"]).filter(tx.fee > 0), on=["user_id", "ts"], prefix="again_"
        )

        restored = round_trip(q)

        assert restored.joins[0].query.table is restored.table
        feature = restored.joins[0].query._filter.get_left_filter_or_logic().feature
        assert feature.table is restored.table

    def test_one_table_described_in_two_ways_is_refused(self):
        document = tx.select(["amount"]).join(tx.select(["fee"]), on=["user_id", "ts"]).to_dict()
        document["joins"][0]["query"]["table"]["eventTime"] = None

        with pytest.raises(ValueError, match="in two ways"):
            Query.from_dict(document)

    def test_a_filter_on_a_table_outside_the_query_is_refused(self):
        document = tx.select(["amount"]).filter(customers.tier == 1).to_dict()

        with pytest.raises(ValueError, match="not part of the query"):
            Query.from_dict(document)

    def test_from_dict_checks_what_the_builder_checks(self):
        document = tx.select(["amount"]).collect(5).to_dict()
        document["aggregate"] = {"amount": ["sum"]}

        with pytest.raises(ValueError, match="mutually exclusive"):
            Query.from_dict(document)

        document = fg1.select_all().join(fg2.select_all()).to_dict()
        document["joins"][0]["type"] = "FULL"

        with pytest.raises(UnsupportedJoinTypeError):
            Query.from_dict(document)


class TestCopies:
    def test_copy_and_pickle(self):
        q = tx.select(["amount"]).filter(tx.amount > 0).join(customers.select(["tier"]))

        for clone in (copy.copy(q), copy.deepcopy(q), pickle.loads(pickle.dumps(q))):
            assert [f.name for f in clone.features] == ["amount", "tier"]
            assert clone.amount.name == "amount"

    def test_repr(self):
        assert repr(tx.select(["amount"]).join(customers.select(["tier"]))) == (
            "Query(shop.transactions: amount, 1 joins)"
        )
