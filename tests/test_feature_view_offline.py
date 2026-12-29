# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""The offline reads of a feature view, over tables held in memory: batch
data, training data and its random splits."""

import random
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pandas as pd
import polars as pl
import pyarrow as pa
import pytest

from hops import FeatureView
from hops.builtin_transformations import one_hot_encoder
from hops.offline import Offline, TableOffline
from offline_cases import append_table, change, current_rows, mirror_table, table

BASE = datetime(2026, 1, 1)


def hour(n):
    return BASE + timedelta(hours=n)


cases = table(
    "shop",
    "chargebacks",
    {
        "case_id": "bigint",
        "user_id": "bigint",
        "ts": "datetime(6)",
        "amount": "int",
        "is_fraud": "boolean",
        "reviewer": "varchar(8)",
    },
    ["case_id"],
    event_time="ts",
)
profiles = table(
    "shop",
    "profiles",
    {"user_id": "bigint", "updated": "datetime(6)", "tier": "int", "country": "varchar(2)"},
    ["user_id", "updated"],
    event_time="updated",
)
CASE_FIELDS = {
    "case_id": pa.int64(),
    "user_id": pa.int64(),
    "ts": pa.timestamp("us"),
    "amount": pa.int32(),
    "is_fraud": pa.int32(),
    "reviewer": pa.string(),
}
PROFILE_FIELDS = {
    "user_id": pa.int64(),
    "updated": pa.timestamp("us"),
    "tier": pa.int32(),
    "country": pa.string(),
}
# Forty cases of eight users, one every hour; a few of them changed or deleted.
CASE_CHANGES = [
    change(
        "I",
        10,
        n,
        case_id=n,
        user_id=n % 8,
        ts=hour(n),
        amount=10 * n,
        is_fraud=int(n % 3 == 0),
        reviewer=f"r{n % 2}",
    )
    for n in range(1, 41)
]
CASE_CHANGES += [
    change("U", 11, 0, case_id=5, user_id=5, ts=hour(5), amount=55, is_fraud=1, reviewer="r1"),
    change("D", 11, 1, case_id=40, user_id=0, ts=hour(40), amount=400, is_fraud=0, reviewer="r0"),
]
PROFILE_CHANGES = [
    change("I", 10, n, user_id=user, updated=hour(at), tier=tier, country=country)
    for n, (user, at, tier, country) in enumerate(
        [
            (1, 0, 1, "se"),
            (1, 20, 2, "se"),
            (2, 0, 3, "no"),
            (3, 10, 1, "fi"),
            (3, 30, 4, "fi"),
            (4, 0, 2, "dk"),
            (5, 100, 9, "is"),
        ]
    )
]
PROFILE_CHANGES.append(change("U", 12, 0, user_id=2, updated=hour(0), tier=5, country="no"))
CASES = current_rows(CASE_CHANGES, ["case_id"])
PROFILES = current_rows(PROFILE_CHANGES, ["user_id", "updated"])


def profile_at(user_id, at):
    known = [row for row in PROFILES if row["user_id"] == user_id and row["updated"] <= at]
    return max(known, key=lambda row: row["updated"], default=None)


def expected_row(row):
    match = profile_at(row["user_id"], row["ts"])
    return {
        "case_id": row["case_id"],
        "amount": row["amount"],
        "tier": None if match is None else match["tier"],
        "country": None if match is None else match["country"],
    }


EXPECTED = {row["case_id"]: expected_row(row) for row in CASES}
LABELS = {row["case_id"]: row["is_fraud"] for row in CASES}


def lake(shuffled=None):
    case_changes = list(CASE_CHANGES)
    if shuffled is not None:
        random.Random(shuffled).shuffle(case_changes)
    return TableOffline(
        {
            ("shop", "chargebacks"): append_table(CASE_FIELDS, case_changes),
            ("shop", "profiles"): append_table(PROFILE_FIELDS, PROFILE_CHANGES),
        }
    )


def view(**roles):
    query = cases.select(["case_id", "amount", "is_fraud", "reviewer"]).join(
        profiles.select(["tier", "country", "updated"]), on=["user_id"]
    )
    roles.setdefault("labels", ["is_fraud"])
    roles.setdefault("inference_helper_columns", ["reviewer"])
    roles.setdefault("training_helper_columns", ["updated"])
    return FeatureView("fraud", query, 1, **roles)


def records(frame):
    """Rows of a pandas frame as dicts, with missing values as None."""
    return [
        {name: None if pd.isna(value) else value for name, value in row.items()}
        for row in frame.to_dict("records")
    ]


class TestBatchQuery:
    def test_the_statement_of_the_feature_vectors(self):
        statement = view().get_batch_query()

        assert statement == (
            'SELECT "fg0"."case_id" AS "case_id", "fg0"."amount" AS "amount", '
            '"fg1"."tier" AS "tier", "fg1"."country" AS "country"\n'
            'FROM "shop"."chargebacks" AS "fg0"\n'
            'ASOF LEFT JOIN "shop"."profiles" AS "fg1" ON "fg0"."user_id" = "fg1"."user_id" '
            'AND "fg0"."ts" >= "fg1"."updated"'
        )

    def test_for_spark_it_is_the_rank_form(self):
        statement = view().get_batch_query(dialect="spark", start_time=hour(3), end_time=hour(9))

        assert statement.startswith(
            "WITH right_fg0 AS (SELECT *\nFROM (SELECT `fg0`.`case_id` `case_id`"
        )
        assert (
            "WHERE `fg0`.`ts` >= TIMESTAMP '2026-01-01 03:00:00.000' "
            "AND `fg0`.`ts` < TIMESTAMP '2026-01-01 09:00:00.000') NA\n"
        ) in statement
        assert statement.endswith(
            "(SELECT `right_fg0`.`case_id` `case_id`, `right_fg0`.`amount` `amount`, "
            "`right_fg0`.`tier` `tier`, `right_fg0`.`country` `country`\nFROM right_fg0)"
        )

    def test_with_offline_tables_it_reads_their_relations(self):
        statement = view().get_batch_query(offline=lake())

        assert (
            'FROM "hops_table_0"\nQUALIFY ROW_NUMBER() OVER (PARTITION BY "case_id" ' in statement
        )
        assert (
            'FROM "hops_table_1"\nQUALIFY ROW_NUMBER() OVER (PARTITION BY "user_id", "updated" '
            in statement
        )


class TestBatchData:
    def test_feature_vectors_without_labels_and_helper_columns(self):
        frame = view().get_batch_data(offline=lake())

        assert isinstance(frame, pd.DataFrame)
        assert list(frame.columns) == ["case_id", "amount", "tier", "country"]
        assert sorted(records(frame), key=lambda row: row["case_id"]) == [
            EXPECTED[case_id] for case_id in sorted(EXPECTED)
        ]
        assert len(frame) == 39
        assert EXPECTED[5]["amount"] == 55 and EXPECTED[5]["tier"] is None
        assert EXPECTED[25]["tier"] == 2 and EXPECTED[2]["tier"] == 5

    def test_bounds_on_the_event_time_of_the_root(self):
        frame = view().get_batch_data(hour(10), hour(13), offline=lake())

        assert sorted(frame["case_id"]) == [10, 11, 12]

    def test_return_types(self):
        fv, offline = view(), lake()
        as_arrow = fv.get_batch_data(offline=offline, dataframe_type="arrow")
        as_polars = fv.get_batch_data(offline=offline, dataframe_type="polars")

        assert isinstance(as_arrow, pa.Table) and as_arrow.num_rows == 39
        assert isinstance(as_polars, pl.DataFrame) and as_polars.columns == as_arrow.column_names
        with pytest.raises(ValueError, match="unknown dataframe type 'table'"):
            fv.get_batch_data(offline=offline, dataframe_type="table")

    def test_a_view_that_aggregates_with_a_window(self):
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        users = table("shop", "users", {"user_id": "bigint", "tier": "int"}, ["user_id"])
        payments = table(
            "shop",
            "payments",
            {"user_id": "bigint", "ts": "datetime(6)", "amount": "decimal(10,2)"},
            ["user_id", "ts"],
            event_time="ts",
        )
        offline = TableOffline(
            {
                ("shop", "users"): mirror_table(
                    {"user_id": pa.int64(), "tier": pa.int32()},
                    [{"user_id": 1, "tier": 1}, {"user_id": 2, "tier": 2}],
                ),
                ("shop", "payments"): mirror_table(
                    {
                        "user_id": pa.int64(),
                        "ts": pa.timestamp("us"),
                        "amount": pa.decimal128(10, 2),
                    },
                    [
                        {"user_id": 1, "ts": now - timedelta(hours=1), "amount": Decimal("5.00")},
                        {"user_id": 1, "ts": now - timedelta(hours=2), "amount": Decimal("7.00")},
                        {
                            "user_id": 1,
                            "ts": now - timedelta(hours=48),
                            "amount": Decimal("100.00"),
                        },
                    ],
                ),
            }
        )
        query = users.select(["user_id", "tier"]).join(
            payments.select(["amount"]).aggregate(
                {"amount": ["sum"], "*": ["count"]}, window=timedelta(hours=24)
            ),
            on=["user_id"],
        )
        result = FeatureView("spend", query, 1).get_batch_data(
            offline=offline, dataframe_type="arrow"
        )

        assert sorted(result.to_pylist(), key=lambda row: row["user_id"]) == [
            {"user_id": 1, "tier": 1, "amount_sum": Decimal("12.00"), "count": 2},
            {"user_id": 2, "tier": 2, "amount_sum": None, "count": 0},
        ]


class TestTrainingData:
    def test_features_and_labels_of_the_same_rows(self):
        fv, offline = view(), lake()
        features, labels = fv.training_data(offline=offline)

        assert list(features.columns) == ["case_id", "amount", "tier", "country"]
        assert list(labels.columns) == ["is_fraud"]
        assert len(features) == len(labels) == 39
        for row, label in zip(records(features), labels["is_fraud"]):
            assert row == EXPECTED[row["case_id"]]
            assert label == LABELS[row["case_id"]]

    def test_bounds(self):
        features, labels = view().training_data(
            hour(1), hour(4), offline=lake(), dataframe_type="arrow"
        )

        assert sorted(features.column("case_id").to_pylist()) == [1, 2, 3]
        assert labels.num_rows == 3

    def test_a_view_without_labels(self):
        features, labels = view(labels=[]).training_data(offline=lake(), dataframe_type="arrow")

        assert labels is None
        assert features.column_names == ["case_id", "amount", "is_fraud", "tier", "country"]

    def test_the_snapshots_of_the_read_are_kept(self):
        fv = view()

        assert fv.training_snapshots == {}
        fv.training_data(offline=lake())
        assert fv.training_snapshots == {("shop", "chargebacks"): None, ("shop", "profiles"): None}


def ids(part):
    return part.column("case_id").to_pylist()


class TestSplits:
    def test_sizes_and_no_row_in_two_parts(self):
        x_train, x_test, y_train, y_test = view().train_test_split(
            0.25, offline=lake(), seed=7, dataframe_type="arrow"
        )

        # A quarter of 39 rows is 9.75: ten rows.
        assert (x_train.num_rows, x_test.num_rows) == (29, 10)
        assert (y_train.num_rows, y_test.num_rows) == (29, 10)
        assert not set(ids(x_train)) & set(ids(x_test))
        assert sorted(ids(x_train) + ids(x_test)) == sorted(EXPECTED)

    def test_labels_stay_with_their_rows(self):
        x_train, x_test, y_train, y_test = view().train_test_split(
            0.5, offline=lake(), seed=1, dataframe_type="arrow"
        )

        for features, labels in ((x_train, y_train), (x_test, y_test)):
            for row, label in zip(features.to_pylist(), labels.column("is_fraud").to_pylist()):
                assert row == EXPECTED[row["case_id"]]
                assert label == LABELS[row["case_id"]]

    def test_a_seed_gives_the_same_parts_whatever_order_the_rows_come_in(self):
        fv = view()
        first = fv.train_test_split(0.3, offline=lake(), seed=42, dataframe_type="arrow")
        again = fv.train_test_split(0.3, offline=lake(shuffled=5), seed=42, dataframe_type="arrow")
        other = fv.train_test_split(0.3, offline=lake(), seed=43, dataframe_type="arrow")

        assert [part.to_pylist() for part in first] == [part.to_pylist() for part in again]
        assert ids(first[1]) != ids(other[1])
        # The rows of a part are in shuffled order, not sorted.
        assert ids(first[0]) != sorted(ids(first[0]))

    def test_without_a_seed_the_parts_are_still_a_partition(self):
        x_train, x_test, _, _ = view().train_test_split(0.2, offline=lake(), dataframe_type="arrow")

        assert x_test.num_rows == 8
        assert sorted(ids(x_train) + ids(x_test)) == sorted(EXPECTED)

    def test_three_parts(self):
        parts = view().train_validation_test_split(
            0.2, 0.1, offline=lake(), seed=3, train_start=hour(1), test_end=hour(31)
        )
        x_train, x_val, x_test = parts[:3]

        assert [len(part) for part in parts] == [21, 6, 3, 21, 6, 3]
        seen = [*x_train["case_id"], *x_val["case_id"], *x_test["case_id"]]
        assert sorted(seen) == list(range(1, 31))
        assert [list(labels.columns) for labels in parts[3:]] == [["is_fraud"]] * 3

    def test_three_parts_are_the_same_for_a_seed(self):
        fv = view()
        first = fv.train_validation_test_split(
            0.2, 0.2, offline=lake(), seed=9, dataframe_type="arrow"
        )
        again = fv.train_validation_test_split(
            0.2, 0.2, offline=lake(shuffled=1), seed=9, dataframe_type="arrow"
        )

        assert [part.to_pylist() for part in first] == [part.to_pylist() for part in again]

    def test_a_seed_gives_the_same_parts_when_only_collected_values_differ(self):
        events = table(
            "shop",
            "events",
            {"user_id": "bigint", "ts": "datetime(6)", "v": "int"},
            ["user_id", "ts"],
            event_time="ts",
        )
        plain = FeatureView("recent", events.select(["v"]).collect(1), 1)
        tied = FeatureView(
            "recent",
            cases.select(["reviewer"]).join(events.select(["v"]).collect(1), on=["user_id"]),
            1,
        )
        item = pa.struct([("ts", pa.timestamp("us")), ("v", pa.int32())])
        collected = [[{"ts": hour(n), "v": n}] for n in range(8)]

        class Rows(Offline):
            """Gives the rows of a read in the order it was made with."""

            def __init__(self, order, **more):
                super().__init__()
                columns = {
                    "events_collect": pa.array([collected[n] for n in order], pa.list_(item))
                }
                self.rows = pa.table({**more, **columns})

            def read(self, query, **options):
                rows = self.rows
                for name in options["features"]:
                    if name not in rows.column_names:
                        rows = rows.append_column(name, pa.nulls(rows.num_rows))
                return rows

        for fv, more in ((plain, {}), (tied, {"reviewer": ["r0"] * 8})):
            parts = [
                fv.train_test_split(
                    0.5, offline=Rows(order, **more), seed=7, dataframe_type="arrow"
                )
                for order in (range(8), reversed(range(8)), [3, 0, 7, 5, 1, 6, 2, 4])
            ]

            assert parts[0][0].num_rows == parts[0][1].num_rows == 4
            for other in parts[1:]:
                assert [part.to_pylist() for part in other[:2]] == [
                    part.to_pylist() for part in parts[0][:2]
                ]

    @pytest.mark.parametrize("size", [0, 1, 1.5, -0.1, True, "half"])
    def test_a_size_is_a_share(self, size):
        with pytest.raises(ValueError, match="should be between 0 and 1"):
            view().train_test_split(size, offline=lake())

    def test_the_sizes_have_to_leave_rows_to_train_on(self):
        with pytest.raises(ValueError, match="Invalid split input"):
            view().train_validation_test_split(0.5, 0.5, offline=lake())

    def test_collected_features_are_split_too(self):
        users = table("shop", "users", {"user_id": "bigint", "tier": "int"}, ["user_id"])
        events = table(
            "shop",
            "events",
            {"user_id": "bigint", "ts": "datetime(6)", "v": "int"},
            ["user_id", "ts"],
            event_time="ts",
        )
        offline = TableOffline(
            {
                ("shop", "users"): mirror_table(
                    {"user_id": pa.int64(), "tier": pa.int32()},
                    [{"user_id": n, "tier": n % 3} for n in range(10)],
                ),
                ("shop", "events"): mirror_table(
                    {"user_id": pa.int64(), "ts": pa.timestamp("us"), "v": pa.int32()},
                    [{"user_id": n % 10, "ts": hour(n), "v": n} for n in range(30)],
                ),
            }
        )
        query = users.select(["user_id", "tier"]).join(
            events.select(["v"]).collect(2), on=["user_id"]
        )
        fv = FeatureView("recent", query, 1, labels=["tier"])
        x_train, x_test, y_train, y_test = fv.train_test_split(
            0.3, offline=offline, seed=1, dataframe_type="arrow"
        )

        assert (x_train.num_rows, x_test.num_rows) == (7, 3)
        assert x_train.column_names == ["user_id", "events_collect"]
        tiers = [*y_train.column("tier").to_pylist(), *y_test.column("tier").to_pylist()]
        users_read = [*x_train.column("user_id").to_pylist(), *x_test.column("user_id").to_pylist()]
        assert tiers == [user % 3 for user in users_read]
        for row in [*x_train.to_pylist(), *x_test.to_pylist()]:
            user = row["user_id"]
            assert [item["v"] for item in row["events_collect"]] == [user + 20, user + 10]


class TestDeclaredBoolean:
    """RonDB stores a boolean as a tinyint, and the offline copy has the
    integer."""

    flags = table("shop", "flags", {"id": "bigint", "flag": "boolean"}, ["id"])

    def offline(self):
        return TableOffline(
            {
                ("shop", "flags"): mirror_table(
                    {"id": pa.int64(), "flag": pa.int32()},
                    [{"id": n, "flag": flag} for n, flag in enumerate([1, 0, 1, None])],
                )
            }
        )

    def test_it_is_read_as_a_boolean(self):
        fv = FeatureView("flags", self.flags.select(["id", "flag"]), 1)

        read = fv.get_batch_data(offline=self.offline(), dataframe_type="arrow").sort_by("id")

        assert read.schema.field("flag").type == pa.bool_()
        assert read.column("flag").to_pylist() == [True, False, True, None]

    def test_an_encoder_is_fitted_with_the_values_it_is_given(self):
        fv = FeatureView(
            "flags",
            self.flags.select(["id", "flag"]),
            1,
            transformation_functions=[one_hot_encoder("flag")],
        )

        x, _ = fv.training_data(offline=self.offline(), dataframe_type="arrow")

        [dataset] = fv.get_training_datasets()
        assert dataset.statistics["flag"]["unique_values"] == [False, True]
        rows = x.sort_by("id").to_pylist()[:3]
        assert [[value for name, value in row.items() if name != "id"] for row in rows] == [
            [False, True],
            [True, False],
            [False, True],
        ]
