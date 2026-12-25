# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""Collect and aggregate in a query without a point-in-time join.

`TestBackendStatements` compares with the expected strings of
TestConstructorControllerCollect.java in hopsworks-ee (under
hopsworks-common/src/test/io/hops/hopsworks/common/featurestore/query).
`TestExecuted` runs the statements on DuckDB and computes the expected rows in
plain Python.
"""

from datetime import datetime, timedelta
from decimal import Decimal

import duckdb
import pyarrow as pa
import pytest

from hops.errors import FilterOnHistoryColumnsError, OutputNameCollisionError
from hops.resolve import resolve
from hops.sql.naming import APPEND, PlainNaming, Relation
from hops.sql.offline import generate
from offline_cases import (
    HOPSWORKS,
    append_table,
    change,
    current_rows,
    duck,
    mirror_table,
    one_line,
    rows_of,
    spark,
    table,
)

NOW = datetime(2026, 3, 1, 12, 0, 0)


def feature_group(of):
    """The backend names a feature group's table `<name>_<version>`."""
    return of.name.rsplit("_", 1)[0]


def backend(query, convention="ad_hoc"):
    return resolve(query, convention, name_of=feature_group)


fg1 = table(
    "fs1",
    "fg1_1",
    {"pk": "bigint", "ts": "datetime(6)", "amount": "int", "fee": "int", "category": "varchar(10)"},
    ["pk", "ts"],
    event_time="ts",
)
# Without event time, so that a join with it is not point-in-time.
labels = table("fs1", "labels_1", {"pk": "bigint", "is_fraud": "int"}, ["pk"])


class TestBackendStatements:
    def collect(self):
        return fg1.select(["pk", "amount", "category"]).collect(3)

    def test_collect_with_the_filter_inside(self):
        # TestConstructorControllerCollect.java:113-118
        query = backend(self.collect().filter(fg1.amount > 0))

        assert one_line(spark(query)) == (
            "SELECT `fg0`.`pk` `pk`, `fg0`.`fg1_collect` `fg1_collect` "
            "FROM (SELECT `pk`, SORT_ARRAY(COLLECT_LIST(STRUCT(`ts`, `amount`, `category`)), FALSE) "
            "`fg1_collect` "
            "FROM (SELECT `fg0`.`pk`, `fg0`.`ts`, `fg0`.`amount`, `fg0`.`category`, "
            "ROW_NUMBER() OVER (PARTITION BY `fg0`.`pk` ORDER BY `fg0`.`ts` DESC) hopsworks_collect_rank "
            "FROM `fs1`.`fg1_1` `fg0` WHERE `fg0`.`amount` > 0) `fg0_ranked` "
            "WHERE hopsworks_collect_rank <= 3 GROUP BY `pk`) `fg0`"
        )

    def test_collect_for_duckdb(self):
        # TestConstructorControllerCollect.java:125-130
        assert one_line(duck(backend(self.collect()))) == (
            'SELECT "fg0"."pk" AS "pk", "fg0"."fg1_collect" AS "fg1_collect" '
            'FROM (SELECT "pk", LIST_REVERSE_SORT(LIST(STRUCT_PACK("ts" := "ts", "amount" := "amount", '
            '"category" := "category"))) AS "fg1_collect" FROM (SELECT "fg0"."pk", "fg0"."ts", '
            '"fg0"."amount", "fg0"."category", ROW_NUMBER() OVER (PARTITION BY "fg0"."pk" '
            'ORDER BY "fg0"."ts" DESC) AS hopsworks_collect_rank FROM "fs1"."fg1_1" AS "fg0") '
            'AS "fg0_ranked" WHERE hopsworks_collect_rank <= 3 GROUP BY "pk") AS "fg0"'
        )

    def test_ascending_orders_the_array_and_not_the_ranking(self):
        # TestConstructorControllerCollect.java:143-144
        query = backend(fg1.select(["pk", "amount", "category"]).collect(3, ascending=True))
        statement = one_line(spark(query))

        assert "ORDER BY `fg0`.`ts` DESC) hopsworks_collect_rank" in statement
        assert "SORT_ARRAY(COLLECT_LIST(STRUCT(`ts`, `amount`, `category`)), TRUE)" in statement
        assert "LIST_SORT(LIST(STRUCT_PACK(" in duck(query)

    def test_the_line_breaks_of_the_derived_table(self):
        assert spark(backend(self.collect().filter(fg1.amount > 0))).splitlines() == [
            "SELECT `fg0`.`pk` `pk`, `fg0`.`fg1_collect` `fg1_collect`",
            (
                "FROM (SELECT `pk`, "
                "SORT_ARRAY(COLLECT_LIST(STRUCT(`ts`, `amount`, `category`)), FALSE) `fg1_collect`"
            ),
            (
                "FROM (SELECT `fg0`.`pk`, `fg0`.`ts`, `fg0`.`amount`, `fg0`.`category`, "
                "ROW_NUMBER() OVER (PARTITION BY `fg0`.`pk` ORDER BY `fg0`.`ts` DESC) "
                "hopsworks_collect_rank"
            ),
            "FROM `fs1`.`fg1_1` `fg0`",
            "WHERE `fg0`.`amount` > 0) `fg0_ranked`",
            "WHERE hopsworks_collect_rank <= 3",
            "GROUP BY `pk`) `fg0`",
        ]

    def test_aggregate(self):
        # TestConstructorControllerCollect.java:218-226, whose source columns
        # have no type and whose average is therefore not cast. A column of
        # hops always has a type: the cast of :250 is there.
        query = backend(
            fg1.select(["pk", "amount", "fee"]).aggregate(
                {"amount": ["count", "avg"], "*": ["count"], "amount,fee": ["greatest"]}
            )
        )

        assert one_line(spark(query)) == (
            "SELECT `fg0`.`pk` `pk`, `fg0`.`amount_count` `amount_count`, "
            "`fg0`.`amount_avg` `amount_avg`, `fg0`.`count` `count`, "
            "`fg0`.`amount_fee_greatest` `amount_fee_greatest` "
            "FROM (SELECT `pk`, CAST(COUNT(`amount`) AS BIGINT) `amount_count`, "
            "CAST(AVG(`amount`) AS DOUBLE) `amount_avg`, "
            "CAST(COUNT(*) AS BIGINT) `count`, "
            "MAX(CASE WHEN `amount` IS NULL OR `fee` IS NULL THEN NULL ELSE GREATEST(`amount`, `fee`) END) "
            "`amount_fee_greatest` "
            "FROM (SELECT `fg0`.`pk`, `fg0`.`amount`, `fg0`.`fee` FROM `fs1`.`fg1_1` `fg0`) `fg0_src` "
            "GROUP BY `pk`) `fg0`"
        )

    def test_aggregates_are_cast_to_their_declared_types(self):
        # TestConstructorControllerCollect.java:249-252
        typed = table(
            "fs1",
            "fg1_1",
            {"pk": "bigint", "ts": "datetime", "amount": "int", "fee": "decimal(10,2)"},
            ["pk", "ts"],
            event_time="ts",
        )
        query = backend(
            typed.select(["pk", "amount", "fee"]).aggregate(
                {"amount": ["sum", "avg", "min"], "fee": ["sum", "avg", "max"]}
            )
        )
        statement = one_line(spark(query))

        assert "CAST(SUM(`amount`) AS BIGINT) `amount_sum`" in statement
        assert "CAST(AVG(`amount`) AS DOUBLE) `amount_avg`" in statement
        assert "CAST(SUM(`fee`) AS DECIMAL(20, 2)) `fee_sum`" in statement
        assert "CAST(AVG(`fee`) AS DECIMAL(14, 6)) `fee_avg`" in statement
        assert "MIN(`amount`) `amount_min`, " in statement
        assert "MAX(`fee`) `fee_max` " in statement

    def test_the_window_bound_is_inside_the_derived_table(self):
        # TestConstructorControllerCollect.java:1298-1299 expects
        # "WHERE `fg0`.`ts` >= '2", a text the engine has to read as a time.
        # Here the bound is a timestamp literal, and the sum is cast (:249).
        query = backend(fg1.select(["pk", "amount"]).aggregate({"amount": ["sum"]}, window=3600))
        statement = spark(query, now=NOW)

        assert "\nWHERE `fg0`.`ts` >= TIMESTAMP '2026-03-01 11:00:00.000') `fg0_src`\n" in statement
        assert "CAST(SUM(`amount`) AS BIGINT) `amount_sum`" in statement

    def test_the_bound_follows_the_filter_of_the_node(self):
        query = backend(
            fg1.select(["amount"])
            .filter((fg1.amount > 0) | (fg1.fee > 0))
            .aggregate({"amount": ["sum"]}, window=timedelta(days=1))
        )

        assert (
            "WHERE (`fg0`.`amount` > 0 OR `fg0`.`fee` > 0) "
            "AND `fg0`.`ts` >= TIMESTAMP '2026-02-28 12:00:00.000') `fg0_src`"
        ) in spark(query, now=NOW)

    def test_a_window_needs_the_time_it_is_counted_from(self):
        from hops.sql import pushdown
        from hops.sql.dialect import SPARK
        from hops.sql.source import Context

        query = backend(fg1.select(["amount"]).aggregate({"amount": ["sum"]}, window=60))

        with pytest.raises(ValueError, match="needs the time it is counted back from"):
            pushdown.derived_table(Context.of(query, SPARK, HOPSWORKS), query.root)
        # `generate` takes the time of the call.
        assert "TIMESTAMP '" in spark(query)

    def test_a_joined_collect_ranks_only_the_entities_of_its_parent(self):
        # TestConstructorControllerCollect.java:292-295
        query = backend(
            labels.select(["pk", "is_fraud"]).join(
                fg1.select(["pk", "amount"]).collect(3), on=["pk"]
            ),
            "persisted",
        )
        statement = one_line(spark(query))

        assert (
            "WHERE `fg1`.`pk` IN (SELECT DISTINCT `fg0`.`pk` FROM `fs1`.`labels_1` `fg0`)"
        ) in statement
        assert statement.index("IN (SELECT DISTINCT") < statement.index("hopsworks_collect_rank <=")

    def test_the_prune_reads_the_rows_the_parents_filter_keeps(self):
        query = backend(
            labels.select(["is_fraud"])
            .filter(labels.is_fraud == 1)
            .join(fg1.select(["amount"]).filter(fg1.fee > 1).collect(3), on=["pk"]),
            "persisted",
        )

        assert (
            "WHERE `fg1`.`fee` > 1 AND `fg1`.`pk` IN (SELECT DISTINCT `fg0`.`pk` "
            "FROM `fs1`.`labels_1` `fg0` WHERE `fg0`.`is_fraud` = 1)) `fg1_ranked`"
        ) in one_line(spark(query))

    def test_a_joined_collect_without_a_match_reads_as_an_empty_array(self):
        # TestConstructorControllerCollect.java:1598 and :1600
        query = backend(
            labels.select(["is_fraud"]).join(fg1.select(["amount"]).collect(3), on=["pk"]),
            "persisted",
        )

        assert "COALESCE(`fg1`.`fg1_collect`, ARRAY()) `fg1_collect`" in spark(query)
        assert 'COALESCE("fg1"."fg1_collect", LIST_VALUE()) AS "fg1_collect"' in duck(query)
        # TestConstructorControllerCollect.java:1611: a collect on the root has its own rows.
        assert "COALESCE" not in spark(backend(self.collect()))

    def test_a_count_over_a_joined_table_reads_as_zero(self):
        # TestConstructorControllerCollect.java:1069
        query = backend(
            labels.select(["pk", "is_fraud"]).join(
                fg1.select(["pk"]).aggregate({"*": ["count"]}), on=["pk"], prefix="hist_"
            ),
            "persisted",
        )
        statement = spark(query)

        assert "COALESCE(`fg1`.`count`, 0) `hist_count`" in statement
        assert statement.splitlines()[-1] == "GROUP BY `pk`) `fg1` ON `fg0`.`pk` = `fg1`.`pk`"

    def test_only_a_count_is_coalesced(self):
        query = backend(
            labels.select(["is_fraud"]).join(
                fg1.select(["amount"]).aggregate({"amount": ["sum", "count"]}), on=["pk"]
            ),
            "persisted",
        )

        assert spark(query).startswith(
            "SELECT `fg0`.`is_fraud` `is_fraud`, `fg1`.`amount_sum` `amount_sum`, "
            "COALESCE(`fg1`.`amount_count`, 0) `amount_count`\n"
        )

    def test_conditions_on_another_table_stay_outside(self):
        query = backend(
            fg1.select(["amount"])
            .aggregate({"amount": ["sum"]})
            .filter((fg1.amount > 0) & (labels.is_fraud == 1))
            .join(labels.select(["is_fraud"]), on=["pk"], join_type="inner"),
            "persisted",
        )
        lines = spark(query).splitlines()

        assert "WHERE `fg0`.`amount` > 0) `fg0_src`" in lines
        assert lines[-2:] == [
            "INNER JOIN `fs1`.`labels_1` `fg1` ON `fg0`.`pk` = `fg1`.`pk`",
            "WHERE `fg1`.`is_fraud` = 1",
        ]

    def test_composite_keys_are_pruned_as_a_tuple(self):
        # The backend prints ROW(a, b) IN (...), which no expected string pins.
        events = table(
            "fs1",
            "events_1",
            {"a": "bigint", "b": "bigint", "ts": "datetime", "v": "int"},
            ["a", "b", "ts"],
            event_time="ts",
        )
        pairs = table("fs1", "pairs_1", {"a": "bigint", "b": "bigint", "x": "int"}, ["a", "b"])
        query = backend(
            pairs.select(["x"]).join(events.select(["v"]).collect(2), on=["a", "b"]), "persisted"
        )

        assert (
            "WHERE (`fg1`.`a`, `fg1`.`b`) IN (SELECT DISTINCT `fg0`.`a`, `fg0`.`b` "
            "FROM `fs1`.`pairs_1` `fg0`)"
        ) in one_line(spark(query))


tx = table(
    "shop",
    "transactions",
    {
        "user_id": "bigint",
        "ts": "datetime(6)",
        "amount": "decimal(10,2)",
        "fee": "int",
        "tip": "bigint",
        "category": "varchar(16)",
    },
    ["user_id", "ts"],
    event_time="ts",
)
users = table("shop", "users", {"user_id": "bigint", "tier": "int"}, ["user_id"])
TX_FIELDS = {
    "user_id": pa.int64(),
    "ts": pa.timestamp("us"),
    "amount": pa.decimal128(10, 2),
    "fee": pa.int32(),
    "tip": pa.int64(),
    "category": pa.string(),
}


def at(hours_ago):
    return NOW - timedelta(hours=hours_ago)


def tx_change(op, gci, seq, user_id, hours_ago, amount, fee=None, tip=None, category="food"):
    return change(
        op,
        gci,
        seq,
        user_id=user_id,
        ts=at(hours_ago),
        amount=None if amount is None else Decimal(amount),
        fee=fee,
        tip=tip,
        category=category,
    )


TX_CHANGES = [
    # User 1: five rows, one of them updated, one deleted.
    tx_change("I", 10, 0, 1, 50, "10.00", 1, 5),
    tx_change("I", 10, 1, 1, 30, "20.00", 2, None),
    tx_change("I", 10, 2, 1, 20, "30.00", 7, 3, "travel"),
    tx_change("U", 11, 0, 1, 20, "35.00", 7, 3, "travel"),
    tx_change("I", 11, 1, 1, 2, "40.00", None, 9),
    tx_change("I", 11, 2, 1, 1, "99.00", 1, 1),
    tx_change("D", 12, 0, 1, 1, "99.00", 1, 1),
    # User 1: exactly at the bound of a 24 hour window, and just inside it.
    tx_change("I", 12, 1, 1, 24, "5.00", 4, 4),
    tx_change("I", 12, 2, 1, 23, "6.00", 3, 8, "travel"),
    # User 2: one row, without amount.
    tx_change("I", 10, 3, 2, 10, None, 6, 2),
    # User 3: read back after a gap, with rows older than any window.
    tx_change("I", 10, 4, 3, 200, "1.00", 1, 1),
    tx_change("R", 13, 0, 3, 200, "2.00", 1, 1),
    tx_change("R", 13, 1, 3, 100, "3.00", 2, 2),
    # User 4: every row deleted.
    tx_change("I", 10, 5, 4, 5, "70.00", 1, 1),
    tx_change("D", 14, 0, 4, 5, "70.00", 1, 1),
]
USER_ROWS = [
    {"user_id": 1, "tier": 1},
    {"user_id": 2, "tier": 2},
    {"user_id": 4, "tier": 1},
    {"user_id": 9, "tier": 3},
]
NAMING = PlainNaming(
    {
        ("shop", "transactions"): Relation(("transactions",), APPEND),
        ("shop", "users"): ("users",),
    }
)
CURRENT = current_rows(TX_CHANGES, ["user_id", "ts"])


def history(user_id, keep=lambda row: True):
    """The rows of a user, newest first."""
    rows = [row for row in CURRENT if row["user_id"] == user_id and keep(row)]
    return sorted(rows, key=lambda row: row["ts"], reverse=True)


@pytest.fixture(scope="module")
def con():
    connection = duckdb.connect()
    connection.execute("SET TimeZone = 'UTC'")
    connection.register("transactions", append_table(TX_FIELDS, TX_CHANGES))
    connection.register(
        "users", mirror_table({"user_id": pa.int64(), "tier": pa.int32()}, USER_ROWS)
    )
    yield connection
    connection.close()


def run(con, query, **options):
    statement = generate(resolve(query), "duckdb", NAMING, now=NOW, **options)
    return con.sql(statement).to_arrow_table()


class TestExecuted:
    def test_the_rows_of_the_test(self):
        assert {row["user_id"] for row in CURRENT} == {1, 2, 3}
        assert len(history(1)) == 6

    def test_collect_keeps_the_newest_rows_of_each_entity(self, con):
        result = run(con, tx.select(["user_id", "amount", "category"]).collect(3))
        expected = {
            user: [
                {"ts": row["ts"], "amount": row["amount"], "category": row["category"]}
                for row in history(user)[:3]
            ]
            for user in (1, 2, 3)
        }

        assert result.column_names == ["user_id", "transactions_collect"]
        assert dict(rows_of(result)) == expected
        assert [row["amount"] for row in expected[1]] == [
            Decimal("40.00"),
            Decimal("35.00"),
            Decimal("6.00"),
        ]
        assert len(expected[2]) == 1 and len(expected[3]) == 2

    def test_ascending_lists_the_same_rows_oldest_first(self, con):
        result = run(con, tx.select(["user_id", "fee"]).collect(2, ascending=True))

        assert dict(rows_of(result)) == {
            user: [{"ts": row["ts"], "fee": row["fee"]} for row in reversed(history(user)[:2])]
            for user in (1, 2, 3)
        }

    def test_the_filter_of_a_collect_applies_before_the_ranking(self, con):
        query = tx.select(["user_id", "amount"]).filter(tx.category == "travel").collect(2)

        assert dict(rows_of(run(con, query))) == {
            1: [
                {"ts": row["ts"], "amount": row["amount"]}
                for row in history(1, lambda row: row["category"] == "travel")[:2]
            ]
        }

    def test_aggregate(self, con):
        query = tx.select(["user_id", "amount", "fee", "tip"]).aggregate(
            {
                "amount": ["count", "sum", "min", "max", "avg"],
                "fee": ["sum", "avg"],
                "*": ["count"],
                "fee,tip": ["greatest", "least"],
            }
        )
        result = run(con, query)

        def expected(user):
            rows = history(user)
            amounts = [row["amount"] for row in rows if row["amount"] is not None]
            fees = [row["fee"] for row in rows if row["fee"] is not None]
            # The largest and the smallest of a row, NULL when one is missing;
            # of those the largest over the rows.
            pairs = [
                (row["fee"], row["tip"]) for row in rows if None not in (row["fee"], row["tip"])
            ]
            return (
                user,
                len(amounts),
                sum(amounts) if amounts else None,
                min(amounts, default=None),
                max(amounts, default=None),
                (sum(amounts) / len(amounts)).quantize(Decimal("0.000001")) if amounts else None,
                sum(fees) if fees else None,
                sum(fees) / len(fees) if fees else None,
                len(rows),
                max((max(pair) for pair in pairs), default=None),
                max((min(pair) for pair in pairs), default=None),
            )

        assert result.column_names == [
            "user_id",
            "amount_count",
            "amount_sum",
            "amount_min",
            "amount_max",
            "amount_avg",
            "fee_sum",
            "fee_avg",
            "count",
            "fee_tip_greatest",
            "fee_tip_least",
        ]
        assert rows_of(result) == [expected(1), expected(2), expected(3)]
        assert expected(2)[1:6] == (0, None, None, None, None)
        assert [str(result.schema.field(name).type) for name in result.column_names] == [
            "int64",
            "int64",
            "decimal128(20, 2)",
            "decimal128(10, 2)",
            "decimal128(10, 2)",
            "decimal128(14, 6)",
            "int64",
            "double",
            "int64",
            "int64",
            "int64",
        ]

    def test_a_window_counts_back_from_now(self, con):
        query = tx.select(["user_id", "amount"]).aggregate(
            {"amount": ["sum"], "*": ["count"]}, window=timedelta(hours=24)
        )

        def expected(user):
            rows = history(user, lambda row: row["ts"] >= NOW - timedelta(hours=24))
            amounts = [row["amount"] for row in rows if row["amount"] is not None]
            return (user, sum(amounts) if amounts else None, len(rows))

        # The row at exactly 24 hours is inside; user 3 has no row in the window.
        assert rows_of(run(con, query)) == [expected(1), expected(2)]
        assert expected(1) == (1, Decimal("86.00"), 4)

    def test_the_filter_of_an_aggregate_applies_before_the_grouping(self, con):
        query = (
            tx.select(["user_id", "amount"])
            .filter((tx.fee >= 2) & (tx.category != "travel"))
            .aggregate({"amount": ["sum"]})
        )

        def expected(user):
            rows = history(
                user,
                lambda row: (
                    row["fee"] is not None and row["fee"] >= 2 and row["category"] != "travel"
                ),
            )
            amounts = [row["amount"] for row in rows if row["amount"] is not None]
            return (user, sum(amounts) if amounts else None)

        assert rows_of(run(con, query)) == [expected(1), expected(2), expected(3)]

    def test_a_left_joined_history_gives_zero_and_empty_for_no_match(self, con):
        counted = users.select(["user_id", "tier"]).join(
            tx.select(["amount"]).aggregate({"amount": ["sum"], "*": ["count"]}), on=["user_id"]
        )
        collected = users.select(["user_id"]).join(
            tx.select(["fee"]).collect(1), on=["user_id"], prefix="last_"
        )

        def total(user):
            amounts = [row["amount"] for row in history(user) if row["amount"] is not None]
            return sum(amounts) if amounts else None

        assert rows_of(run(con, counted)) == sorted(
            (
                (row["user_id"], row["tier"], total(row["user_id"]), len(history(row["user_id"])))
                for row in USER_ROWS
            ),
            key=lambda row: tuple((value is None, str(value)) for value in row),
        )
        assert dict(rows_of(run(con, collected))) == {
            row["user_id"]: [
                {"ts": last["ts"], "fee": last["fee"]} for last in history(row["user_id"])[:1]
            ]
            for row in USER_ROWS
        }
        assert dict(rows_of(run(con, collected)))[4] == []

    def test_an_inner_joined_history_drops_the_rows_without_one(self, con):
        query = users.select(["user_id"]).join(
            tx.select([]).aggregate({"*": ["count"]}), on=["user_id"], join_type="inner"
        )

        assert rows_of(run(con, query)) == [(1, 6), (2, 1)]

    def test_the_prune_does_not_change_the_result(self, con):
        query = (
            users.select(["user_id"])
            .filter(users.tier == 1)
            .join(tx.select(["fee"]).collect(2), on=["user_id"])
        )
        statement = generate(resolve(query), "duckdb", NAMING, now=NOW)

        assert 'IN (SELECT DISTINCT "fg1"."user_id"' in statement
        assert dict(rows_of(con.sql(statement).to_arrow_table())) == {
            1: [{"ts": row["ts"], "fee": row["fee"]} for row in history(1)[:2]],
            4: [],
        }

    def test_a_history_root_joined_to_a_table(self, con):
        query = (
            tx.select(["user_id"])
            .aggregate({"*": ["count"]})
            .join(users.select(["tier"]), on=["user_id"])
            .filter(users.tier == 2)
        )

        # A count that folds no selected feature comes after the features of every node.
        assert rows_of(run(con, query)) == [(2, 2, 1)]

    def test_limit(self, con):
        result = run(con, tx.select(["user_id"]).aggregate({"*": ["count"]}).limit(2))

        assert result.num_rows == 2

    def test_a_collected_column_named_like_the_rank(self, con):
        ranked = table(
            "shop",
            "ranked",
            {"user_id": "bigint", "ts": "datetime(6)", "hopsworks_collect_rank": "int"},
            ["user_id", "ts"],
            event_time="ts",
        )
        con.register(
            "ranked",
            mirror_table(
                {
                    "user_id": pa.int64(),
                    "ts": pa.timestamp("us"),
                    "hopsworks_collect_rank": pa.int32(),
                },
                [
                    {"user_id": 1, "ts": at(hours), "hopsworks_collect_rank": 10 * hours}
                    for hours in (3, 2, 1)
                ],
            ),
        )
        naming = PlainNaming({("shop", "ranked"): ("ranked",)})
        statement = generate(
            resolve(ranked.select(["hopsworks_collect_rank"]).collect(2)), "duckdb", naming
        )

        assert "AS hopsworks_collect_rank_\n" in statement
        assert con.sql(statement).fetchall() == [
            (
                [
                    {"ts": at(1), "hopsworks_collect_rank": 10},
                    {"ts": at(2), "hopsworks_collect_rank": 20},
                ],
            )
        ]


class TestRefused:
    def test_an_output_with_the_name_of_a_key_column(self):
        # The derived table would give two columns of one name, and DuckDB
        # reads the key where the count was asked for.
        counted = table(
            "shop",
            "counted",
            {"count": "bigint", "ts": "datetime(6)", "v": "int"},
            ["count", "ts"],
            event_time="ts",
        )
        collected = table(
            "shop",
            "collected",
            {"Collected_Collect": "bigint", "ts": "datetime(6)", "v": "int"},
            ["Collected_Collect", "ts"],
            event_time="ts",
        )

        for query, output in (
            (counted.select(["ts"]).aggregate({"*": ["count"]}), "count"),
            (collected.select(["v"]).collect(2), "collected_collect"),
        ):
            with pytest.raises(OutputNameCollisionError, match=f"gives '{output}', which is also"):
                generate(resolve(query), "duckdb", HOPSWORKS)
        generate(resolve(counted.select(["v"]).aggregate({"v": ["sum"]})), "duckdb", HOPSWORKS)

    def test_an_output_with_the_name_of_the_event_time_under_a_point_in_time_join(self):
        # Its relation gives the event time there, which the join compares.
        timed = table(
            "shop",
            "timed",
            {"user_id": "bigint", "count": "datetime(6)", "v": "int"},
            ["user_id", "count"],
            event_time="count",
        )
        cases = table(
            "shop",
            "cases",
            {"case_id": "bigint", "user_id": "bigint", "ts": "datetime(6)"},
            ["case_id"],
            event_time="ts",
        )
        aggregate = timed.select(["v"]).aggregate({"*": ["count"], "v": ["sum"]})

        generate(resolve(timed.select([]).aggregate({"*": ["count"]})), "duckdb", HOPSWORKS)
        with pytest.raises(OutputNameCollisionError, match="gives 'count'"):
            generate(
                resolve(cases.select(["case_id"]).join(aggregate, on=["user_id"])),
                "duckdb",
                HOPSWORKS,
            )

    def test_a_filter_of_another_table_on_the_columns_of_a_collect_or_an_aggregate(self):
        # Validation refuses it in the filter of the root; here it is written
        # on the query of a table joined beside the aggregate.
        others = table("shop", "others", {"user_id": "bigint", "x": "int"}, ["user_id"])
        for history in (
            tx.select(["fee"]).aggregate({"fee": ["sum"]}),
            tx.select(["fee"]).collect(2),
        ):
            query = (
                users.select(["tier"])
                .join(history, on=["user_id"])
                .join(others.select(["x"]).filter(tx.fee > 0), on=["user_id"])
            )

            with pytest.raises(
                FilterOnHistoryColumnsError,
                match="filter of table others references columns of the collect/aggregate table "
                "transactions",
            ):
                generate(resolve(query), "spark", HOPSWORKS, now=NOW)

    def test_a_filter_on_the_columns_of_a_collected_root(self):
        query = (
            tx.select(["user_id", "fee"])
            .collect(2)
            .join(users.select(["tier"]).filter(tx.fee > 0), on=["user_id"])
        )

        with pytest.raises(FilterOnHistoryColumnsError, match="filter of table users"):
            generate(resolve(query), "duckdb", HOPSWORKS, now=NOW)
