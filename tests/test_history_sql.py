# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""Collect and aggregate under a point-in-time join.

`TestBackendStatements` compares the generator with the 23 statements under
tests/fixtures/backend/offline, the expected output of the backend's
TestConstructorControllerCollect.java (hopsworks-ee, under
hopsworks-common/src/test/io/hops/hopsworks/common/featurestore/query). Each
tree is built by hand from the inputs that test builds, and the comparison is
the test's own: line breaks as spaces, the file without its last line break.
"""

import re
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path

import duckdb
import pyarrow as pa
import pytest

import hops
from hops.errors import (
    HistoryTtlColumnError,
    HistoryTtlEmptyError,
    HistoryTtlEventTimeTypeError,
    QueryError,
    WindowedAggregateEventTimeTypeError,
)
from hops.offline import TableOffline
from hops.resolve import resolve
from hops.sql import history, pit
from hops.sql.dialect import DUCKDB, SPARK
from hops.sql.model import ColumnRef, Comparison
from hops.sql.naming import APPEND, PlainNaming, Relation
from hops.sql.offline import generate
from hops.sql.source import Context
from hops.validate import aggregate_reach_micros, history_ttl_seconds
from offline_cases import (
    HOPSWORKS,
    aggregate,
    append_table,
    change,
    collect,
    current_rows,
    history_node,
    join,
    mirror_table,
    node,
    ref,
    rows_of,
    table,
    tree,
)

FIXTURES = Path(__file__).parent / "fixtures" / "backend" / "offline"
# TestConstructorControllerCollect.startingAt(root, 2_000_000L): milliseconds.
START = datetime(1970, 1, 1, 0, 33, 20)

labels = table(
    "fs1", "labels_1", {"pk": "bigint", "ts": "datetime(6)", "is_fraud": "int"}, ["pk"], "ts"
)


def events(name="fg1_1", ttl=None):
    """The feature group fg1 of the backend's tests. Its ts is the event time
    and not part of its primary key there."""
    return hops.Table.declare(
        "fs1",
        name,
        {"pk": "bigint", "ts": "datetime(6)", "amount": "double", "category": "varchar(10)"},
        ["pk"],
        event_time="ts",
        ttl_seconds=ttl,
        ttl_column="ts" if ttl else None,
    )


def labels_to(history, kind="LEFT", more=()):
    """The labels (fg0) joined to `history` on pk, and to `more` joins."""
    root = node(
        0,
        "fg0",
        labels,
        ["pk", "ts", "is_fraud"],
        joins=[join(kind, history, (ref(0, labels, "pk"), "pk")), *more],
    )
    return tree(root, point_in_time=True)


def windowed_aggregate_join(window=None, *, ttl=None, kind="LEFT", functions=None, typed=False):
    """TestConstructorControllerCollect.windowedAggregateJoinQuery: the labels
    joined to the sum of amount and the count of rows of fg1. The amount has
    no type there."""
    fg1 = events(ttl=ttl)
    functions = functions or {"amount": ["sum"], "*": ["count"]}
    spec = aggregate(1, fg1, functions, window=window, untyped=() if typed else ("amount",))
    outputs = [output.name for output in spec.outputs]
    return labels_to(history_node(1, "fg1", fg1, outputs, aggregate=spec, parent=0), kind)


def ttl_collect_join(kind="LEFT", ttl=3600):
    """TestConstructorControllerCollect.ttlCollectJoinQuery: the labels joined
    to the two newest events of fg1, which expire after an hour. Every column
    of fg1 is selected, under the prefix h_."""
    fg1 = events(ttl=ttl)
    history = history_node(
        1,
        "fg1",
        fg1,
        ["pk", "ts", "fg1_collect"],
        collect=collect(1, fg1, 2, ["amount"], "fg1_collect"),
        parent=0,
        prefix="h_",
    )
    return labels_to(history, kind)


def history_root(history):
    """TestConstructorControllerCollect.historyRoot: the sides swapped. The
    history (fg1) is the root and the labels (fg0) are joined to it under l_."""
    joined = node(1, "fg0", labels, ["pk", "ts", "is_fraud"], parent=0, prefix="l_")
    of = history.table
    root = history_node(
        0,
        "fg1",
        of,
        [output.source for output in history.outputs],
        collect=history.collect,
        aggregate=history.aggregate,
        joins=[join("LEFT", joined, (ref(0, of, "pk"), "pk"))],
    )
    return tree(root, point_in_time=True)


def collect_root(ttl=None):
    fg1 = events(ttl=ttl)
    spec = collect(0, fg1, 2, ["amount"], "fg1_collect")
    return history_root(history_node(0, "fg1", fg1, ["pk", "ts", "fg1_collect"], collect=spec))


def aggregate_root(window):
    fg1 = events()
    spec = aggregate(
        0, fg1, {"amount": ["sum"], "*": ["count"]}, window=window, untyped=("amount",)
    )
    return history_root(history_node(0, "fg1", fg1, ["amount_sum", "count"], aggregate=spec))


def two_joins(kind):
    """TestConstructorControllerCollect.twoJoins: the labels joined with the
    running sum of fg1 and with its latest row."""
    fg1 = events()
    spec = aggregate(1, fg1, {"amount": ["sum"], "*": ["count"]}, untyped=("amount",))
    summed = history_node(1, "fg1", fg1, ["amount_sum", "count"], aggregate=spec, parent=0)
    latest = node(2, "fg2", fg1, ["amount"], parent=0, prefix="b_")
    return labels_to(summed, kind, [join(kind, latest, (ref(0, labels, "pk"), "pk"))])


def composite_keys(kind):
    """TestConstructorControllerCollect.compositeKeys: filtered labels with
    the key (a, b), joined to the two newest events of fg2 and to the sum of
    all of them. Its key is (pk, k2), and the first join names the pairs in
    the other order."""
    labels2 = table(
        "fs1",
        "labels2_1",
        {"a": "bigint", "b": "bigint", "ts": "datetime(6)", "is_fraud": "int"},
        ["a", "b"],
        "ts",
    )
    fg2 = hops.Table.declare(
        "fs1",
        "fg2_1",
        {"pk": "bigint", "k2": "bigint", "ts": "datetime(6)", "amount": "double"},
        ["pk", "k2"],
        event_time="ts",
    )
    collected = history_node(
        1,
        "fg1",
        fg2,
        ["fg2_collect"],
        collect=collect(1, fg2, 2, ["amount"], "fg2_collect"),
        parent=0,
        prefix="c_",
    )
    spec = aggregate(2, fg2, {"amount": ["sum"], "*": ["count"]})
    summed = history_node(2, "fg2", fg2, ["amount_sum", "count"], aggregate=spec, parent=0)
    a, b = ref(0, labels2, "a"), ref(0, labels2, "b")
    root = node(
        0,
        "fg0",
        labels2,
        ["a", "b", "ts", "is_fraud"],
        filter=Comparison(ref(0, labels2, "is_fraud"), "GREATER_THAN", 0),
        joins=[
            join(kind, collected, (b, "k2"), (a, "pk")),
            join(kind, summed, (a, "pk"), (b, "k2")),
        ],
    )
    return tree(root, point_in_time=True)


def rank(query, dialect=SPARK, start=None):
    """PitJoinController.generateSQL in the given dialect, which the backend's
    test also prints for DuckDB where a read would take the ASOF form."""
    ctx = Context.of(
        query,
        dialect,
        HOPSWORKS,
        extra_columns=pit.extra_columns(query, replace(dialect, asof_join=False)),
        history_start=start,
    )
    return pit.rank_statement(ctx, strict=False)


def asof(query, start=None):
    """ConstructorController.makePitQueryAsof for a query with a collect or an aggregate."""
    return pit.asof_statement(Context.of(query, DUCKDB, HOPSWORKS, history_start=start))


GOLDEN = {
    "pit_windowed_timeline_spark": lambda: rank(windowed_aggregate_join(3600)),
    "pit_windowed_timeline_duckdb": lambda: rank(windowed_aggregate_join(3600), DUCKDB),
    "pit_windowed_extremum_spark": lambda: rank(
        windowed_aggregate_join(3600, functions={"amount": ["min", "max", "avg"]}, typed=True)
    ),
    "pit_windowed_extremum_duckdb": lambda: rank(
        windowed_aggregate_join(3600, functions={"amount": ["min", "max", "avg"]}, typed=True),
        DUCKDB,
    ),
    "pit_ttl_collect_left_spark": lambda: rank(ttl_collect_join("LEFT")),
    "pit_ttl_collect_left_duckdb": lambda: asof(ttl_collect_join("LEFT")),
    "pit_ttl_collect_inner_spark": lambda: rank(ttl_collect_join("INNER")),
    "pit_ttl_collect_inner_duckdb": lambda: asof(ttl_collect_join("INNER")),
    "pit_ttl_collect_root_duckdb": lambda: asof(collect_root(ttl=3600)),
    "pit_start_collect_root_spark": lambda: rank(collect_root(), start=START),
    "pit_start_collect_root_duckdb": lambda: asof(collect_root(), start=START),
    "pit_start_aggregate_root_spark": lambda: rank(aggregate_root(3600), start=START),
    "pit_start_aggregate_root_duckdb": lambda: asof(aggregate_root(3600), start=START),
    "pit_ttl_aggregate_spark": lambda: rank(windowed_aggregate_join(ttl=3600)),
    "pit_ttl_aggregate_duckdb": lambda: rank(windowed_aggregate_join(ttl=3600), DUCKDB),
    "pit_two_joins_left_spark": lambda: rank(two_joins("LEFT")),
    "pit_two_joins_left_duckdb": lambda: rank(two_joins("LEFT"), DUCKDB),
    "pit_two_joins_inner_spark": lambda: rank(two_joins("INNER")),
    "pit_two_joins_inner_duckdb": lambda: rank(two_joins("INNER"), DUCKDB),
    "pit_composite_keys_left_spark": lambda: rank(composite_keys("LEFT")),
    "pit_composite_keys_left_duckdb": lambda: rank(composite_keys("LEFT"), DUCKDB),
    "pit_composite_keys_inner_spark": lambda: rank(composite_keys("INNER")),
    "pit_composite_keys_inner_duckdb": lambda: rank(composite_keys("INNER"), DUCKDB),
}


class TestBackendStatements:
    def test_every_statement_of_the_backend_is_compared(self):
        assert sorted(GOLDEN) == sorted(path.stem for path in FIXTURES.glob("*.sql"))
        assert len(GOLDEN) == 23

    @pytest.mark.parametrize("name", sorted(GOLDEN))
    def test_statement(self, name):
        expected = (FIXTURES / f"{name}.sql").read_text().strip()
        # DEVIATIONS.md, "Offline": the backend compares a key that can be NULL with OR.
        same = " <=> " if name.endswith("_spark") else " IS NOT DISTINCT FROM "
        expected = re.sub(
            r"\((\S+) = (\S+) OR \1 IS NULL AND \2 IS NULL\)",
            lambda found: found[1] + same + found[2],
            expected,
        )
        if name.endswith("_duckdb"):
            # DEVIATIONS.md, "Offline": the newest row of a plain join is picked by an ASOF
            # join where the backend ranks the rows of a join on a range.
            expected = re.sub(
                r", RANK\(\) OVER \(PARTITION BY [^()]*\) AS pit_rank_hopsworks (FROM .*?) "
                r'(INNER|LEFT) JOIN (.*?\) AS NA) WHERE "pit_rank_hopsworks" = 1',
                r" \1 ASOF \2 JOIN \3",
                expected,
            )
        statement = GOLDEN[name]().replace("\n", " ")

        if statement != expected:
            at = next(
                (i for i, (ours, theirs) in enumerate(zip(statement, expected)) if ours != theirs),
                min(len(statement), len(expected)),
            )
            pytest.fail(
                f"{name} differs at {at}:\n ours:   ...{statement[max(0, at - 120) : at + 160]}\n"
                f" theirs: ...{expected[max(0, at - 120) : at + 160]}"
            )


def one_line(statement):
    return statement.replace("\n", " ")


def body(statement):
    """The select that joins the WITH queries of the rank form."""
    return statement[statement.rindex("(SELECT") :]


class TestBackendFragments:
    """The other point-in-time strings of TestConstructorControllerCollect.java."""

    def root(self, spec_of, outputs, of=None):
        of = of or events()
        spec = spec_of(of)
        kind = "collect" if hasattr(spec, "n") else "aggregate"
        root = history_node(0, "fg0", of, outputs, **{kind: spec})
        return Context.of(tree(root, point_in_time=True), SPARK, HOPSWORKS), root

    def test_running_collect(self):
        # TestConstructorControllerCollect.java:337-342, the relation of fg0.
        ctx, root = self.root(
            lambda of: collect(0, of, 3, ["amount", "category"], "fg1_collect"),
            ["pk", "fg1_collect"],
        )

        assert one_line(history.running_collect(ctx, root)) == (
            "(SELECT `fg0`.`pk`, `fg0`.`ts`, "
            "REVERSE(COLLECT_LIST(STRUCT(`fg0`.`ts`, `fg0`.`amount`, `fg0`.`category`)) "
            "OVER (PARTITION BY `fg0`.`pk` ORDER BY `fg0`.`ts` "
            "ROWS BETWEEN 2 PRECEDING AND CURRENT ROW)) "
            "`fg1_collect` FROM `fs1`.`fg1_1` `fg0`) `fg0`"
        )

    def test_running_collect_ascending_is_the_frame_as_it_is(self):
        # TestConstructorControllerCollect.java:351-356
        ctx, root = self.root(
            lambda of: collect(0, of, 3, ["amount", "category"], "fg1_collect", ascending=True),
            ["pk", "fg1_collect"],
        )
        relation = one_line(history.running_collect(ctx, root))

        assert (
            "COLLECT_LIST(STRUCT(`fg0`.`ts`, `fg0`.`amount`, `fg0`.`category`)) "
            "OVER (PARTITION BY `fg0`.`pk` ORDER BY `fg0`.`ts` "
            "ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) "
            "`fg1_collect`"
        ) in relation
        assert "REVERSE" not in relation and "SORT_ARRAY" not in relation

    def test_running_aggregate_with_a_window_orders_by_microseconds(self):
        # TestConstructorControllerCollect.java:376-380, the relation of fg0.
        ctx, root = self.root(
            lambda of: aggregate(0, of, {"amount": ["sum"]}, window=3600, untyped=("amount",)),
            ["pk", "amount_sum"],
        )

        assert one_line(history.running_aggregate(ctx, root)) == (
            "(SELECT `fg0`.`pk`, `fg0`.`ts`, "
            "SUM(`fg0`.`amount`) OVER (PARTITION BY `fg0`.`pk` ORDER BY UNIX_MICROS(`fg0`.`ts`) "
            "RANGE BETWEEN 3600000000 PRECEDING AND CURRENT ROW) `amount_sum` "
            "FROM `fs1`.`fg1_1` `fg0`) `fg0`"
        )

    def test_running_aggregate_casts_the_whole_window_call(self):
        # TestConstructorControllerCollect.java:256-257
        typed = table(
            "fs1", "fg1_1", {"pk": "bigint", "ts": "datetime", "amount": "int"}, ["pk"], "ts"
        )
        ctx, root = self.root(
            lambda of: aggregate(0, of, {"amount": ["sum", "avg"]}), ["pk", "amount_sum"], typed
        )

        assert (
            "CAST(SUM(`fg0`.`amount`) OVER (PARTITION BY `fg0`.`pk` "
            "ORDER BY `fg0`.`ts` RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS BIGINT) "
            "`amount_sum`"
        ) in one_line(history.running_aggregate(ctx, root))

    def keyed_events(self):
        """fg1 as the tests from line 386 on declare it: pk and ts are its key."""
        return table(
            "fs1",
            "fg1_1",
            {"pk": "bigint", "ts": "datetime(6)", "amount": "double", "is_fraud": "int"},
            ["pk", "ts"],
            "ts",
        )

    def test_asof_join_of_a_collected_root(self):
        # TestConstructorControllerCollect.java:423-431
        fg1 = self.keyed_events()
        joined = node(1, "fg1", labels, ["pk", "is_fraud"], parent=0)
        root = history_node(
            0,
            "fg0",
            fg1,
            ["pk", "ts", "fg1_collect"],
            collect=collect(0, fg1, 3, ["amount"], "fg1_collect"),
            joins=[join("INNER", joined, (ref(0, fg1, "pk"), "pk"))],
        )

        assert one_line(asof(tree(root, point_in_time=True))) == (
            'SELECT "fg0"."pk" AS "pk", "fg0"."ts" AS "ts", '
            '"fg0"."fg1_collect" AS "fg1_collect", "fg1"."pk" AS "pk", '
            '"fg1"."is_fraud" AS "is_fraud" '
            'FROM (SELECT "fg0"."pk", "fg0"."ts", '
            'LIST_REVERSE(LIST(STRUCT_PACK("ts" := "fg0"."ts", "amount" := "fg0"."amount")) '
            'OVER (PARTITION BY "fg0"."pk" ORDER BY "fg0"."ts" '
            "ROWS BETWEEN 2 PRECEDING AND CURRENT ROW)) "
            'AS "fg1_collect" FROM "fs1"."fg1_1" AS "fg0") AS "fg0" '
            'ASOF INNER JOIN "fs1"."labels_1" AS "fg1" '
            'ON "fg0"."pk" = "fg1"."pk" AND "fg0"."ts" >= "fg1"."ts"'
        )

    def self_joined(self, convention="ad_hoc"):
        """A collected root (fg0), customers (fg1) and the root's own table
        again for its label (fg2), joined on the whole key."""
        fg1 = self.keyed_events()
        customers = table(
            "fs1", "customers_1", {"pk": "bigint", "ts": "datetime(6)", "tier": "int"}, ["pk"], "ts"
        )
        profile = node(1, "fg1", customers, ["tier"], parent=0)
        label = node(2, "fg2", fg1, ["is_fraud"], parent=0)
        root = history_node(
            0,
            "fg0",
            fg1,
            ["pk", "fg1_collect"],
            collect=collect(0, fg1, 3, ["amount"], "fg1_collect"),
            entity_key=["pk"],
            joins=[
                join("LEFT", profile, (ref(0, fg1, "pk"), "pk")),
                join("LEFT", label, (ref(0, fg1, "pk"), "pk"), (ref(0, fg1, "ts"), "ts")),
            ],
        )
        return tree(root, point_in_time=True, convention=convention)

    def test_a_table_joined_to_itself_keeps_two_aliases(self):
        # TestConstructorControllerCollect.java:509-510
        statement = one_line(asof(self.self_joined()))

        assert '"fs1"."fg1_1" AS "fg2" ON' in statement
        assert statement.count(' AS "fg0" ASOF') == 1

    def test_a_stored_view_of_a_collected_root(self):
        # TestConstructorControllerCollect.java:1533-1539 and :1558-1560
        statement = one_line(rank(self.self_joined("persisted")))
        customers = statement[statement.index("right_fg0") : statement.index("right_fg1 AS")]
        label = statement[statement.index("right_fg1 AS") : statement.rindex("SELECT")]

        assert "`fg2`" not in customers
        assert "`fg2`.`is_fraud`" in label
        assert (
            "`right_fg0`.`pk` `pk`, `right_fg0`.`fg1_collect` `fg1_collect`, "
            "`right_fg0`.`tier` `tier`, `right_fg1`.`is_fraud` `is_fraud`"
        ) in body(statement)
        assert "STRUCT(`fg0`.`ts`, `fg0`.`amount`)" in statement
        assert "`fg0`.`tier`" not in statement and "`fg0`.`is_fraud`" not in statement

    def test_a_stored_view_of_labels_with_the_history_of_their_own_table(self):
        # TestConstructorControllerCollect.java:1581-1583
        fg1 = self.keyed_events()
        customers = table(
            "fs1", "customers_1", {"pk": "bigint", "ts": "datetime(6)", "tier": "int"}, ["pk"], "ts"
        )
        profile = node(1, "fg1", customers, ["tier"], parent=0)
        collected = history_node(
            2,
            "fg2",
            fg1,
            ["fg1_collect"],
            collect=collect(2, fg1, 3, ["amount"], "fg1_collect"),
            entity_key=["pk"],
            parent=0,
        )
        root = node(
            0,
            "fg0",
            fg1,
            ["is_fraud"],
            joins=[
                join("LEFT", profile, (ref(0, fg1, "pk"), "pk")),
                join("LEFT", collected, (ref(0, fg1, "pk"), "pk")),
            ],
        )
        statement = one_line(rank(tree(root, point_in_time=True, convention="persisted")))

        assert "`fg2`" not in statement[: statement.index("right_fg1 AS")]
        assert (
            "`right_fg0`.`is_fraud` `is_fraud`, `right_fg0`.`tier` `tier`, "
            "COALESCE(`right_fg1`.`fg1_collect`, ARRAY()) `fg1_collect`"
        ) in body(statement)

    def windowed(self, functions, outputs, of=None):
        of = of or events()
        spec = aggregate(1, of, functions, window=3600, untyped=("amount", "evt"))
        return labels_to(history_node(1, "fg1", of, outputs, aggregate=spec, parent=0))

    def test_an_aggregate_that_selects_only_its_key_keeps_its_outputs(self):
        # TestConstructorControllerCollect.java:1055-1056
        query = self.windowed({"amount": ["sum"], "*": ["count"]}, ["pk", "amount_sum", "count"])
        statement = one_line(rank(query))

        assert "`right_fg0`.`amount_sum` `amount_sum`" in statement
        assert "COALESCE(`right_fg0`.`count`, 0) `count`" in statement

    def test_a_key_that_is_also_a_source_folds_both_ways(self):
        # TestConstructorControllerCollect.java:1093-1097
        statement = one_line(rank(self.windowed({"pk": ["count"]}, ["pk", "pk_count"])))

        assert "COALESCE(`right_fg0`.`pk_count`, 0) `pk_count`" in statement
        assert "THEN `hopsworks_tl_e_0` ELSE NULL END `hopsworks_tl_fold_0`" in statement
        assert (
            "THEN `hopsworks_tl_cf_1` ELSE NULL END), 0) > 0 THEN `hopsworks_tl_e_0`"
        ) in statement

    def test_a_source_named_like_an_internal_column(self):
        # TestConstructorControllerCollect.java:1117-1120
        of = table(
            "fs1", "fg1_1", {"pk": "bigint", "ts": "datetime(6)", "evt": "double"}, ["pk"], "ts"
        )
        statement = one_line(rank(self.windowed({"evt": ["sum"]}, ["evt_sum"], of)))

        assert "`fg1`.`evt` `hopsworks_tl_sv_0`" in statement
        assert (
            "CASE WHEN `fg1`.`evt` IS NOT NULL THEN 1 ELSE NULL END `hopsworks_tl_cv_0`"
            in statement
        )
        assert "SUM(`hopsworks_tl_sv_0`)" in statement

    def test_a_cumulative_aggregate_reads_the_history_of_each_label(self):
        # TestConstructorControllerCollect.java:1185-1195
        statement = one_line(rank(windowed_aggregate_join()))

        assert "pit_rank_hopsworks" not in statement
        assert (
            "FROM (SELECT DISTINCT `fg0`.`pk` `hopsworks_label_key_0`, "
            "`fg0`.`ts` `hopsworks_label_time` FROM"
        ) in statement
        assert (
            "SUM(`hopsworks_tl_v_0`) OVER (PARTITION BY `pk` ORDER BY `ts`, "
            "`hopsworks_tl_marker` ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)"
        ) in statement
        assert "WHERE `hopsworks_tl_marker` = 1 AND `hopsworks_tl_seq` > 0) `fg1`" in statement
        assert "`fg0`.`ts` = `fg1`.`hopsworks_label_time`" in statement
        assert "<= `hopsworks_labels`.`hopsworks_label_time`" not in statement

    def test_aggregations_of_one_source_share_its_column(self):
        # TestConstructorControllerCollect.java:1209-1216
        of = table(
            "fs1", "fg1_1", {"pk": "bigint", "ts": "datetime(6)", "amount": "bigint"}, ["pk"], "ts"
        )
        spec = aggregate(
            1,
            of,
            {"amount": ["sum", "max"], "amount,pk": ["greatest", "least"]},
            untyped=("amount",),
        )
        outputs = [output.name for output in spec.outputs]
        query = labels_to(history_node(1, "fg1", of, outputs, aggregate=spec, parent=0))
        statement = one_line(rank(query))

        assert "0 `hopsworks_tl_marker`, `fg1`.`amount` `hopsworks_tl_v_0`, CASE WHEN" in statement
        for at in range(3):
            assert f"MAX(`hopsworks_tl_v_{at}`) OVER" in statement
        assert (
            "UNION ALL SELECT `hopsworks_labels`.`hopsworks_label_key_0`, "
            "`hopsworks_labels`.`hopsworks_label_time`, 1, NULL, NULL, NULL FROM"
        ) in statement

    def labels_and_history(self, label_types=None, history_types=None, key=("pk",), ttl=None):
        """Labels and events like the backend's, with other column types or
        another primary key of the events."""
        other_labels = table(
            "fs1",
            "labels_1",
            {"pk": "bigint", "ts": "datetime(6)", "is_fraud": "int", **(label_types or {})},
            ["pk"],
            "ts",
        )
        of = hops.Table.declare(
            "fs1",
            "fg1_1",
            {
                "pk": "bigint",
                "pk2": "bigint",
                "ts": "datetime(6)",
                "amount": "double",
                **(history_types or {}),
            },
            list(key),
            event_time="ts",
            ttl_seconds=ttl,
            ttl_column="ts" if ttl else None,
        )
        return other_labels, of

    def joined(self, other_labels, history, left=None):
        left = left or ref(0, other_labels, "pk")
        root = node(
            0, "fg0", other_labels, ["is_fraud"], joins=[join("LEFT", history, (left, "pk"))]
        )
        return one_line(rank(tree(root, point_in_time=True)))

    @pytest.mark.parametrize(
        "change",
        [
            {"label_types": {"pk": "varchar(10)"}},
            {"key": ("pk", "pk2")},
            {"label_types": {"ts": "date"}},
            {"history_types": {"pk": "int"}},
            {"unknown": True},
        ],
        ids=[
            "another key type",
            "part of the key",
            "another time type",
            "a key wider than the one of the history",
            "a key of unknown type",
        ],
    )
    def test_a_join_that_cannot_put_labels_among_the_events_reads_the_running_history(self, change):
        # TestConstructorControllerCollect.java:1269-1273
        unknown = change.pop("unknown", False)
        other_labels, of = self.labels_and_history(**change)
        spec = aggregate(1, of, {"amount": ["sum"], "*": ["count"]})
        summed = history_node(1, "fg1", of, ["amount_sum", "count"], aggregate=spec, parent=0)
        statement = self.joined(other_labels, summed, ColumnRef(0, "pk", "") if unknown else None)

        assert "RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW" in statement
        assert "hopsworks_label" not in statement
        assert "pit_rank_hopsworks" in statement

    def test_a_collect_with_labels_of_another_time_type_reads_the_running_history(self):
        # TestConstructorControllerCollect.java:1275-1281
        other_labels, of = self.labels_and_history({"ts": "date"}, ttl=3600)
        gathered = history_node(
            1,
            "fg1",
            of,
            ["fg1_collect"],
            collect=collect(1, of, 2, ["amount"], "fg1_collect"),
            parent=0,
        )
        statement = self.joined(other_labels, gathered)

        assert "ROWS BETWEEN 1 PRECEDING AND CURRENT ROW" in statement
        assert "hopsworks_label" not in statement
        # The time-to-live is counted in the microseconds of the label's day.
        assert "> UNIX_MICROS(CAST(`fg0`.`ts` AS TIMESTAMP)) - 3600000000" in statement

    def test_a_narrower_key_of_the_labels_takes_the_type_of_the_history(self):
        # TestConstructorControllerCollect.java:1197-1200
        narrow = table(
            "fs1", "labels_1", {"pk": "int", "ts": "datetime(6)", "is_fraud": "int"}, ["pk"], "ts"
        )
        fg1 = events()
        spec = aggregate(1, fg1, {"amount": ["sum"], "*": ["count"]}, untyped=("amount",))
        summed = history_node(1, "fg1", fg1, ["amount_sum", "count"], aggregate=spec, parent=0)
        root = node(
            0,
            "fg0",
            narrow,
            ["pk", "ts", "is_fraud"],
            joins=[join("LEFT", summed, (ref(0, narrow, "pk"), "pk"))],
        )

        assert rank(tree(root, point_in_time=True)) == rank(windowed_aggregate_join())

    def test_a_table_joined_twice_reads_the_query_of_each_node(self):
        # TestConstructorControllerCollect.java:1335-1338
        fg1 = events()
        spec = aggregate(
            1, fg1, {"amount": ["sum"], "*": ["count"]}, window=3600, untyped=("amount",)
        )
        summed = history_node(1, "fg1", fg1, ["amount_sum", "count"], aggregate=spec, parent=0)
        second = node(2, "fg2", fg1, ["category"], parent=0, prefix="b_")
        query = labels_to(summed, "LEFT", [join("LEFT", second, (ref(0, labels, "pk"), "pk"))])
        statement = one_line(rank(query))

        assert "`right_fg0`.`amount_sum` `amount_sum`" in statement
        assert "`right_fg1`.`b_category` `b_category`" in body(statement)

    def test_the_reach_of_an_aggregate_is_the_shorter_of_window_and_time_to_live(self):
        # TestConstructorControllerCollect.java:997-1006
        def reach(window, ttl):
            of = events(ttl=ttl)
            spec = aggregate(0, of, {"*": ["count"]}, window=window)
            return aggregate_reach_micros(history_node(0, "fg0", of, ["count"], aggregate=spec))

        assert reach(None, None) is None
        assert reach(60, None) == 60_000_000
        assert reach(60, 3600) == 60_000_000
        # A row exactly one time-to-live old has expired.
        assert reach(60, 60) == 59_999_999
        assert reach(None, 60) == 59_999_999
        assert history_ttl_seconds(node(0, "fg0", events(ttl=60), ["pk"])) is None


T0 = datetime(2026, 1, 1)
US = timedelta(microseconds=1)
HOUR = timedelta(hours=1)
PAYMENT_COLUMNS = {
    "user_id": "bigint",
    "ts": "datetime(6)",
    "amount": "int",
    "fee": "int",
    "tip": "bigint",
    "category": "varchar(8)",
}


def payments_table(ttl=None, **types):
    return hops.Table.declare(
        "shop",
        "payments",
        {**PAYMENT_COLUMNS, **types},
        ["user_id", "ts"],
        event_time="ts",
        ttl_seconds=ttl,
        ttl_column="ts" if ttl else None,
    )


payments = payments_table()
# Its rows expire an hour after their event time.
expiring = payments_table(ttl=3600)
# A key narrower than the one of the cases: their rows cannot stand among its
# events, so the rank form reads its running window and ranks.
narrow = payments_table(user_id="int")
cases = table(
    "shop",
    "cases",
    {"case_id": "bigint", "user_id": "bigint", "ts": "datetime(6)", "is_fraud": "int"},
    ["case_id"],
    "ts",
)
profiles = table(
    "shop",
    "profiles",
    {"user_id": "bigint", "updated": "datetime(6)", "tier": "int"},
    ["user_id", "updated"],
    "updated",
)


def payment(op, gci, seq, user_id, ts, amount, fee=None, tip=None, category="a"):
    return change(
        op, gci, seq, user_id=user_id, ts=ts, amount=amount, fee=fee, tip=tip, category=category
    )


PAYMENT_CHANGES = [
    payment("I", 10, 0, 1, T0 - 3 * HOUR, 1, 5, 2),
    # A microsecond before the lower bound of an hour's window that ends at T0.
    payment("I", 10, 1, 1, T0 - HOUR - US, 4, None, 7, "b"),
    # Exactly at that bound, and exactly an hour old at T0.
    payment("I", 10, 2, 1, T0 - HOUR, 2, 3, 3),
    # Corrected later: two changes with one event time.
    payment("I", 10, 3, 1, T0 - HOUR / 2, 9, 1, 9, "b"),
    payment("U", 12, 0, 1, T0 - HOUR / 2, 8, 1, 9, "b"),
    payment("I", 10, 4, 1, T0 - HOUR / 3, 64, 1, 1),
    payment("D", 11, 0, 1, T0 - HOUR / 3, 64, 1, 1),
    # Exactly at the time of a case, and a microsecond after it.
    payment("I", 10, 5, 1, T0, 16, 6, 1),
    payment("I", 10, 6, 1, T0 + US, 32, 2, 2, "b"),
    # Without an amount.
    payment("I", 10, 7, 2, T0 - HOUR / 6, None, 2, 4),
    payment("I", 10, 8, 2, T0 - HOUR / 12, 7, None, None),
    # A user without cases.
    payment("I", 10, 9, 4, T0 - HOUR, 100, 1, 1),
    # Only a row that has expired at T0 under a time-to-live of an hour.
    payment("I", 10, 10, 5, T0 - 2 * HOUR, 50, 1, 1),
    # At the time of user 1's row, for another user.
    payment("I", 10, 11, 6, T0, 3, 1, 1),
]
CASE_ROWS = [
    {"case_id": 1, "user_id": 1, "ts": T0, "is_fraud": 1},
    {"case_id": 2, "user_id": 1, "ts": T0 + 2 * HOUR, "is_fraud": 0},
    # Before the user's first payment.
    {"case_id": 3, "user_id": 1, "ts": T0 - 4 * HOUR, "is_fraud": 0},
    # Two cases of one user at one time.
    {"case_id": 4, "user_id": 1, "ts": T0 - HOUR / 2, "is_fraud": 0},
    {"case_id": 5, "user_id": 1, "ts": T0 - HOUR / 2, "is_fraud": 1},
    {"case_id": 6, "user_id": 2, "ts": T0, "is_fraud": 0},
    # A user without payments.
    {"case_id": 7, "user_id": 3, "ts": T0, "is_fraud": 0},
    {"case_id": 8, "user_id": 5, "ts": T0, "is_fraud": 1},
    {"case_id": 9, "user_id": 6, "ts": T0, "is_fraud": 0},
]
PROFILE_ROWS = [
    {"user_id": 1, "updated": T0 - 2 * HOUR, "tier": 1},
    {"user_id": 1, "updated": T0 - HOUR / 4, "tier": 2},
    {"user_id": 2, "updated": T0 + HOUR, "tier": 9},
]
PAYMENTS = current_rows(PAYMENT_CHANGES, ["user_id", "ts"])
TIME = pa.timestamp("us")
LAKE = PlainNaming(
    {
        ("shop", "payments"): Relation(("payments",), APPEND),
        ("shop", "cases"): ("cases",),
        ("shop", "profiles"): ("profiles",),
        ("shop", "visits"): ("visits",),
        ("shop", "sessions"): ("sessions",),
        ("shop", "users"): ("users",),
    }
)
RANK_FORM = replace(DUCKDB, asof_join=False)
# The statement Spark is given in everything but the quotes and the AS.
SPARK_SHAPED = replace(DUCKDB, asof_join=False, qualify=False)
FORMS = pytest.mark.parametrize(
    "dialect", [DUCKDB, RANK_FORM, SPARK_SHAPED], ids=["duckdb", "rank", "rank-subquery-source"]
)
KINDS = pytest.mark.parametrize("kind", ["left", "inner"])


@pytest.fixture(scope="module")
def con():
    connection = duckdb.connect()
    connection.execute("SET TimeZone = 'UTC'")
    connection.register(
        "payments",
        append_table(
            {
                "user_id": pa.int64(),
                "ts": TIME,
                "amount": pa.int32(),
                "fee": pa.int32(),
                "tip": pa.int64(),
                "category": pa.string(),
            },
            PAYMENT_CHANGES,
        ),
    )
    connection.register(
        "cases",
        mirror_table(
            {"case_id": pa.int64(), "user_id": pa.int64(), "ts": TIME, "is_fraud": pa.int32()},
            CASE_ROWS,
        ),
    )
    connection.register(
        "profiles",
        mirror_table({"user_id": pa.int64(), "updated": TIME, "tier": pa.int32()}, PROFILE_ROWS),
    )
    yield connection
    connection.close()


def run(con, query, dialect, **options):
    statement = generate(resolve(query), dialect, LAKE, **options)
    return con.sql(statement).to_arrow_table()


def ordered(rows):
    return sorted(rows, key=lambda row: tuple((item is None, str(item)) for item in row))


def up_to(user, until, keep=lambda row: True, since=None, after=None):
    """The payments of a user at or before `until`, newest first; from
    `since` on, or after `after`."""
    rows = [
        row
        for row in PAYMENTS
        if row["user_id"] == user
        and row["ts"] <= until
        and keep(row)
        and (since is None or row["ts"] >= since)
        and (after is None or row["ts"] > after)
    ]
    return sorted(rows, key=lambda row: row["ts"], reverse=True)


def summary(rows):
    """amount_sum, amount_count, amount_min, amount_max, amount_avg, count,
    fee_tip_greatest of `rows`, as an aggregate without matching rows reads
    for a left join."""
    amounts = [row["amount"] for row in rows if row["amount"] is not None]
    pairs = [(row["fee"], row["tip"]) for row in rows if None not in (row["fee"], row["tip"])]
    return (
        sum(amounts) if amounts else None,
        len(amounts),
        min(amounts, default=None),
        max(amounts, default=None),
        sum(amounts) / len(amounts) if amounts else None,
        len(rows),
        max((max(pair) for pair in pairs), default=None),
    )


FUNCTIONS = {
    "amount": ["sum", "count", "min", "max", "avg"],
    "*": ["count"],
    "fee,tip": ["greatest"],
}


def aggregated(of=payments, window=None, kind="left", keep=None):
    history_query = of.select(["amount", "fee", "tip"])
    if keep is not None:
        history_query = history_query.filter(keep)
    return cases.select(["case_id"]).join(
        history_query.aggregate(FUNCTIONS, window=window), on=["user_id"], join_type=kind
    )


def collected(of=payments, n=2, kind="left", ascending=False):
    return cases.select(["case_id"]).join(
        of.select(["amount"]).collect(n, ascending=ascending), on=["user_id"], join_type=kind
    )


def elements(rows):
    return [{"ts": row["ts"], "amount": row["amount"]} for row in rows]


def expect(rows_of_case, kind):
    """One row per case from `rows_of_case(case)`, which gives the payments
    the case reads; an inner join drops the cases that read none."""
    expected = []
    for case in CASE_ROWS:
        rows = rows_of_case(case)
        if rows or kind == "left":
            expected.append((case, rows))
    return expected


class TestExecuted:
    """The statements run on DuckDB over an append-mode table of payments, in
    the three forms a query can take; the expected rows are computed here."""

    def test_the_rows_of_the_test(self):
        assert [(row["ts"] - T0, row["amount"]) for row in reversed(up_to(1, T0 + HOUR))] == [
            (-3 * HOUR, 1),
            (-HOUR - US, 4),
            (-HOUR, 2),
            (-HOUR / 2, 8),
            (timedelta(0), 16),
            (US, 32),
        ]

    @FORMS
    @KINDS
    def test_an_aggregate_of_all_events_up_to_the_row(self, con, dialect, kind):
        result = run(con, aggregated(kind=kind), dialect)
        expected = [
            (case["case_id"], *summary(rows))
            for case, rows in expect(lambda case: up_to(case["user_id"], case["ts"]), kind)
        ]

        assert rows_of(result) == ordered(expected)
        by_case = {row[0]: row[1:] for row in expected}
        # The payment at the time of the case counts, the one a microsecond later does not.
        assert by_case[1] == (31, 5, 1, 16, 6.2, 5, 9)
        assert by_case[2][0] == 63
        assert by_case[4] == by_case[5] == (15, 4, 1, 8, 3.75, 4, 9)
        assert by_case[6] == (7, 1, 7, 7, 7.0, 2, 4)
        if kind == "left":
            assert by_case[3] == by_case[7] == (None, 0, None, None, None, 0, None)
        else:
            assert 3 not in by_case and 7 not in by_case

    @FORMS
    @KINDS
    def test_an_aggregate_over_a_window_that_ends_at_the_row(self, con, dialect, kind):
        result = run(con, aggregated(window=3600, kind=kind), dialect)
        expected = [
            (case["case_id"], *summary(rows))
            for case, rows in expect(
                lambda case: up_to(case["user_id"], case["ts"], since=case["ts"] - HOUR), kind
            )
        ]

        assert rows_of(result) == ordered(expected)
        by_case = {row[0]: row[1:] for row in expected}
        # The payment exactly an hour before the case is in, its neighbour a
        # microsecond earlier is out.
        assert by_case[1] == (26, 3, 2, 16, 26 / 3, 3, 9)
        assert by_case[4] == by_case[5] == (14, 3, 2, 8, 14 / 3, 3, 9)
        assert by_case[9] == (3, 1, 3, 3, 3.0, 1, 1)
        if kind == "left":
            # An empty window: the counts are 0 and the others NULL.
            assert by_case[2] == by_case[8] == (None, 0, None, None, None, 0, None)
        else:
            assert sorted(by_case) == [1, 4, 5, 6, 9]

    @FORMS
    def test_the_types_of_the_aggregates(self, con, dialect):
        for query in (aggregated(), aggregated(window=3600)):
            result = run(con, query, dialect)

            assert [str(kind) for kind in result.schema.types] == [
                "int64",
                "int64",
                "int64",
                "int32",
                "int32",
                "double",
                "int64",
                "int64",
            ]

    @FORMS
    @KINDS
    def test_an_aggregate_of_a_table_with_a_time_to_live(self, con, dialect, kind):
        result = run(con, aggregated(expiring, kind=kind), dialect)
        expected = [
            (case["case_id"], *summary(rows))
            for case, rows in expect(
                lambda case: up_to(case["user_id"], case["ts"], after=case["ts"] - HOUR), kind
            )
        ]

        assert rows_of(result) == ordered(expected)
        by_case = {row[0]: row[1:] for row in expected}
        # A row exactly one time-to-live old has expired: where the window
        # of an hour counts three payments, two are left.
        assert by_case[1] == (24, 2, 8, 16, 12.0, 2, 9)
        if kind == "left":
            assert by_case[8] == (None, 0, None, None, None, 0, None)

    @FORMS
    def test_a_window_shorter_than_the_time_to_live(self, con, dialect):
        result = run(con, aggregated(expiring, window=1800), dialect)
        expected = [
            (
                case["case_id"],
                *summary(up_to(case["user_id"], case["ts"], since=case["ts"] - HOUR / 2)),
            )
            for case in CASE_ROWS
        ]

        assert rows_of(result) == ordered(expected)

    @FORMS
    @KINDS
    def test_the_filter_of_the_aggregate_applies_before_it(self, con, dialect, kind):
        def only_a(row):
            return row["category"] == "a"

        for window, since in ((None, None), (3600, HOUR)):
            query = aggregated(window=window, kind=kind, keep=payments.category == "a")
            expected = [
                (case["case_id"], *summary(rows))
                for case, rows in expect(
                    lambda case, since=since: up_to(
                        case["user_id"],
                        case["ts"],
                        only_a,
                        since=None if since is None else case["ts"] - since,
                    ),
                    kind,
                )
            ]

            assert rows_of(run(con, query, dialect)) == ordered(expected)

    @FORMS
    @KINDS
    def test_collect_of_the_newest_rows_at_the_time_of_the_row(self, con, dialect, kind):
        result = run(con, collected(kind=kind), dialect)
        expected = [
            (case["case_id"], elements(rows[:2]))
            for case, rows in expect(lambda case: up_to(case["user_id"], case["ts"]), kind)
        ]

        assert result.column_names == ["case_id", "payments_collect"]
        assert dict(rows_of(result)) == dict(expected)
        by_case = dict(expected)
        assert [item["amount"] for item in by_case[1]] == [16, 8]
        assert [item["amount"] for item in by_case[4]] == [8, 2]
        assert by_case[4] == by_case[5]
        # One payment in the history, where two are asked for.
        assert [item["amount"] for item in by_case[8]] == [50]
        if kind == "left":
            assert by_case[3] == by_case[7] == []
        else:
            assert 3 not in by_case and 7 not in by_case

    @FORMS
    def test_collect_of_more_rows_than_the_history_has_and_oldest_first(self, con, dialect):
        every = dict(rows_of(run(con, collected(n=10), dialect)))
        oldest_first = dict(rows_of(run(con, collected(n=3, ascending=True), dialect)))

        for case in CASE_ROWS:
            rows = up_to(case["user_id"], case["ts"])
            assert every[case["case_id"]] == elements(rows)
            assert oldest_first[case["case_id"]] == elements(reversed(rows[:3]))
        assert [item["amount"] for item in every[2]] == [32, 16, 8, 2, 4, 1]

    @FORMS
    @KINDS
    def test_collect_of_a_table_with_a_time_to_live(self, con, dialect, kind):
        result = run(con, collected(expiring, n=3, kind=kind), dialect)

        def alive(case):
            rows = up_to(case["user_id"], case["ts"])
            # The newest three, without those that had expired at the case.
            return [row for row in rows[:3] if row["ts"] > case["ts"] - HOUR]

        expected = [(case["case_id"], elements(rows)) for case, rows in expect(alive, kind)]

        assert dict(rows_of(result)) == dict(expected)
        by_case = dict(expected)
        # The payment exactly an hour old has expired.
        assert [item["amount"] for item in by_case[1]] == [16, 8]
        if kind == "left":
            # The newest payment of the user is older than an hour: it reads
            # as no payment at all.
            assert by_case[2] == by_case[8] == []
        else:
            assert 2 not in by_case and 8 not in by_case

    @FORMS
    def test_the_key_of_a_collect_that_had_expired_is_null(self, con, dialect):
        query = cases.select(["case_id"]).join(
            expiring.select(["user_id", "amount"]).collect(2), on=["user_id"], prefix="p_"
        )
        result = run(con, query, dialect)

        assert result.column_names == ["case_id", "p_user_id", "p_payments_collect"]
        keys = {row[0]: row[1] for row in rows_of(result)}
        assert keys == {1: 1, 2: None, 3: None, 4: 1, 5: 1, 6: 2, 7: None, 8: None, 9: 6}

    @FORMS
    def test_the_filter_of_the_collect_applies_before_it(self, con, dialect):
        query = cases.select(["case_id"]).join(
            payments.select(["amount"]).filter(payments.category == "b").collect(2), on=["user_id"]
        )

        assert dict(rows_of(run(con, query, dialect))) == {
            case["case_id"]: elements(
                up_to(case["user_id"], case["ts"], lambda row: row["category"] == "b")[:2]
            )
            for case in CASE_ROWS
        }

    @FORMS
    def test_two_histories_and_a_plain_table(self, con, dialect):
        query = (
            cases.select(["case_id"])
            .filter(cases.user_id != 6)
            .join(payments.select(["amount"]).collect(2), on=["user_id"])
            .join(
                payments.select(["fee"]).aggregate({"fee": ["sum"], "*": ["count"]}, window=3600),
                on=["user_id"],
                prefix="hour_",
            )
            .join(
                payments.select(["tip"]).aggregate({"tip": ["max"]}),
                on=["user_id"],
                join_type="inner",
            )
            .join(profiles.select(["tier"]), on=["user_id"])
        )
        expected = []
        for case in CASE_ROWS:
            rows = up_to(case["user_id"], case["ts"])
            hour = up_to(case["user_id"], case["ts"], since=case["ts"] - HOUR)
            tips = [row["tip"] for row in rows if row["tip"] is not None]
            if case["user_id"] == 6 or not rows:
                continue
            fees = [row["fee"] for row in hour if row["fee"] is not None]
            known = [
                row
                for row in PROFILE_ROWS
                if row["user_id"] == case["user_id"] and row["updated"] <= case["ts"]
            ]
            expected.append(
                (
                    case["case_id"],
                    elements(rows[:2]),
                    sum(fees) if fees else None,
                    len(hour),
                    max(tips, default=None),
                    max(known, key=lambda row: row["updated"])["tier"] if known else None,
                )
            )

        assert rows_of(run(con, query, dialect)) == ordered(expected)
        assert [row[0] for row in ordered(expected)] == [1, 2, 4, 5, 6, 8]

    @pytest.mark.parametrize("dialect", [RANK_FORM, SPARK_SHAPED], ids=["rank", "rank-subquery"])
    def test_the_rank_form_reads_a_running_window_when_labels_cannot_join_the_events(
        self, con, dialect
    ):
        statement = generate(resolve(collected(narrow)), dialect, LAKE)

        assert "hopsworks_label" not in statement and "pit_rank_hopsworks" in statement
        assert rows_of(con.sql(statement).to_arrow_table()) == rows_of(
            run(con, collected(), dialect)
        )
        assert rows_of(run(con, aggregated(narrow), dialect)) == rows_of(
            run(con, aggregated(), dialect)
        )

    def test_which_plan_each_form_takes(self):
        def statement(query, dialect):
            return generate(resolve(query), dialect, LAKE)

        assert "ASOF LEFT JOIN (SELECT" in statement(collected(), DUCKDB)
        assert "hopsworks_label_time" in statement(collected(), RANK_FORM)
        assert "pit_rank_hopsworks" not in statement(aggregated(), RANK_FORM)
        # A window is anchored at the row of the root, which an ASOF join cannot do.
        assert statement(aggregated(window=3600), DUCKDB).startswith("WITH right_fg0 AS (")
        assert "hopsworks_tl_spine" in statement(aggregated(expiring), DUCKDB)
        assert statement(aggregated(window=3600), DUCKDB) == statement(
            aggregated(window=3600), RANK_FORM
        )

    def test_an_append_mode_table_is_read_through_its_source_relation_everywhere(self):
        source = (
            'FROM "payments"\nQUALIFY ROW_NUMBER() OVER (PARTITION BY "user_id", "ts" '
            'ORDER BY "_gci" DESC, "_seq" DESC) = 1 AND "_op" <> \'D\')'
        )

        def reads(query, dialect):
            statement = generate(resolve(query), dialect, LAKE)
            assert statement.count('"payments"') == statement.count(source)
            return statement.count(source)

        assert reads(collected(), DUCKDB) == 1
        assert reads(aggregated(), DUCKDB) == 1
        # The timeline of the labels is read for the labels and for the blocks.
        assert reads(collected(), RANK_FORM) == 2
        assert reads(aggregated(), RANK_FORM) == 1
        assert reads(aggregated(window=3600), DUCKDB) == 1


class TestExecutedRoot:
    """A collected or aggregated root: each of its rows carries the history up
    to itself, and the tables joined to it are read as of its time."""

    def profile_at(self, row):
        known = [
            profile
            for profile in PROFILE_ROWS
            if profile["user_id"] == row["user_id"] and profile["updated"] <= row["ts"]
        ]
        return max(known, key=lambda profile: profile["updated"])["tier"] if known else None

    def collect_root(self, n=2):
        return (
            payments.select(["user_id", "amount"])
            .collect(n)
            .join(profiles.select(["tier"]), on=["user_id"])
        )

    @FORMS
    def test_collect(self, con, dialect):
        result = run(con, self.collect_root(), dialect)
        expected = [
            (row["user_id"], elements(up_to(row["user_id"], row["ts"])[:2]), self.profile_at(row))
            for row in PAYMENTS
        ]

        assert result.column_names == ["user_id", "payments_collect", "tier"]
        assert rows_of(result) == ordered(expected)
        assert len(expected) == len(PAYMENTS) == 11

    @FORMS
    def test_a_start_time_selects_rows_and_keeps_their_earlier_history(self, con, dialect):
        result = run(con, self.collect_root(), dialect, start_time=T0, end_time=T0 + HOUR)
        expected = [
            (row["user_id"], elements(up_to(row["user_id"], row["ts"])[:2]), self.profile_at(row))
            for row in PAYMENTS
            if T0 <= row["ts"] < T0 + HOUR
        ]

        assert rows_of(result) == ordered(expected)
        # The first row of the read still has the payment before the start.
        first = next(row for row in expected if row[0] == 1 and row[1][0]["ts"] == T0)
        assert [item["amount"] for item in first[1]] == [16, 8]

    @FORMS
    def test_a_start_that_is_the_end_reads_nothing(self, con, dialect):
        # One object for both bounds, as a caller with one instant passes it.
        statement = generate(
            resolve(self.collect_root()), dialect, LAKE, start_time=T0, end_time=T0
        )

        assert "\"ts\" >= TIMESTAMP '2026-01-01 00:00:00.000'" in statement
        assert "\"ts\" < TIMESTAMP '2026-01-01 00:00:00.000'" in statement
        assert run(con, self.collect_root(), dialect, start_time=T0, end_time=T0).num_rows == 0
        assert rows_of(
            run(con, self.collect_root(), dialect, start_time=T0, end_time=T0 + US)
        ) == ordered(
            (row["user_id"], elements(up_to(row["user_id"], row["ts"])[:2]), self.profile_at(row))
            for row in PAYMENTS
            if row["ts"] == T0
        )

    @FORMS
    def test_aggregate_with_a_window(self, con, dialect):
        query = (
            payments.select(["user_id", "amount"])
            .aggregate({"amount": ["sum"], "*": ["count"]}, window=3600)
            .join(profiles.select(["tier"]), on=["user_id"])
        )
        expected = []
        for row in PAYMENTS:
            rows = up_to(row["user_id"], row["ts"], since=row["ts"] - HOUR)
            amounts = [item["amount"] for item in rows if item["amount"] is not None]
            expected.append(
                (row["user_id"], sum(amounts) if amounts else None, len(rows), self.profile_at(row))
            )

        assert rows_of(run(con, query, dialect)) == ordered(expected)

    @FORMS
    def test_collect_of_a_table_with_a_time_to_live(self, con, dialect):
        query = (
            expiring.select(["user_id", "amount"])
            .collect(3)
            .join(profiles.select(["tier"]), on=["user_id"])
        )
        expected = [
            (
                row["user_id"],
                elements(
                    item
                    for item in up_to(row["user_id"], row["ts"])[:3]
                    if item["ts"] > row["ts"] - HOUR
                ),
                self.profile_at(row),
            )
            for row in PAYMENTS
        ]

        assert rows_of(run(con, query, dialect)) == ordered(expected)


visits = table(
    "shop",
    "visits",
    {"user_id": "bigint", "device": "int", "ts": "datetime(6)", "pages": "int"},
    ["user_id", "device", "ts"],
    "ts",
)
sessions = table(
    "shop",
    "sessions",
    {"session_id": "bigint", "device": "int", "user_id": "bigint", "ts": "datetime(6)"},
    ["session_id"],
    "ts",
)
VISIT_ROWS = [
    {"user_id": user, "device": device, "ts": T0 + at * HOUR, "pages": pages}
    for user, device, at, pages in [
        (1, 1, 0, 1),
        (1, 1, 1, 2),
        (1, 1, 2, 4),
        (1, 2, 1, 8),
        (2, 1, 1, 16),
        (2, 1, 3, 32),
    ]
]
SESSION_ROWS = [
    {"session_id": number, "device": device, "user_id": user, "ts": T0 + at * HOUR}
    for number, (user, device, at) in enumerate(
        [(1, 1, 1), (1, 1, 5), (1, 2, 0), (1, 2, 1), (2, 1, 2), (2, 2, 2), (1, 1, 1)], start=1
    )
]


@pytest.fixture(scope="module")
def lake(con):
    con.register(
        "visits",
        mirror_table(
            {"user_id": pa.int64(), "device": pa.int32(), "ts": TIME, "pages": pa.int32()},
            VISIT_ROWS,
        ),
    )
    con.register(
        "sessions",
        mirror_table(
            {"session_id": pa.int64(), "device": pa.int32(), "user_id": pa.int64(), "ts": TIME},
            SESSION_ROWS,
        ),
    )
    return con


class TestExecutedCompositeKeys:
    def seen(self, session, since=None):
        rows = [
            row
            for row in VISIT_ROWS
            if (row["user_id"], row["device"]) == (session["user_id"], session["device"])
            and row["ts"] <= session["ts"]
            and (since is None or row["ts"] >= session["ts"] - since)
        ]
        return sorted(rows, key=lambda row: row["ts"], reverse=True)

    @FORMS
    @KINDS
    def test_a_collect_and_two_aggregates_on_a_key_of_two_columns(self, lake, dialect, kind):
        query = (
            sessions.select(["session_id"])
            .join(visits.select(["pages"]).collect(2), on=["device", "user_id"], join_type=kind)
            .join(
                visits.select(["pages"]).aggregate({"pages": ["sum"], "*": ["count"]}),
                on=["user_id", "device"],
                join_type=kind,
                prefix="all_",
            )
            .join(
                visits.select(["pages"]).aggregate({"pages": ["max"]}, window=3600),
                on=["user_id", "device"],
                join_type=kind,
                prefix="hour_",
            )
        )
        expected = []
        for session in SESSION_ROWS:
            rows = self.seen(session)
            hour = self.seen(session, HOUR)
            if kind == "inner" and not (rows and hour):
                continue
            expected.append(
                (
                    session["session_id"],
                    [{"ts": row["ts"], "pages": row["pages"]} for row in rows[:2]],
                    sum(row["pages"] for row in rows) if rows else None,
                    len(rows),
                    max((row["pages"] for row in hour), default=None),
                )
            )

        assert rows_of(run(lake, query, dialect)) == ordered(expected)
        if kind == "left":
            assert [row[0] for row in ordered(expected)] == [1, 2, 3, 4, 5, 6, 7]
            # The same user and device at the same time: two rows of the root.
            assert (
                expected[0][1:]
                == expected[6][1:]
                == (
                    [{"ts": T0 + HOUR, "pages": 2}, {"ts": T0, "pages": 1}],
                    3,
                    2,
                    2,
                )
            )
        else:
            assert [row[0] for row in ordered(expected)] == [1, 4, 5, 7]


class TestTimeToLiveWithoutPointInTime:
    """A query that is not point-in-time reads a table with a time-to-live as
    RonDB holds it at the time of the read."""

    users = table("shop", "users", {"user_id": "bigint", "tier": "int"}, ["user_id"])

    def query(self, of, fold):
        return self.users.select(["user_id"]).join(fold(of.select(["amount"])), on=["user_id"])

    def test_the_bound_is_in_the_derived_table(self):
        query = self.query(
            expiring, lambda q: q.filter(expiring.fee > 0).aggregate({"amount": ["sum"]}, window=60)
        )
        statement = generate(resolve(query), "spark", HOPSWORKS, now=T0)

        assert (
            "WHERE `fg0`.`fee` > 0 AND `fg0`.`ts` > TIMESTAMP '2025-12-31 23:00:00.000' "
            "AND `fg0`.`ts` >= TIMESTAMP '2025-12-31 23:59:00.000') `fg0_src`"
        ) in statement
        assert "`ts` >" not in generate(
            resolve(self.query(payments, lambda q: q.collect(2))), "spark", HOPSWORKS, now=T0
        )

    def test_executed(self, con):
        con.register(
            "users",
            mirror_table(
                {"user_id": pa.int64(), "tier": pa.int32()},
                [{"user_id": user, "tier": 1} for user in (1, 2, 5)],
            ),
        )
        now = T0 + US

        def alive(user):
            return [row for row in up_to(user, now + HOUR) if row["ts"] > now - HOUR]

        counted = self.query(expiring, lambda q: q.aggregate({"amount": ["sum"], "*": ["count"]}))
        gathered = self.query(expiring, lambda q: q.collect(2))

        assert rows_of(run(con, counted, DUCKDB, now=now)) == [
            (1, 56, 3),
            (2, 7, 2),
            (5, None, 0),
        ]
        assert dict(rows_of(run(con, gathered, DUCKDB, now=now))) == {
            user: elements(alive(user)[:2]) for user in (1, 2, 5)
        }
        # Without a time-to-live every row counts.
        every = self.users.select(["user_id"]).join(
            payments.select([]).aggregate({"*": ["count"]}), on=["user_id"]
        )
        assert rows_of(run(con, every, DUCKDB, now=now)) == [(1, 6), (2, 2), (5, 1)]


class TestRefused:
    def history(self, of, fold=lambda q: q.collect(2)):
        return cases.select(["case_id"]).join(fold(of.select(["amount"])), on=["user_id"])

    def test_a_time_to_live_that_leaves_no_history(self):
        # TestConstructorControllerCollect.java:1020-1021
        with pytest.raises(HistoryTtlEmptyError, match="time-to-live of 0 seconds") as refused:
            resolve(self.history(payments_table(ttl=0)))
        assert refused.value.code == "PUSHDOWN_PIT_UNSUPPORTED"

    def test_a_time_to_live_on_another_column_than_the_event_time(self):
        other = hops.Table.declare(
            "shop",
            "payments",
            {**PAYMENT_COLUMNS, "created": "datetime(6)"},
            ["user_id", "ts"],
            event_time="ts",
            ttl_seconds=3600,
            ttl_column="created",
        )

        with pytest.raises(HistoryTtlColumnError, match="on column 'created'") as refused:
            resolve(self.history(other))
        assert refused.value.code is None
        # A query that is not point-in-time bounds the column of the time-to-live.
        users = TestTimeToLiveWithoutPointInTime.users
        query = users.select(["user_id"]).join(other.select(["amount"]).collect(2), on=["user_id"])
        # RonDB keeps a row whose time is NULL.
        assert (
            "WHERE (`fg0`.`created` IS NULL OR "
            "`fg0`.`created` > TIMESTAMP '2025-12-31 23:00:00.000')"
        ) in generate(resolve(query), "spark", HOPSWORKS, now=T0)

    def test_a_time_to_live_counted_from_an_event_time_that_is_no_time(self):
        by_day = table(
            "shop",
            "cases",
            {"case_id": "bigint", "user_id": "bigint", "ts": "date"},
            ["case_id"],
            "ts",
        )
        summed = by_day.select(["case_id"]).join(
            expiring.select(["amount"]).aggregate({"amount": ["sum"]}), on=["user_id"]
        )

        with pytest.raises(
            HistoryTtlEventTimeTypeError, match="'ts' of type 'date' in table cases"
        ):
            resolve(summed)
        # A collect counts in whole days of a date.
        resolve(
            by_day.select(["case_id"]).join(expiring.select(["amount"]).collect(2), on=["user_id"])
        )

    def test_a_window_joined_to_a_root_whose_event_time_is_a_date(self):
        by_day = table(
            "shop",
            "cases",
            {"case_id": "bigint", "user_id": "bigint", "ts": "date"},
            ["case_id"],
            "ts",
        )
        query = by_day.select(["case_id"]).join(
            payments.select(["amount"]).aggregate({"amount": ["sum"]}, window=60), on=["user_id"]
        )

        with pytest.raises(WindowedAggregateEventTimeTypeError, match="timestamp event times only"):
            resolve(query)

    def test_a_window_joined_on_a_string_to_a_number(self):
        # The join would match the labels '1' and '01' to the events of key 1,
        # and the timeline would then count each event for '1' twice and for
        # '01' not at all.
        by_text = table(
            "shop",
            "cases",
            {"case_id": "bigint", "user_id": "varchar(8)", "ts": "datetime(6)"},
            ["case_id"],
            "ts",
        )

        def joined(of, **window):
            return by_text.select(["case_id"]).join(
                of.select(["amount"]).aggregate({"amount": ["sum"]}, **window), on=["user_id"]
            )

        for query in (joined(payments, window=60), joined(expiring)):
            with pytest.raises(QueryError, match="both strings or both not"):
                generate(resolve(query), "duckdb", LAKE)
        # Without a window the join decides, in either form.
        for dialect in (DUCKDB, RANK_FORM):
            assert "hopsworks_label" not in generate(resolve(joined(payments)), dialect, LAKE)
        # A bigint and a double are compared as doubles, in which two labels can be one.
        lossy = table(
            "shop",
            "payments",
            {"user_id": "double", "ts": "datetime(6)", "amount": "int", "fee": "int", "tip": "int"},
            ["user_id", "ts"],
            "ts",
        )
        with pytest.raises(QueryError, match="holds every value of both exactly"):
            generate(resolve(aggregated(lossy, window=60)), "duckdb", LAKE)
        # Two numbers of different widths are one value in either place.
        generate(resolve(aggregated(narrow, window=60)), "duckdb", LAKE)


@pytest.mark.parametrize(
    ("first", "second", "agree"),
    [
        ("bigint", "double", False),
        ("int", "double", True),
        ("int", "float", False),
        ("smallint", "float", True),
        ("float", "double", True),
        ("double", "double", True),
        ("bigint", "decimal(20,0)", True),
        ("bigint", "decimal(38,20)", False),
        ("decimal(10,2)", "double", True),
        ("decimal(20,0)", "double", False),
        ("decimal(38,0)", "decimal(38,0)", True),
        ("decimal(38,0)", "decimal(38,10)", False),
        ("date", "timestamp", True),
        ("string", "string", True),
        ("string", "int", False),
        ("", "double", True),
    ],
)
def test_which_key_types_have_one_that_holds_both(first, second, agree):
    assert history.partitions_as_it_joins(first, second) is agree
    assert history.partitions_as_it_joins(second, first) is agree


class TestFeatureView:
    """The view of the plan's example: labels with the spend of the last hour
    and the profile, both as of the label's time."""

    def test_training_data(self):
        query = (
            cases.select(["case_id", "is_fraud"])
            .join(
                payments.select(["amount"]).aggregate(
                    {"amount": ["sum"], "*": ["count"]}, window=timedelta(hours=1)
                ),
                on=["user_id"],
            )
            .join(profiles.select(["tier"]), on=["user_id"])
        )
        view = hops.FeatureView("fraud", query, 1, labels=["is_fraud"])
        offline = TableOffline(
            {
                ("shop", "payments"): append_table(
                    {
                        "user_id": pa.int64(),
                        "ts": TIME,
                        "amount": pa.int32(),
                        "fee": pa.int32(),
                        "tip": pa.int64(),
                        "category": pa.string(),
                    },
                    PAYMENT_CHANGES,
                ),
                ("shop", "cases"): mirror_table(
                    {
                        "case_id": pa.int64(),
                        "user_id": pa.int64(),
                        "ts": TIME,
                        "is_fraud": pa.int32(),
                    },
                    CASE_ROWS,
                ),
                ("shop", "profiles"): mirror_table(
                    {"user_id": pa.int64(), "updated": TIME, "tier": pa.int32()}, PROFILE_ROWS
                ),
            }
        )
        features, labels_read = view.training_data(offline=offline, dataframe_type="arrow")

        expected = {}
        for case in CASE_ROWS:
            hour = up_to(case["user_id"], case["ts"], since=case["ts"] - HOUR)
            amounts = [row["amount"] for row in hour if row["amount"] is not None]
            known = [
                row
                for row in PROFILE_ROWS
                if row["user_id"] == case["user_id"] and row["updated"] <= case["ts"]
            ]
            expected[case["case_id"]] = (
                sum(amounts) if amounts else None,
                len(hour),
                max(known, key=lambda row: row["updated"])["tier"] if known else None,
                case["is_fraud"],
            )
        assert features.column_names == ["case_id", "amount_sum", "count", "tier"]
        read = {
            row["case_id"]: (row["amount_sum"], row["count"], row["tier"], label)
            for row, label in zip(features.to_pylist(), labels_read.column("is_fraud").to_pylist())
        }
        assert read == expected
        assert view.get_batch_query(dialect="spark").startswith(
            "WITH right_fg0 AS (SELECT *\nFROM (SELECT "
        )
        assert "hopsworks_tl_spine" in view.get_batch_query(dialect="duckdb")


EPOCH = datetime(1970, 1, 1)


def second(seconds):
    return EPOCH + timedelta(microseconds=round(seconds * 1_000_000))


def seconds_of(moment):
    return None if moment is None else round((moment - EPOCH) / timedelta(seconds=1), 6)


class _Store:
    """A DuckDB database with the schema fs1 of the backend's statements."""

    def __init__(self):
        self.connection = duckdb.connect()
        self.connection.execute("SET TimeZone = 'UTC'")
        self.connection.execute("CREATE SCHEMA fs1")

    def load(self, name, fields, rows):
        self.connection.register("loaded", pa.Table.from_pylist(rows, schema=pa.schema(fields)))
        self.connection.execute(f"CREATE OR REPLACE TABLE fs1.{name} AS SELECT * FROM loaded")
        self.connection.unregister("loaded")

    def events_and_labels(self, source, spine):
        self.load(
            "fg1_1",
            [("pk", pa.int64()), ("ts", TIME), ("amount", pa.float64())],
            [{"pk": pk, "ts": second(at), "amount": amount} for pk, at, amount in source],
        )
        self.load(
            "labels_1",
            [("pk", pa.int64()), ("ts", TIME), ("is_fraud", pa.float64())],
            [{"pk": pk, "ts": second(at), "is_fraud": label} for pk, at, label in spine],
        )
        return self.connection


class TestBackendFixtures:
    """The trees of the backend's statements, run on the rows the Hopsworks
    client runs those statements on (python/tests/engine/test_pit_*.py in
    hopsworks-api), which sit on the boundaries: a row on the lower bound of a
    window and a fraction of a second beside it, a root row long after the
    entity's last event, the same root row twice, a key that is NULL, a row
    on a bucket boundary, a window that starts before the epoch, values a
    subtraction would lose. The expected rows are computed here."""

    @pytest.fixture
    def fs1(self):
        store = _Store()
        yield store
        store.connection.close()

    def rows(self, connection, statement):
        return [
            tuple(seconds_of(item) if isinstance(item, datetime) else item for item in row)
            for row in connection.sql(statement).fetchall()
        ]

    SOURCE = ((1, 1000.0, 1.0), (1, 2000.0, 2.0), (1, 4000.0, 4.0), (1, 4600.5, 8.0))
    SPINE = (
        (1, 4600.0, 0.0),  # the event at 1000 is on the bound of the hour
        (1, 4601.0, 0.0),
        (1, 4601.0, 0.0),  # the same row again
        (1, 8200.4, 0.0),  # a tenth of a second before the event at 4600.5 leaves
        (1, 8200.6, 0.0),  # and a tenth after
        (1, 9999.0, 1.0),  # long after the last event
        (2, 4600.0, 1.0),  # an entity without events
    )

    def in_window(self, source, entity, at, width=3600.0):
        return [
            amount
            for pk, when, amount in source
            if pk == entity and round((at - width) * 1e6) <= round(when * 1e6) <= round(at * 1e6)
        ]

    @pytest.mark.parametrize("dialect", [DUCKDB, SPARK_SHAPED], ids=["duckdb", "subquery-source"])
    def test_sum_and_count_over_a_window(self, fs1, dialect):
        connection = fs1.events_and_labels(self.SOURCE, self.SPINE)
        expected = []
        for entity, at, label in self.SPINE:
            window = self.in_window(self.SOURCE, entity, at)
            expected.append((entity, at, label, sum(window) if window else None, len(window)))

        result = self.rows(connection, rank(windowed_aggregate_join(3600), dialect))

        assert ordered(result) == ordered(expected)
        assert (1, 4600.0, 0.0, 7.0, 3) in expected and (1, 8200.6, 0.0, None, 0) in expected

    def test_minimum_maximum_and_average_over_a_window(self, fs1):
        source = [
            (1, 1000.0, 5.0),
            (1, 2000.0, 1.0),
            (1, 4000.0, 9.0),
            (1, 4600.5, 3.0),
            (1, 6500.0, None),
        ]
        spine = [
            (1, 4600.0, 0.0),
            (1, 4600.0, 0.0),
            (1, 7200.0, 0.0),  # on a bucket boundary: 2 x 3600
            (1, 2000.0, 0.0),  # its window starts before the epoch
            (1, 6600.0, 0.0),
            (1, 9999.0, 1.0),
            (2, 4600.0, 1.0),
        ]
        connection = fs1.events_and_labels(source, spine)
        expected = []
        for entity, at, label in spine:
            window = [amount for amount in self.in_window(source, entity, at) if amount is not None]
            expected.append(
                (
                    entity,
                    at,
                    label,
                    min(window, default=None),
                    max(window, default=None),
                    sum(window) / len(window) if window else None,
                )
            )
        query = windowed_aggregate_join(
            3600, functions={"amount": ["min", "max", "avg"]}, typed=True
        )

        assert ordered(self.rows(connection, rank(query, DUCKDB))) == ordered(expected)
        assert (1, 7200.0, 0.0, 3.0, 9.0, 6.0) in expected
        assert (1, 2000.0, 0.0, 1.0, 5.0, 3.0) in expected

    def test_events_of_one_entity_at_one_time_all_count(self, fs1):
        # A table of hops has one row per entity and event time; the tables
        # of the backend's statements can have more.
        source = [(1, 1000.0, 1.0), (1, 1000.0, 2.0), (1, 2000.0, 4.0), (1, 2000.0, 8.0)]
        spine = [(1, 1000.0, 0.0), (1, 2000.0, 0.0), (1, 4600.0, 0.0), (1, 5600.0, 1.0)]
        connection = fs1.events_and_labels(source, spine)

        def read(statement):
            return {row[1]: row[3:] for row in self.rows(connection, statement)}

        every = {1000.0: (3.0, 2), 2000.0: (15.0, 4), 4600.0: (15.0, 4), 5600.0: (15.0, 4)}
        assert read(asof(windowed_aggregate_join())) == every
        assert read(rank(windowed_aggregate_join(), DUCKDB)) == every
        # The two events at 1000 are on the bound of the hour that ends at 4600.
        assert read(rank(windowed_aggregate_join(3600), DUCKDB)) == {
            1000.0: (3.0, 2),
            2000.0: (15.0, 4),
            4600.0: (15.0, 4),
            5600.0: (12.0, 2),
        }

    def test_a_value_that_left_the_window_leaves_no_trace(self, fs1):
        # A sum kept by adding and subtracting would give 0.0 for the second
        # row, (1e16 + 1.0) - 1e16, and NaN for every row after the NaN.
        source = [(1, 0.0, 1e16), (1, 1e-06, 1.0), (1, 10.0, float("nan")), (1, 3600.5, 2.0)]
        spine = [
            (1, 1000.0, 0.0),
            (1, 3600.000001, 0.0),
            (1, 3610.000001, 0.0),
            (1, 3601.000001, 0.0),
        ]
        connection = fs1.events_and_labels(source, spine)

        result = {
            row[1]: ("NaN" if row[3] != row[3] else row[3], row[4])
            for row in self.rows(connection, rank(windowed_aggregate_join(3600), DUCKDB))
        }

        assert result == {
            1000.0: ("NaN", 3),
            3600.000001: ("NaN", 2),
            3610.000001: (2.0, 1),
            3601.000001: ("NaN", 2),
        }

    TTL_SOURCE = (*SOURCE, (3, 100.0, 16.0))
    TTL_SPINE = (
        (1, 500.0, 0.0),  # before the first event
        (1, 1500.0, 0.0),
        (1, 4500.0, 0.0),
        (1, 4600.0, 0.0),  # the event at 1000 is exactly one time-to-live old
        (1, 4600.0 - 1e-6, 0.0),
        (1, 5600.0, 0.0),  # the event at 2000 expires while the entity is idle
        (1, 7600.0, 0.0),
        (1, 8200.5, 0.0),  # the last event is exactly one time-to-live old
        (1, 8200.5 - 1e-6, 0.0),
        (1, 90000.0, 1.0),
        (2, 4600.0, 1.0),  # no events
        (3, 4000.0, 1.0),
    )

    def live(self, entity, at, ttl=3600):
        """The entity's events that have not expired at `at`, newest first."""
        aged = [
            (round((at - when) * 1e6), when, amount)
            for pk, when, amount in self.TTL_SOURCE
            if pk == entity
        ]
        return [(when, amount) for age, when, amount in sorted(aged) if 0 <= age < ttl * 10**6]

    @pytest.mark.parametrize("kind", ["LEFT", "INNER"])
    @pytest.mark.parametrize("form", ["asof", "rank"])
    def test_collect_with_a_time_to_live(self, fs1, kind, form):
        connection = fs1.events_and_labels(self.TTL_SOURCE, self.TTL_SPINE)
        query = ttl_collect_join(kind)
        statement = asof(query) if form == "asof" else rank(query, DUCKDB)
        expected = []
        for entity, at, label in self.TTL_SPINE:
            newest = self.live(entity, at)[:2]
            if newest:
                expected.append((entity, round(at, 6), label, entity, newest[0][0], newest))
            elif kind == "LEFT":
                # Its key and time are missing and its array is empty.
                expected.append((entity, round(at, 6), label, None, None, []))

        result = [
            (*row[:5], [(seconds_of(item["ts"]), item["amount"]) for item in row[5]])
            for row in self.rows(connection, statement)
        ]

        assert ordered(result) == ordered(expected)

    def test_collect_with_a_time_to_live_on_the_root(self, fs1):
        connection = fs1.events_and_labels(self.TTL_SOURCE, self.TTL_SPINE)

        result = [
            (row[0], row[1], [(seconds_of(item["ts"]), item["amount"]) for item in row[2]])
            for row in self.rows(connection, asof(collect_root(ttl=3600)))
        ]

        # A row of the root is matched to no label, to one, or to none again
        # after a label: once each here, since labels are joined as of its time.
        assert ordered(result) == ordered(
            (entity, at, self.live(entity, at)[:2]) for entity, at, _ in self.TTL_SOURCE
        )

    def test_aggregate_with_a_time_to_live(self, fs1):
        connection = fs1.events_and_labels(self.TTL_SOURCE, self.TTL_SPINE)
        expected = []
        for entity, at, label in self.TTL_SPINE:
            amounts = [amount for _, amount in self.live(entity, at)]
            expected.append(
                (entity, round(at, 6), label, sum(amounts) if amounts else None, len(amounts))
            )

        result = self.rows(connection, rank(windowed_aggregate_join(ttl=3600), DUCKDB))

        assert ordered(result) == ordered(expected)

    @pytest.mark.parametrize("form", ["asof", "rank"])
    def test_a_start_time_on_a_collected_or_aggregated_root(self, fs1, form):
        connection = fs1.events_and_labels(self.TTL_SOURCE, self.TTL_SPINE)
        start = seconds_of(START)

        def statement(query):
            return asof(query, START) if form == "asof" else rank(query, DUCKDB, START)

        collected_rows = [
            (row[0], row[1], [(seconds_of(item["ts"]), item["amount"]) for item in row[2]])
            for row in self.rows(connection, statement(collect_root()))
        ]
        summed_rows = [row[:2] for row in self.rows(connection, statement(aggregate_root(3600)))]

        expected_collect = []
        expected_sums = []
        for entity, at, _ in self.TTL_SOURCE:
            if at < start:
                continue
            before = sorted(
                (
                    (when, amount)
                    for pk, when, amount in self.TTL_SOURCE
                    if pk == entity and when <= at
                ),
                reverse=True,
            )
            expected_collect.append((entity, at, before[:2]))
            # Both ends of the hour are in the window.
            window = [amount for when, amount in before if when >= at - 3600]
            expected_sums.append((sum(window), len(window)))
        assert ordered(collected_rows) == ordered(expected_collect)
        # The first row read keeps the event before the start.
        assert (1, 2000.0, [(2000.0, 2.0), (1000.0, 1.0)]) in collected_rows
        assert ordered(summed_rows) == ordered(expected_sums)
        assert (3.0, 2) in summed_rows

    @pytest.mark.parametrize("kind", ["LEFT", "INNER"])
    @pytest.mark.parametrize("form", ["asof", "rank"])
    def test_a_running_sum_and_the_latest_row_of_one_table(self, fs1, kind, form):
        source = [(1, 1000.0, 1.0), (1, 2000.0, 2.0), (2, 1000.0, 4.0)]
        spine = [
            (1, 1500.0, 0.0),
            (1, 1500.0, 0.0),  # the same label twice
            (1, 1500.0, 1.0),  # another label at the same time
            (1, 500.0, 0.0),  # before the first event
            (2, 1500.0, 1.0),
            (None, 1500.0, 1.0),
        ]
        connection = fs1.events_and_labels(source, spine)
        query = two_joins(kind)
        statement = asof(query) if form == "asof" else rank(query, DUCKDB)
        expected = []
        for entity, at, label in spine:
            amounts = [amount for pk, when, amount in source if pk == entity and when <= at]
            if amounts or kind == "LEFT":
                expected.append(
                    (
                        entity,
                        label,
                        sum(amounts) if amounts else None,
                        len(amounts),
                        amounts[-1] if amounts else None,
                    )
                )

        result = [(row[0], *row[2:]) for row in self.rows(connection, statement)]

        assert ordered(result) == ordered(expected)

    @pytest.mark.parametrize("kind", ["LEFT", "INNER"])
    @pytest.mark.parametrize("form", ["asof", "rank"])
    def test_a_key_of_two_columns(self, fs1, kind, form):
        happened = [
            (1, 1, 1000.0, 1.0),
            (1, 1, 2000.0, 2.0),
            (1, 1, 3000.0, 4.0),
            (1, 2, 1000.0, 8.0),
            (2, 1, 1000.0, 16.0),
        ]
        labelled = [
            (1, 1, 2500.0, 1.0),
            (1, 1, 2500.0, 1.0),  # the same label twice
            (1, 1, 3000.0, 2.0),  # at the time of an event
            (1, 2, 2500.0, 1.0),
            (2, 1, 500.0, 1.0),  # before the first event
            (2, 2, 2500.0, 1.0),  # a key without events
            (1, None, 2500.0, 1.0),
            (1, 1, 2500.0, 0.0),  # filtered out
        ]
        fs1.load(
            "fg2_1",
            [("pk", pa.int64()), ("k2", pa.int64()), ("ts", TIME), ("amount", pa.float64())],
            [
                {"pk": pk, "k2": k2, "ts": second(at), "amount": amount}
                for pk, k2, at, amount in happened
            ],
        )
        fs1.load(
            "labels2_1",
            [("a", pa.int64()), ("b", pa.int64()), ("ts", TIME), ("is_fraud", pa.float64())],
            [{"a": a, "b": b, "ts": second(at), "is_fraud": label} for a, b, at, label in labelled],
        )
        query = composite_keys(kind)
        statement = asof(query) if form == "asof" else rank(query, DUCKDB)
        expected = []
        for a, b, at, label in labelled:
            seen = sorted(
                (when, amount)
                for pk, k2, when, amount in happened
                if (pk, k2) == (a, b) and when <= at
            )
            if label > 0 and (seen or kind == "LEFT"):
                expected.append(
                    (
                        a,
                        b,
                        at,
                        label,
                        list(reversed(seen[-2:])),
                        sum(amount for _, amount in seen) if seen else None,
                        len(seen),
                    )
                )

        result = [
            (*row[:4], [(seconds_of(item["ts"]), item["amount"]) for item in row[4]], *row[5:])
            for row in self.rows(fs1.connection, statement)
        ]

        assert ordered(result) == ordered(expected)
