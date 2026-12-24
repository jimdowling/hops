# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""Point-in-time joins of plain tables: the ASOF form and the rank form.

`TestBackendAsof` holds the expected strings of TestConstructorControllerPit.java
and `TestBackendRank` those of TestPitJoinController.java, both in hopsworks-ee
under hopsworks-common/src/test/io/hops/hopsworks/common/featurestore (query/ and
featuregroup/pit/). The backend prints the ASOF statement with Spark's quoting
and turns the backticks into double quotes when it sends it; here the DuckDB
dialect prints the double quotes itself, so the strings are compared under
Spark's quoting and the DuckDB form is checked beside them.

The backend's trees select columns of two tables under one name. The trees are
built by hand for that, and the rank form is printed without its check on such
names.

`TestExecuted` runs both forms on DuckDB and compares them with rows computed
in plain Python.
"""

from dataclasses import replace
from datetime import date, datetime, timedelta

import duckdb
import pyarrow as pa
import pytest

from hops.errors import QueryError
from hops.resolve import resolve
from hops.sql import pit
from hops.sql.dialect import DUCKDB, SPARK
from hops.sql.model import BoolOp, Comparison
from hops.sql.naming import APPEND, PlainNaming, Relation
from hops.sql.offline import generate
from hops.sql.source import Context
from offline_cases import (
    HOPSWORKS,
    append_table,
    change,
    current_rows,
    join,
    mirror_table,
    node,
    ref,
    rows_of,
    table,
    tree,
)


def fg(name, key=("pk1",), **types):
    columns = {
        "pk1": "bigint",
        "pk2": "bigint",
        "pk3": "bigint",
        "ts": "datetime",
        "label": "int",
        "ft1": "int",
        "ft2": "varchar(10)",
        "ft3": "int",
        "d": "date",
        "score": "double",
    }
    columns.update(types)
    return table("fs", name, columns, list(key), event_time="ts")


FG0 = fg("fg0_1")
FG1 = fg("fg1_1")
FG2 = fg("fg2_1")
LEFT_COLUMNS = ("pk1", "pk2", "ts", "label")


def star(
    root=LEFT_COLUMNS,
    first=("pk1", "pk2", "ts", "ft1"),
    second=("pk1", "ts", "ft1"),
    *,
    tables=(FG0, FG1, FG2),
    root_filter=None,
    first_filter=None,
    second_filter=None,
    kind="INNER",
    second_prefix=None,
    **options,
):
    """The query most of the backend's tests build: fg0 joined to fg1 on
    (pk1, pk2) and to fg2 on pk1."""
    t0, t1, t2 = tables
    right = node(1, "fg1", t1, first, parent=0, filter=first_filter)
    right1 = node(2, "fg2", t2, second, parent=0, filter=second_filter, prefix=second_prefix)
    left = node(
        0,
        "fg0",
        t0,
        root,
        filter=root_filter,
        joins=[
            join(kind, right, (ref(0, t0, "pk1"), "pk1"), (ref(0, t0, "pk2"), "pk2")),
            join(kind, right1, (ref(0, t0, "pk1"), "pk1")),
        ],
    )
    return tree(left, point_in_time=True, **options)


def asof(query, dialect=SPARK):
    return pit.asof_statement(Context.of(query, dialect, HOPSWORKS))


def rank(query, dialect=SPARK, strict=False):
    ctx = Context.of(query, dialect, HOPSWORKS, extra_columns=pit.extra_columns(query))
    return pit.rank_statement(ctx, strict)


ASOF_FG1 = (
    "ASOF INNER JOIN `fs`.`fg1_1` `fg1` ON `fg0`.`pk1` = `fg1`.`pk1` AND `fg0`.`pk2` = `fg1`.`pk2` "
    "AND `fg0`.`ts` >= `fg1`.`ts`\n"
)
ASOF_FG2 = (
    "ASOF INNER JOIN `fs`.`fg2_1` `fg2` ON `fg0`.`pk1` = `fg2`.`pk1` AND `fg0`.`ts` >= `fg2`.`ts`"
)
FROM_FG0 = "FROM `fs`.`fg0_1` `fg0`\n"
SELECT_PREFIXED = (
    "SELECT `fg0`.`pk1` `pk1`, `fg0`.`pk2` `pk2`, `fg0`.`ts` `ts`, `fg0`.`label` `label`, "
    "`fg1`.`pk1` `pk1`, `fg1`.`pk2` `pk2`, `fg1`.`ts` `ts`, `fg1`.`ft1` `ft1`, "
    "`fg2`.`pk1` `R_pk1`, `fg2`.`ts` `R_ts`, `fg2`.`ft1` `R_ft1`\n"
)


class TestBackendAsof:
    def test_two_joins(self):
        # TestConstructorControllerPit.java:164-167
        query = star()

        assert asof(query) == (
            "SELECT `fg0`.`pk1` `pk1`, `fg0`.`pk2` `pk2`, `fg0`.`ts` `ts`, `fg0`.`label` `label`, "
            "`fg1`.`pk1` `pk1`, `fg1`.`pk2` `pk2`, `fg1`.`ts` `ts`, `fg1`.`ft1` `ft1`, "
            "`fg2`.`pk1` `pk1`, `fg2`.`ts` `ts`, `fg2`.`ft1` `ft1`\n"
            + FROM_FG0
            + ASOF_FG1
            + ASOF_FG2
        )
        # What the backend's statement is after its backticks are rewritten,
        # with the AS that DuckDbSqlDialect prints before an alias.
        assert asof(query, DUCKDB) == (
            'SELECT "fg0"."pk1" AS "pk1", "fg0"."pk2" AS "pk2", "fg0"."ts" AS "ts", '
            '"fg0"."label" AS "label", "fg1"."pk1" AS "pk1", "fg1"."pk2" AS "pk2", '
            '"fg1"."ts" AS "ts", "fg1"."ft1" AS "ft1", "fg2"."pk1" AS "pk1", "fg2"."ts" AS "ts", '
            '"fg2"."ft1" AS "ft1"\n'
            'FROM "fs"."fg0_1" AS "fg0"\n'
            'ASOF INNER JOIN "fs"."fg1_1" AS "fg1" ON "fg0"."pk1" = "fg1"."pk1" '
            'AND "fg0"."pk2" = "fg1"."pk2" AND "fg0"."ts" >= "fg1"."ts"\n'
            'ASOF INNER JOIN "fs"."fg2_1" AS "fg2" ON "fg0"."pk1" = "fg2"."pk1" '
            'AND "fg0"."ts" >= "fg2"."ts"'
        )

    def test_a_stored_view(self):
        # TestConstructorControllerPit.java:202-205
        query = star(first=["ft1"], second=["ft2"], convention="persisted")

        assert asof(query) == (
            "SELECT `fg0`.`pk1` `pk1`, `fg0`.`pk2` `pk2`, `fg0`.`ts` `ts`, `fg0`.`label` `label`, "
            "`fg1`.`ft1` `ft1`, `fg2`.`ft2` `ft2`\n" + FROM_FG0 + ASOF_FG1 + ASOF_FG2
        )

    def test_a_stored_view_lists_its_features_in_its_own_order(self):
        # TestConstructorControllerPit.java:391-394
        query = star(first=["ft1"], second=["ft2"])
        root, first, second = query.nodes
        features = [*((root, name) for name in LEFT_COLUMNS), (second, "ft2"), (first, "ft1")]

        assert asof(tree(query.root, features=features, point_in_time=True)) == (
            "SELECT `fg0`.`pk1` `pk1`, `fg0`.`pk2` `pk2`, `fg0`.`ts` `ts`, `fg0`.`label` `label`, "
            "`fg2`.`ft2` `ft2`, `fg1`.`ft1` `ft1`\n" + FROM_FG0 + ASOF_FG1 + ASOF_FG2
        )

    def test_the_filter_of_the_query_on_a_joined_table(self):
        # TestConstructorControllerPit.java:250-254
        query = star(
            first=["pk1", "pk2", "ts"],
            second_prefix="R_",
            root_filter=Comparison(ref(1, FG1, "ft1"), "EQUALS", 1),
        )

        assert asof(query) == (
            "SELECT `fg0`.`pk1` `pk1`, `fg0`.`pk2` `pk2`, `fg0`.`ts` `ts`, `fg0`.`label` `label`, "
            "`fg1`.`pk1` `pk1`, `fg1`.`pk2` `pk2`, `fg1`.`ts` `ts`, "
            "`fg2`.`pk1` `R_pk1`, `fg2`.`ts` `R_ts`, `fg2`.`ft1` `R_ft1`\n"
            + FROM_FG0
            + ASOF_FG1
            + ASOF_FG2
            + "\nWHERE `fg1`.`ft1` = 1"
        )

    def test_the_filter_of_a_joined_table_is_applied_before_the_join(self):
        # TestConstructorControllerPit.java:301-306
        query = star(second_prefix="R_", first_filter=Comparison(ref(1, FG1, "ft1"), "EQUALS", 1))

        assert asof(query) == (
            SELECT_PREFIXED + FROM_FG0 + "ASOF INNER JOIN (SELECT *\n"
            "FROM `fs`.`fg1_1` `fg1`\n"
            "WHERE `fg1`.`ft1` = 1) fg1 ON `fg0`.`pk1` = `fg1`.`pk1` AND `fg0`.`pk2` = `fg1`.`pk2` "
            "AND `fg0`.`ts` >= `fg1`.`ts`\n" + ASOF_FG2
        )
        assert (
            'ASOF INNER JOIN (SELECT *\nFROM "fs"."fg1_1" AS "fg1"\n'
            'WHERE "fg1"."ft1" = 1) AS fg1 ON "fg0"."pk1" = "fg1"."pk1"'
        ) in asof(query, DUCKDB)

    def test_the_filter_of_the_root(self):
        # TestConstructorControllerPit.java:351-355
        query = star(second_prefix="R_", root_filter=Comparison(ref(0, FG0, "label"), "EQUALS", 1))

        assert asof(query) == (
            SELECT_PREFIXED + FROM_FG0 + ASOF_FG1 + ASOF_FG2 + "\nWHERE `fg0`.`label` = 1"
        )

    def test_prefix_and_a_table_joined_under_two_aliases(self):
        # TestConstructorControllerPit.java:437-440
        query = star(second_prefix="R_", tables=(FG0, FG1, FG1))

        assert asof(query) == (
            SELECT_PREFIXED
            + FROM_FG0
            + ASOF_FG1
            + "ASOF INNER JOIN `fs`.`fg1_1` `fg2` ON `fg0`.`pk1` = `fg2`.`pk1` "
            "AND `fg0`.`ts` >= `fg2`.`ts`"
        )

    def test_keys_that_are_not_selected(self):
        # TestConstructorControllerPit.java:533-536
        assert asof(star(root=["label"])) == (
            "SELECT `fg0`.`label` `label`, `fg1`.`pk1` `pk1`, `fg1`.`pk2` `pk2`, `fg1`.`ts` `ts`, "
            "`fg1`.`ft1` `ft1`, `fg2`.`pk1` `pk1`, `fg2`.`ts` `ts`, `fg2`.`ft1` `ft1`\n"
            + FROM_FG0
            + ASOF_FG1
            + ASOF_FG2
        )
        # TestConstructorControllerPit.java:585-588
        assert asof(
            star(root=["label"], first=["ft1"], second=["ft2"], convention="persisted")
        ) == (
            "SELECT `fg0`.`label` `label`, `fg1`.`ft1` `ft1`, `fg2`.`ft2` `ft2`\n"
            + FROM_FG0
            + ASOF_FG1
            + ASOF_FG2
        )

    def left_joined(self, **options):
        """fg0 LEFT JOIN fg1 ON pk1, as the tests from line 594 on build it."""
        right = node(1, "fg1", FG1, ["pk1", "ts", "ft1"], parent=0, filter=options.get("first"))
        left = node(
            0,
            "fg0",
            FG0,
            ["pk1", "ts", "label"],
            filter=options.get("root"),
            joins=[join("LEFT", right, (ref(0, FG0, "pk1"), "pk1"))],
        )
        return tree(left, point_in_time=True)

    SELECT_LEFT = (
        "SELECT `fg0`.`pk1` `pk1`, `fg0`.`ts` `ts`, `fg0`.`label` `label`, "
        "`fg1`.`pk1` `pk1`, `fg1`.`ts` `ts`, `fg1`.`ft1` `ft1`"
    )

    def test_filters_on_both_joined_tables(self):
        # TestConstructorControllerPit.java:633-642
        right = node(
            1,
            "fg1",
            FG1,
            ["pk1", "ts", "ft1"],
            parent=0,
            filter=Comparison(ref(1, FG1, "ft1"), "EQUALS", 1),
        )
        right1 = node(
            2,
            "fg2",
            FG2,
            ["pk1", "ts", "ft2"],
            parent=0,
            filter=Comparison(ref(2, FG2, "ft2"), "EQUALS", "B"),
        )
        left = node(
            0,
            "fg0",
            FG0,
            ["pk1", "ts", "label"],
            joins=[
                join("LEFT", right, (ref(0, FG0, "pk1"), "pk1")),
                join("LEFT", right1, (ref(0, FG0, "pk1"), "pk1")),
            ],
        )

        assert asof(tree(left, point_in_time=True)) == (
            self.SELECT_LEFT + ", `fg2`.`pk1` `pk1`, `fg2`.`ts` `ts`, `fg2`.`ft2` `ft2`\n"
            "FROM `fs`.`fg0_1` `fg0`\n"
            "ASOF LEFT JOIN (SELECT *\n"
            "FROM `fs`.`fg1_1` `fg1`\n"
            "WHERE `fg1`.`ft1` = 1) fg1 ON `fg0`.`pk1` = `fg1`.`pk1` AND `fg0`.`ts` >= `fg1`.`ts`\n"
            "ASOF LEFT JOIN (SELECT *\n"
            "FROM `fs`.`fg2_1` `fg2`\n"
            "WHERE `fg2`.`ft2` = 'B') fg2 ON `fg0`.`pk1` = `fg2`.`pk1` AND `fg0`.`ts` >= `fg2`.`ts`"
        )

    def test_filter_of_the_query_and_of_a_joined_table(self):
        # TestConstructorControllerPit.java:674-680
        query = self.left_joined(
            root=Comparison(ref(0, FG0, "label"), "EQUALS", 1),
            first=Comparison(ref(1, FG1, "ft1"), "GREATER_THAN", 10),
        )

        assert asof(query) == (
            self.SELECT_LEFT + "\n"
            "FROM `fs`.`fg0_1` `fg0`\n"
            "ASOF LEFT JOIN (SELECT *\n"
            "FROM `fs`.`fg1_1` `fg1`\n"
            "WHERE `fg1`.`ft1` > 10) fg1 ON `fg0`.`pk1` = `fg1`.`pk1` AND `fg0`.`ts` >= `fg1`.`ts`\n"
            "WHERE `fg0`.`label` = 1"
        )

    def test_a_filter_with_and_and_or_keeps_its_grouping(self):
        # TestConstructorControllerPit.java:717-723
        ft1 = ref(1, FG1, "ft1")
        query = self.left_joined(
            first=BoolOp(
                "OR",
                BoolOp("AND", Comparison(ft1, "EQUALS", 1), Comparison(ft1, "LESS_THAN", 10)),
                Comparison(ft1, "GREATER_THAN", 100),
            )
        )

        assert asof(query) == (
            self.SELECT_LEFT + "\n"
            "FROM `fs`.`fg0_1` `fg0`\n"
            "ASOF LEFT JOIN (SELECT *\n"
            "FROM `fs`.`fg1_1` `fg1`\n"
            "WHERE `fg1`.`ft1` = 1 AND `fg1`.`ft1` < 10 OR `fg1`.`ft1` > 100) fg1 "
            "ON `fg0`.`pk1` = `fg1`.`pk1` AND `fg0`.`ts` >= `fg1`.`ts`"
        )

    def nested(self, second=("pk2", "ts", "ft2"), root_filter=None):
        """fg0 LEFT JOIN fg1 ON pk1, and under it fg1 LEFT JOIN fg2 ON pk2,
        with a filter on fg2."""
        right1 = node(
            2,
            "fg2",
            FG2,
            second,
            parent=1,
            filter=Comparison(ref(2, FG2, "ft2"), "EQUALS", "B"),
        )
        right = node(
            1,
            "fg1",
            FG1,
            ["pk1", "pk2", "ts", "ft1"],
            parent=0,
            joins=[join("LEFT", right1, (ref(1, FG1, "pk2"), "pk2"))],
        )
        left = node(
            0,
            "fg0",
            FG0,
            ["pk1", "ts", "label"],
            filter=root_filter,
            joins=[join("LEFT", right, (ref(0, FG0, "pk1"), "pk1"))],
        )
        return tree(left, point_in_time=True)

    NESTED = (
        "SELECT `fg0`.`pk1` `pk1`, `fg0`.`ts` `ts`, `fg0`.`label` `label`, "
        "`fg1`.`pk1` `pk1`, `fg1`.`pk2` `pk2`, `fg1`.`ts` `ts`, `fg1`.`ft1` `ft1`, "
        "`fg2`.`pk2` `pk2`, `fg2`.`ts` `ts`, `fg2`.`ft2` `ft2`\n"
        "FROM `fs`.`fg0_1` `fg0`\n"
        "ASOF LEFT JOIN `fs`.`fg1_1` `fg1` ON `fg0`.`pk1` = `fg1`.`pk1` AND `fg0`.`ts` >= `fg1`.`ts`\n"
        "ASOF LEFT JOIN (SELECT *\n"
        "FROM `fs`.`fg2_1` `fg2`\n"
        "WHERE `fg2`.`ft2` = 'B') fg2 ON `fg1`.`pk2` = `fg2`.`pk2` AND `fg0`.`ts` >= `fg2`.`ts`"
    )

    def test_a_nested_join_is_as_of_the_roots_event_time(self):
        # TestConstructorControllerPit.java:766-774
        assert asof(self.nested()) == self.NESTED

    def test_a_nested_join_with_a_filter_of_the_query_on_its_table(self):
        # TestConstructorControllerPit.java:853-861. The backend also lists
        # `fg2`.`ft3` `ft3` among the selected columns, because its rank form
        # needs the filtered column in a WITH query; hops selects the features
        # of the query and nothing else.
        query = self.nested(root_filter=Comparison(ref(2, FG2, "ft3"), "GREATER_THAN", 100))

        assert asof(query) == self.NESTED + "\nWHERE `fg2`.`ft3` > 100"

    def test_dates_and_numbers_in_both_filters(self):
        # TestConstructorControllerPit.java:1032-1037
        right = node(
            1,
            "fg1",
            FG1,
            ["pk1", "ts", "d", "score"],
            parent=0,
            filter=Comparison(ref(1, FG1, "d"), "GREATER_THAN_OR_EQUAL", date(2026, 5, 5)),
        )
        left = node(
            0,
            "fg0",
            FG0,
            ["pk1", "ts", "d"],
            filter=BoolOp(
                "AND",
                Comparison(ref(0, FG0, "d"), "GREATER_THAN_OR_EQUAL", date(2026, 5, 5)),
                Comparison(ref(1, FG1, "score"), "GREATER_THAN", 0.5),
            ),
            joins=[join("LEFT", right, (ref(0, FG0, "pk1"), "pk1"))],
        )

        assert asof(tree(left, point_in_time=True)) == (
            "SELECT `fg0`.`pk1` `pk1`, `fg0`.`ts` `ts`, `fg0`.`d` `d`, `fg1`.`pk1` `pk1`, "
            "`fg1`.`ts` `ts`, `fg1`.`d` `d`, `fg1`.`score` `score`\n"
            "FROM `fs`.`fg0_1` `fg0`\n"
            "ASOF LEFT JOIN (SELECT *\n"
            "FROM `fs`.`fg1_1` `fg1`\n"
            "WHERE `fg1`.`d` >= DATE '2026-05-05') fg1 ON `fg0`.`pk1` = `fg1`.`pk1` "
            "AND `fg0`.`ts` >= `fg1`.`ts`\n"
            "WHERE `fg0`.`d` >= DATE '2026-05-05' AND `fg1`.`score` > 0.5"
        )


RANK_FG1 = "RANK() OVER (PARTITION BY `fg0`.`pk1`, `fg0`.`pk2`, `fg0`.`ts` ORDER BY `fg1`.`ts` DESC) pit_rank_hopsworks\n"
JOIN_FG1 = (
    "INNER JOIN `fs`.`fg1_1` `fg1` ON `fg0`.`pk1` = `fg1`.`pk1` AND `fg0`.`pk2` = `fg1`.`pk2` "
    "AND `fg0`.`ts` >= `fg1`.`ts`"
)
NEWEST = "WHERE `pit_rank_hopsworks` = 1"
FIRST_QUERY = (
    "WITH right_fg0 AS (SELECT *\n"
    "FROM (SELECT `fg0`.`pk1` `pk1`, `fg0`.`pk2` `pk2`, `fg0`.`ts` `ts`, `fg0`.`label` `label`, "
    "`fg0`.`pk1` `join_pk_pk1`, `fg0`.`ts` `join_evt_ts`, "
    "`fg1`.`pk1` `pk1`, `fg1`.`pk2` `pk2`, `fg1`.`ts` `ts`, `fg1`.`ft1` `ft1`, "
    + RANK_FG1
    + FROM_FG0
    + JOIN_FG1
    + ") NA\n"
    + NEWEST
    + "), "
)


def second_query(columns, spine_filter=""):
    return (
        "right_fg1 AS (SELECT *\n"
        f"FROM (SELECT {columns}, "
        "RANK() OVER (PARTITION BY `fg0`.`pk1`, `fg0`.`ts` ORDER BY `fg2`.`ts` DESC) pit_rank_hopsworks\n"
        "FROM (SELECT DISTINCT `fg0`.`pk1`, `fg0`.`ts`\n"
        f"FROM `fs`.`fg0_1` `fg0`{spine_filter}) `fg0`\n"
        "INNER JOIN `fs`.`fg2_1` `fg2` ON `fg0`.`pk1` = `fg2`.`pk1` AND `fg0`.`ts` >= `fg2`.`ts`) NA\n"
        + NEWEST
        + ") "
    )


HELPERS = "`fg0`.`pk1` `join_pk_pk1`, `fg0`.`ts` `join_evt_ts`"
SECOND_PLAIN = second_query(HELPERS + ", `fg2`.`pk1` `pk1`, `fg2`.`ts` `ts`, `fg2`.`ft1` `ft1`")
SECOND_PREFIXED = second_query(
    HELPERS + ", `fg2`.`pk1` `R_pk1`, `fg2`.`ts` `R_ts`, `fg2`.`ft1` `R_ft1`"
)
BODY_JOIN = (
    "FROM right_fg0\n"
    "INNER JOIN right_fg1 ON `right_fg0`.`join_pk_pk1` = `right_fg1`.`join_pk_pk1` "
    "AND `right_fg0`.`join_evt_ts` = `right_fg1`.`join_evt_ts`"
)
BODY_PREFIXED = (
    "(SELECT `right_fg0`.`pk1` `pk1`, `right_fg0`.`pk2` `pk2`, `right_fg0`.`ts` `ts`, "
    "`right_fg0`.`label` `label`, `right_fg0`.`pk1` `pk1`, `right_fg0`.`pk2` `pk2`, "
    "`right_fg0`.`ts` `ts`, `right_fg0`.`ft1` `ft1`, `right_fg1`.`R_pk1` `R_pk1`, "
    "`right_fg1`.`R_ts` `R_ts`, `right_fg1`.`R_ft1` `R_ft1`\n" + BODY_JOIN
)


class TestBackendRank:
    def test_two_joins(self):
        # TestPitJoinController.java:623-637, whose fg1 is an external feature
        # group that the client registers under its alias: the backend prints
        # INNER JOIN `fg1` ON where a table of hops is read by its name.
        assert rank(star()) == (
            FIRST_QUERY
            + SECOND_PLAIN
            + "(SELECT `right_fg0`.`pk1` `pk1`, `right_fg0`.`pk2` `pk2`, `right_fg0`.`ts` `ts`, "
            "`right_fg0`.`label` `label`, `right_fg0`.`pk1` `pk1`, `right_fg0`.`pk2` `pk2`, "
            "`right_fg0`.`ts` `ts`, `right_fg0`.`ft1` `ft1`, `right_fg1`.`pk1` `pk1`, "
            "`right_fg1`.`ts` `ts`, `right_fg1`.`ft1` `ft1`\n" + BODY_JOIN + ")"
        )

    def test_a_filter_on_several_tables_applies_to_the_joined_rows(self):
        # TestPitJoinController.java:756-772. The columns the filter reads are
        # added to the WITH queries.
        strings = {"label": "varchar(10)", "ft1": "varchar(10)"}
        t0, t1, t2 = fg("fg0_1", **strings), fg("fg1_1", **strings), fg("fg2_1", **strings)
        query = star(
            root=["pk1", "pk2", "ts"],
            first=["pk1", "pk2", "ts"],
            second=["pk1", "ts"],
            tables=(t0, t1, t2),
            root_filter=BoolOp(
                "AND",
                Comparison(ref(0, t0, "label"), "EQUALS", "label"),
                BoolOp(
                    "AND",
                    Comparison(ref(1, t1, "ft1"), "EQUALS", "test0"),
                    Comparison(ref(2, t2, "ft1"), "EQUALS", "test1"),
                ),
            ),
        )

        assert rank(query) == (
            FIRST_QUERY
            + SECOND_PLAIN
            + "(SELECT `right_fg0`.`pk1` `pk1`, `right_fg0`.`pk2` `pk2`, `right_fg0`.`ts` `ts`, "
            "`right_fg0`.`pk1` `pk1`, `right_fg0`.`pk2` `pk2`, `right_fg0`.`ts` `ts`, "
            "`right_fg1`.`pk1` `pk1`, `right_fg1`.`ts` `ts`\n" + BODY_JOIN + "\n"
            "WHERE `right_fg0`.`label` = 'label' AND (`right_fg0`.`ft1` = 'test0' "
            "AND `right_fg1`.`ft1` = 'test1'))"
        )

    STORED_FIRST = (
        "WITH right_fg0 AS (SELECT *\n"
        "FROM (SELECT `fg0`.`pk1` `pk1`, `fg0`.`pk2` `pk2`, `fg0`.`ts` `ts`, `fg0`.`label` `label`, "
        "`fg1`.`ft1` `ft1`, `fg0`.`pk1` `join_pk_pk1`, `fg0`.`ts` `join_evt_ts`, "
        + RANK_FG1
        + FROM_FG0
        + JOIN_FG1
        + ") NA\n"
        + NEWEST
        + "), "
    )
    STORED_SECOND = second_query("`fg2`.`ft2` `ft2`, " + HELPERS)

    def test_a_stored_view(self):
        # TestPitJoinController.java:867-884: the features of both tables
        # before the columns the WITH queries are joined on.
        query = star(first=["ft1"], second=["ft2"], convention="persisted")

        assert rank(query) == (
            self.STORED_FIRST
            + self.STORED_SECOND
            + "(SELECT `right_fg0`.`pk1` `pk1`, `right_fg0`.`pk2` `pk2`, `right_fg0`.`ts` `ts`, "
            "`right_fg0`.`label` `label`, `right_fg0`.`ft1` `ft1`, `right_fg1`.`ft2` `ft2`\n"
            + BODY_JOIN
            + ")"
        )

    def test_a_stored_view_lists_its_features_in_its_own_order(self):
        # TestPitJoinController.java:977-993
        query = star(first=["ft1"], second=["ft2"])
        root, first, second = query.nodes
        features = [*((root, name) for name in LEFT_COLUMNS), (second, "ft2"), (first, "ft1")]
        stored = tree(query.root, features=features, point_in_time=True, convention="persisted")

        assert rank(stored) == (
            self.STORED_FIRST
            + self.STORED_SECOND
            + "(SELECT `right_fg0`.`pk1` `pk1`, `right_fg0`.`pk2` `pk2`, `right_fg0`.`ts` `ts`, "
            "`right_fg0`.`label` `label`, `right_fg1`.`ft2` `ft2`, `right_fg0`.`ft1` `ft1`\n"
            + BODY_JOIN
            + ")"
        )

    def test_a_stored_view_without_the_join_keys(self):
        # TestPitJoinController.java:1726-1741
        query = star(root=["label"], first=["ft1"], second=["ft2"], convention="persisted")

        assert rank(query) == (
            "WITH right_fg0 AS (SELECT *\n"
            "FROM (SELECT `fg0`.`label` `label`, `fg1`.`ft1` `ft1`, "
            "`fg0`.`pk1` `join_pk_pk1`, `fg0`.`ts` `join_evt_ts`, "
            + RANK_FG1
            + FROM_FG0
            + JOIN_FG1
            + ") NA\n"
            + NEWEST
            + "), "
            + self.STORED_SECOND
            + "(SELECT `right_fg0`.`label` `label`, `right_fg0`.`ft1` `ft1`, `right_fg1`.`ft2` `ft2`\n"
            + BODY_JOIN
            + ")"
        )

    def test_prefix(self):
        # TestPitJoinController.java:1034-1050
        assert rank(star(second_prefix="R_")) == (
            FIRST_QUERY + SECOND_PREFIXED + BODY_PREFIXED + ")"
        )

    def test_the_filter_of_the_query_on_a_selected_column_of_a_joined_table(self):
        # TestPitJoinController.java:1160-1177
        query = star(second_prefix="R_", root_filter=Comparison(ref(1, FG1, "ft1"), "EQUALS", 1))

        assert rank(query) == (
            FIRST_QUERY + SECOND_PREFIXED + BODY_PREFIXED + "\nWHERE `right_fg0`.`ft1` = 1)"
        )

    def test_the_filter_of_the_query_on_a_column_that_is_not_selected(self):
        # TestPitJoinController.java:1221-1238
        query = star(
            first=["pk1", "pk2", "ts"],
            second_prefix="R_",
            root_filter=Comparison(ref(1, FG1, "ft1"), "EQUALS", 1),
        )

        assert rank(query) == (
            FIRST_QUERY
            + SECOND_PREFIXED
            + "(SELECT `right_fg0`.`pk1` `pk1`, `right_fg0`.`pk2` `pk2`, `right_fg0`.`ts` `ts`, "
            "`right_fg0`.`label` `label`, `right_fg0`.`pk1` `pk1`, `right_fg0`.`pk2` `pk2`, "
            "`right_fg0`.`ts` `ts`, `right_fg1`.`R_pk1` `R_pk1`, `right_fg1`.`R_ts` `R_ts`, "
            "`right_fg1`.`R_ft1` `R_ft1`\n" + BODY_JOIN + "\nWHERE `right_fg0`.`ft1` = 1)"
        )

    def test_the_filter_of_a_joined_table_is_applied_before_the_ranking(self):
        # TestPitJoinController.java:1283-1302
        query = star(second_prefix="R_", first_filter=Comparison(ref(1, FG1, "ft1"), "EQUALS", 1))

        assert rank(query) == (
            FIRST_QUERY.replace(
                JOIN_FG1,
                "INNER JOIN (SELECT *\n"
                "FROM `fs`.`fg1_1` `fg1`\n"
                "WHERE `fg1`.`ft1` = 1) fg1 ON `fg0`.`pk1` = `fg1`.`pk1` AND `fg0`.`pk2` = `fg1`.`pk2` "
                "AND `fg0`.`ts` >= `fg1`.`ts`",
            )
            + SECOND_PREFIXED
            + BODY_PREFIXED
            + ")"
        )

    def test_a_filter_on_the_root_alone_selects_the_rows_to_join(self):
        # TestPitJoinController.java:1347-1365
        query = star(second_prefix="R_", root_filter=Comparison(ref(0, FG0, "label"), "EQUALS", 1))
        spine_filter = "\nWHERE `fg0`.`label` = 1"

        assert rank(query) == (
            FIRST_QUERY.replace(JOIN_FG1, JOIN_FG1 + spine_filter)
            + second_query(
                HELPERS + ", `fg2`.`pk1` `R_pk1`, `fg2`.`ts` `R_ts`, `fg2`.`ft1` `R_ft1`",
                spine_filter,
            )
            + BODY_PREFIXED
            + ")"
        )

    def test_event_times_that_are_not_selected(self):
        # TestPitJoinController.java:1406-1423
        query = star(
            root=["pk1", "pk2", "label"],
            first=["pk1", "pk2", "ft1"],
            second=["pk1", "ft1"],
            second_prefix="R_",
            root_filter=Comparison(ref(0, FG0, "label"), "EQUALS", 1),
        )
        spine_filter = "\nWHERE `fg0`.`label` = 1"

        assert rank(query) == (
            "WITH right_fg0 AS (SELECT *\n"
            "FROM (SELECT `fg0`.`pk1` `pk1`, `fg0`.`pk2` `pk2`, `fg0`.`label` `label`, "
            "`fg0`.`pk1` `join_pk_pk1`, `fg0`.`ts` `join_evt_ts`, `fg1`.`pk1` `pk1`, "
            "`fg1`.`pk2` `pk2`, `fg1`.`ft1` `ft1`, "
            + RANK_FG1
            + FROM_FG0
            + JOIN_FG1
            + spine_filter
            + ") NA\n"
            + NEWEST
            + "), "
            + second_query(HELPERS + ", `fg2`.`pk1` `R_pk1`, `fg2`.`ft1` `R_ft1`", spine_filter)
            + "(SELECT `right_fg0`.`pk1` `pk1`, `right_fg0`.`pk2` `pk2`, `right_fg0`.`label` `label`, "
            "`right_fg0`.`pk1` `pk1`, `right_fg0`.`pk2` `pk2`, `right_fg0`.`ft1` `ft1`, "
            "`right_fg1`.`R_pk1` `R_pk1`, `right_fg1`.`R_ft1` `R_ft1`\n" + BODY_JOIN + ")"
        )

    def test_keys_that_are_not_selected(self):
        # TestPitJoinController.java:1588-1604
        assert rank(star(root=["label"])) == (
            FIRST_QUERY.replace(
                "`fg0`.`pk1` `pk1`, `fg0`.`pk2` `pk2`, `fg0`.`ts` `ts`, `fg0`.`label` `label`",
                "`fg0`.`label` `label`",
            )
            + SECOND_PLAIN
            + "(SELECT `right_fg0`.`label` `label`, `right_fg0`.`pk1` `pk1`, `right_fg0`.`pk2` `pk2`, "
            "`right_fg0`.`ts` `ts`, `right_fg0`.`ft1` `ft1`, `right_fg1`.`pk1` `pk1`, "
            "`right_fg1`.`ts` `ts`, `right_fg1`.`ft1` `ft1`\n" + BODY_JOIN + ")"
        )

    def test_for_duckdb_the_names_the_backend_leaves_bare_stay_bare(self):
        # The form of tests/fixtures/backend/offline/pit_two_joins_inner_duckdb.sql.
        statement = rank(star(second_prefix="R_"), DUCKDB)

        assert statement.startswith(
            'WITH right_fg0 AS (SELECT *\nFROM (SELECT "fg0"."pk1" AS "pk1"'
        )
        assert (
            'RANK() OVER (PARTITION BY "fg0"."pk1", "fg0"."ts" ORDER BY "fg2"."ts" DESC) '
            "AS pit_rank_hopsworks\n"
            'FROM (SELECT DISTINCT "fg0"."pk1", "fg0"."ts"\n'
            'FROM "fs"."fg0_1" AS "fg0") AS "fg0"\n'
            'INNER JOIN "fs"."fg2_1" AS "fg2" ON "fg0"."pk1" = "fg2"."pk1" '
            'AND "fg0"."ts" >= "fg2"."ts") AS NA\n'
            'WHERE "pit_rank_hopsworks" = 1) (SELECT "right_fg0"."pk1" AS "pk1"'
        ) in statement
        assert statement.endswith(
            "FROM right_fg0\n"
            'INNER JOIN right_fg1 ON "right_fg0"."join_pk_pk1" = "right_fg1"."join_pk_pk1" '
            'AND "right_fg0"."join_evt_ts" = "right_fg1"."join_evt_ts")'
        )

    def snowflake(self):
        """fg0 (key pk1) LEFT JOIN fg1 ON pk2, and under it LEFT JOIN fg2 ON pk3."""
        right1 = node(2, "fg2", FG2, ["ft3"], parent=1)
        right = node(
            1,
            "fg1",
            FG1,
            ["ft2"],
            parent=0,
            joins=[join("LEFT", right1, (ref(1, FG1, "pk3"), "pk3"))],
        )
        left = node(
            0, "fg0", FG0, ["label"], joins=[join("LEFT", right, (ref(0, FG0, "pk2"), "pk2"))]
        )
        return tree(left, point_in_time=True)

    def test_nested_joins_are_a_chain_of_queries(self):
        # TestPitJoinController.java:1788-1797
        assert rank(self.snowflake()) == (
            "WITH nested_fg0_0 AS (SELECT *\n"
            "FROM (SELECT `fg0`.`label` `label`, `fg0`.`pk1` `join_pk_pk1`, `fg0`.`pk2` `pk2`, "
            "`fg1`.`pk3` `pk3`, `fg0`.`ts` `join_evt_ts`, `fg1`.`ft2` `ft2`, "
            "RANK() OVER (PARTITION BY `fg0`.`pk2`, `fg0`.`ts` ORDER BY `fg1`.`ts` DESC) "
            "pit_rank_hopsworks\n"
            "FROM `fs`.`fg0_1` `fg0`\n"
            "LEFT JOIN `fs`.`fg1_1` `fg1` ON `fg0`.`pk2` = `fg1`.`pk2` AND `fg0`.`ts` >= `fg1`.`ts`) NA\n"
            "WHERE `pit_rank_hopsworks` = 1), right_fg0 AS (SELECT *\n"
            "FROM (SELECT `nested_fg0_0`.`ft2` `ft2`, `nested_fg0_0`.`join_evt_ts` `join_evt_ts`, "
            "`nested_fg0_0`.`join_pk_pk1` `join_pk_pk1`, `nested_fg0_0`.`label` `label`, "
            "`nested_fg0_0`.`pk2` `pk2`, `nested_fg0_0`.`pk3` `pk3`, `fg2`.`ft3` `ft3`, "
            "RANK() OVER (PARTITION BY `nested_fg0_0`.`pk3`, `nested_fg0_0`.`join_evt_ts` "
            "ORDER BY `fg2`.`ts` DESC) pit_rank_hopsworks\n"
            "FROM `nested_fg0_0`\n"
            "LEFT JOIN `fs`.`fg2_1` `fg2` ON `nested_fg0_0`.`pk3` = `fg2`.`pk3` "
            "AND `nested_fg0_0`.`join_evt_ts` >= `fg2`.`ts`) NA\n"
            "WHERE `pit_rank_hopsworks` = 1) (SELECT `right_fg0`.`label` `label`, "
            "`right_fg0`.`ft2` `ft2`, `right_fg0`.`ft3` `ft3`\n"
            "FROM right_fg0)"
        )

    NESTED_FIRST = (
        "WITH nested_fg0_0 AS (SELECT *\n"
        "FROM (SELECT `fg0`.`label` `label`, `fg0`.`pk1` `join_pk_pk1`, `fg0`.`pk1` `pk1`, "
        "`fg1`.`pk2` `pk2`, `fg0`.`ts` `join_evt_ts`, `fg0`.`ts` `ts`, `fg1`.`ft1` `ft1`, "
        "RANK() OVER (PARTITION BY `fg0`.`pk1`, `fg0`.`ts` ORDER BY `fg1`.`ts` DESC) "
        "pit_rank_hopsworks\n"
        "FROM `fs`.`fg0_1` `fg0`\n"
        "LEFT JOIN `fs`.`fg1_1` `fg1` ON `fg0`.`pk1` = `fg1`.`pk1` AND `fg0`.`ts` >= `fg1`.`ts`) NA\n"
        "WHERE `pit_rank_hopsworks` = 1), right_fg0 AS (SELECT *\n"
        "FROM (SELECT `nested_fg0_0`.`ft1` `ft1`, `nested_fg0_0`.`join_evt_ts` `join_evt_ts`, "
        "`nested_fg0_0`.`join_pk_pk1` `join_pk_pk1`, `nested_fg0_0`.`label` `label`, "
        "`nested_fg0_0`.`pk1` `pk1`, `nested_fg0_0`.`pk2` `pk2`, `nested_fg0_0`.`ts` `ts`, "
    )
    NESTED_SECOND = (
        "RANK() OVER (PARTITION BY `nested_fg0_0`.`pk2`, `nested_fg0_0`.`join_evt_ts` "
        "ORDER BY `fg2`.`ts` DESC) pit_rank_hopsworks\n"
        "FROM `nested_fg0_0`\n"
        "LEFT JOIN (SELECT *\n"
        "FROM `fs`.`fg2_1` `fg2`\n"
        "WHERE `fg2`.`ft2` = 'B') fg2 ON `nested_fg0_0`.`pk2` = `fg2`.`pk2` "
        "AND `nested_fg0_0`.`join_evt_ts` >= `fg2`.`ts`) NA\n"
        "WHERE `pit_rank_hopsworks` = 1) "
    )
    NESTED_BODY = (
        "(SELECT `right_fg0`.`pk1` `pk1`, `right_fg0`.`ts` `ts`, `right_fg0`.`label` `label`, "
        "`right_fg0`.`pk1` `pk1`, `right_fg0`.`pk2` `pk2`, `right_fg0`.`ts` `ts`, "
        "`right_fg0`.`ft1` `ft1`, `right_fg0`.`pk2` `pk2`, `right_fg0`.`ts` `ts`, "
        "`right_fg0`.`ft2` `ft2`"
    )

    def test_a_nested_join_with_a_filter_on_its_table(self):
        # TestPitJoinController.java:2154-2168. Of two columns of one name the
        # backend carries the first through the chain.
        query = TestBackendAsof().nested()

        assert rank(query) == (
            self.NESTED_FIRST
            + "`fg2`.`ft2` `ft2`, "
            + self.NESTED_SECOND
            + self.NESTED_BODY
            + "\nFROM right_fg0)"
        )

    def test_a_nested_join_with_filters_of_the_table_and_of_the_query(self):
        # TestPitJoinController.java:2095-2109
        query = TestBackendAsof().nested(
            second=["pk2", "ts", "ft2", "ft3"],
            root_filter=Comparison(ref(2, FG2, "ft3"), "GREATER_THAN", 100),
        )

        assert rank(query) == (
            self.NESTED_FIRST
            + "`fg2`.`ft2` `ft2`, `fg2`.`ft3` `ft3`, "
            + self.NESTED_SECOND
            + self.NESTED_BODY
            + ", `right_fg0`.`ft3` `ft3`\nFROM right_fg0\nWHERE `right_fg0`.`ft3` > 100)"
        )

    def test_two_columns_of_one_name_in_a_query_are_refused(self):
        with pytest.raises(QueryError, match="would name both `fg0`.`pk1` and `fg1`.`pk1` 'pk1'"):
            rank(star(), strict=True)
        with pytest.raises(QueryError, match="would name both"):
            rank(TestBackendAsof().nested(), strict=True)
        assert rank(self.snowflake(), strict=True) == rank(self.snowflake())


BASE = datetime(2026, 1, 1)


def hour(n):
    return BASE + timedelta(hours=n)


cases = table(
    "shop",
    "chargebacks",
    {"case_id": "bigint", "user_id": "bigint", "ts": "datetime(6)", "is_fraud": "boolean"},
    ["case_id"],
    event_time="ts",
)
profiles = table(
    "shop",
    "profiles",
    {"user_id": "bigint", "updated": "datetime(6)", "tier": "int", "region_id": "int"},
    ["user_id", "updated"],
    event_time="updated",
)
devices = table(
    "shop",
    "devices",
    {"user_id": "bigint", "seen": "datetime(6)", "device": "varchar(8)"},
    ["user_id", "seen"],
    event_time="seen",
)
regions = table(
    "shop",
    "regions",
    {"region_id": "int", "valid_from": "datetime(6)", "name": "varchar(16)"},
    ["region_id", "valid_from"],
    event_time="valid_from",
)


def case(op, gci, seq, case_id, user_id, at, is_fraud=0):
    return change(op, gci, seq, case_id=case_id, user_id=user_id, ts=hour(at), is_fraud=is_fraud)


def profile(op, gci, seq, user_id, at, tier, region_id):
    return change(op, gci, seq, user_id=user_id, updated=hour(at), tier=tier, region_id=region_id)


CASE_CHANGES = [
    case("I", 10, 0, 1, 1, 5),  # before the first profile of user 1
    case("I", 10, 1, 2, 1, 10),  # exactly at a profile
    case("I", 10, 2, 3, 1, 22),
    case("U", 12, 0, 3, 1, 22, is_fraud=1),
    case("I", 10, 3, 4, 1, 26),  # after a profile that was deleted
    case("I", 10, 4, 5, 1, 35),
    case("I", 10, 5, 6, 1, 35),  # a second case of the user at the same time
    case("I", 10, 6, 7, 2, 20, is_fraud=1),
    case("I", 10, 7, 8, 3, 12),  # the user's only profile is later
    case("I", 10, 8, 9, 9, 12),  # a user without profiles
    case("I", 10, 9, 10, 1, 30),
    case("D", 13, 0, 10, 1, 30),
]
PROFILE_CHANGES = [
    profile("I", 10, 0, 1, 10, 1, 1),
    profile("I", 10, 1, 1, 20, 2, 2),
    # The row of hour 20 corrected later: two changes with one event time.
    profile("U", 14, 0, 1, 20, 22, 2),
    profile("I", 10, 2, 1, 25, 9, 1),
    profile("D", 11, 0, 1, 25, 9, 1),
    profile("I", 10, 3, 1, 30, 3, 1),
    profile("R", 15, 0, 2, 15, 5, 7),
    profile("I", 10, 4, 3, 40, 4, 1),
]
DEVICE_ROWS = [
    {"user_id": 1, "seen": hour(1), "device": "a"},
    {"user_id": 1, "seen": hour(21), "device": "b"},
    {"user_id": 2, "seen": hour(30), "device": "c"},
    {"user_id": 3, "seen": hour(12), "device": "d"},
]
REGION_ROWS = [
    {"region_id": 1, "valid_from": hour(0), "name": "north"},
    {"region_id": 1, "valid_from": hour(28), "name": "north2"},
    {"region_id": 2, "valid_from": hour(21), "name": "south"},
]
CASES = current_rows(CASE_CHANGES, ["case_id"])
PROFILES = current_rows(PROFILE_CHANGES, ["user_id", "updated"])
LAKE = PlainNaming(
    {
        ("shop", "chargebacks"): Relation(("chargebacks",), APPEND),
        ("shop", "profiles"): Relation(("profiles",), APPEND),
        ("shop", "devices"): ("devices",),
        ("shop", "regions"): ("regions",),
    }
)
RANK_FORM = replace(DUCKDB, asof_join=False)
# The statement Spark is given in everything but the quotes and the AS.
SPARK_SHAPED = replace(DUCKDB, asof_join=False, qualify=False)
FORMS = pytest.mark.parametrize(
    "dialect", [DUCKDB, RANK_FORM, SPARK_SHAPED], ids=["asof", "rank", "rank-subquery-source"]
)


def newest(rows, key_name, key, time_name, at, keep=lambda row: True):
    """The row of `key` that is newest at `at`, None when there is none."""
    known = [row for row in rows if row[key_name] == key and row[time_name] <= at and keep(row)]
    return max(known, key=lambda row: row[time_name], default=None)


def value(row, name):
    return None if row is None else row[name]


@pytest.fixture(scope="module")
def con():
    connection = duckdb.connect()
    connection.execute("SET TimeZone = 'UTC'")
    time = pa.timestamp("us")
    connection.register(
        "chargebacks",
        append_table(
            {"case_id": pa.int64(), "user_id": pa.int64(), "ts": time, "is_fraud": pa.int32()},
            CASE_CHANGES,
        ),
    )
    connection.register(
        "profiles",
        append_table(
            {"user_id": pa.int64(), "updated": time, "tier": pa.int32(), "region_id": pa.int32()},
            PROFILE_CHANGES,
        ),
    )
    connection.register(
        "devices",
        mirror_table({"user_id": pa.int64(), "seen": time, "device": pa.string()}, DEVICE_ROWS),
    )
    connection.register(
        "regions",
        mirror_table(
            {"region_id": pa.int32(), "valid_from": time, "name": pa.string()}, REGION_ROWS
        ),
    )
    yield connection
    connection.close()


def run(con, query, dialect, **options):
    return rows_of(con.sql(generate(resolve(query), dialect, LAKE, **options)).to_arrow_table())


def expect(rows):
    return sorted(rows, key=lambda row: tuple((item is None, str(item)) for item in row))


class TestExecuted:
    def test_the_rows_of_the_test(self):
        assert sorted(row["case_id"] for row in CASES) == [1, 2, 3, 4, 5, 6, 7, 8, 9]
        assert sorted((row["user_id"], row["updated"], row["tier"]) for row in PROFILES) == [
            (1, hour(10), 1),
            (1, hour(20), 22),
            (1, hour(30), 3),
            (2, hour(15), 5),
            (3, hour(40), 4),
        ]

    @FORMS
    def test_each_row_gets_the_row_that_was_newest_at_its_time(self, con, dialect):
        query = cases.select(["case_id", "is_fraud"]).join(
            profiles.select(["tier"]), on=["user_id"]
        )
        expected = expect(
            (
                row["case_id"],
                row["is_fraud"],
                value(newest(PROFILES, "user_id", row["user_id"], "updated", row["ts"]), "tier"),
            )
            for row in CASES
        )

        assert run(con, query, dialect) == expected
        assert {case_id: tier for case_id, _, tier in expected} == {
            1: None,
            2: 1,
            3: 22,
            4: 22,
            5: 3,
            6: 3,
            7: 5,
            8: None,
            9: None,
        }

    @FORMS
    def test_an_inner_join_drops_the_rows_without_history(self, con, dialect):
        query = cases.select(["case_id"]).join(
            profiles.select(["tier"]), on=["user_id"], join_type="inner"
        )

        assert run(con, query, dialect) == [(2, 1), (3, 22), (4, 22), (5, 3), (6, 3), (7, 5)]

    @FORMS
    def test_two_joined_tables(self, con, dialect):
        query = (
            cases.select(["case_id"])
            .join(profiles.select(["tier"]), on=["user_id"])
            .join(devices.select(["device"]), on=["user_id"], prefix="last_")
        )
        expected = expect(
            (
                row["case_id"],
                value(newest(PROFILES, "user_id", row["user_id"], "updated", row["ts"]), "tier"),
                value(newest(DEVICE_ROWS, "user_id", row["user_id"], "seen", row["ts"]), "device"),
            )
            for row in CASES
        )

        assert run(con, query, dialect) == expected
        assert (8, None, "d") in expected and (7, 5, None) in expected and (3, 22, "b") in expected

    def region_of(self, row, keep=lambda profile_row: True):
        match = newest(PROFILES, "user_id", row["user_id"], "updated", row["ts"], keep)
        region = None
        if match is not None:
            region = newest(REGION_ROWS, "region_id", match["region_id"], "valid_from", row["ts"])
        return match, region

    @FORMS
    def test_a_nested_join_is_as_of_the_time_of_the_root_row(self, con, dialect):
        query = cases.select(["case_id"]).join(
            profiles.select(["tier"]).join(regions.select(["name"]), on=["region_id"]),
            on=["user_id"],
        )
        expected = expect(
            (row["case_id"], value(match, "tier"), value(region, "name"))
            for row in CASES
            for match, region in [self.region_of(row)]
        )

        assert run(con, query, dialect) == expected
        # Region 2 became valid at hour 21, after the profile of hour 20 and
        # before the case of hour 22; region 1 was renamed at hour 28.
        assert (3, 22, "south") in expected and (5, 3, "north2") in expected
        assert (2, 1, "north") in expected and (7, 5, None) in expected

    @FORMS
    def test_a_nested_join_beside_a_plain_one(self, con, dialect):
        query = (
            cases.select(["case_id"])
            .join(devices.select(["device"]), on=["user_id"])
            .join(
                profiles.select(["tier"]).join(
                    regions.select(["name"]), on=["region_id"], join_type="inner"
                ),
                on=["user_id"],
            )
        )
        expected = []
        for row in CASES:
            match, region = self.region_of(row)
            # The inner join under the left join drops the row, as in a
            # statement without point-in-time joins.
            if region is None:
                continue
            device = newest(DEVICE_ROWS, "user_id", row["user_id"], "seen", row["ts"])
            expected.append(
                (row["case_id"], value(device, "device"), match["tier"], region["name"])
            )

        assert run(con, query, dialect) == expect(expected)
        assert [row[0] for row in expect(expected)] == [2, 3, 4, 5, 6]

    @FORMS
    def test_a_filter_on_the_root(self, con, dialect):
        query = (
            cases.select(["case_id"])
            .filter((cases.is_fraud == True) | (cases.user_id == 9))
            .join(profiles.select(["tier"]), on=["user_id"])
            .join(devices.select(["device"]), on=["user_id"])
        )

        assert run(con, query, dialect) == [(3, 22, "b"), (7, 5, None), (9, None, None)]

    @FORMS
    def test_a_filter_of_the_query_on_a_joined_table_applies_to_the_result(self, con, dialect):
        query = (
            cases.select(["case_id"])
            .join(profiles.select(["region_id"]), on=["user_id"])
            .join(devices.select(["device"]), on=["user_id"])
            .filter((profiles.tier >= 5) & (devices.device != "a"))
        )

        assert run(con, query, dialect) == [(3, 2, "b"), (4, 2, "b")]

    @FORMS
    def test_a_filter_of_a_joined_table_applies_before_the_newest_is_picked(self, con, dialect):
        query = cases.select(["case_id"]).join(
            profiles.select(["tier"]).filter(profiles.tier < 20), on=["user_id"]
        )
        expected = expect(
            (
                row["case_id"],
                value(
                    newest(
                        PROFILES,
                        "user_id",
                        row["user_id"],
                        "updated",
                        row["ts"],
                        lambda profile_row: profile_row["tier"] < 20,
                    ),
                    "tier",
                ),
            )
            for row in CASES
        )

        assert run(con, query, dialect) == expected
        # The cases of hours 22 and 26 fall back to the profile of hour 10.
        assert (3, 1) in expected and (4, 1) in expected

    @FORMS
    def test_event_time_bounds_select_rows_of_the_root(self, con, dialect):
        query = cases.select(["case_id"]).join(profiles.select(["tier"]), on=["user_id"])

        assert run(con, query, dialect, start_time=hour(12), end_time=hour(26)) == [
            (3, 22),
            (7, 5),
            (8, None),
            (9, None),
        ]

    @FORMS
    def test_limit(self, con, dialect):
        query = cases.select(["case_id"]).join(profiles.select(["tier"]), on=["user_id"]).limit(4)

        assert len(run(con, query, dialect)) == 4

    def test_the_forms_read_each_table_through_its_source_relation(self):
        query = resolve(cases.select(["case_id"]).join(profiles.select(["tier"]), on=["user_id"]))
        statement = generate(query, "duckdb", LAKE)

        assert statement.splitlines()[:3] == [
            'SELECT "fg1"."case_id" AS "case_id", "fg0"."tier" AS "tier"',
            'FROM (SELECT "case_id", "user_id", "ts"',
            'FROM "chargebacks"',
        ]
        assert 'ASOF LEFT JOIN (SELECT "user_id", "updated", "tier"\nFROM "profiles"\n' in statement
        assert generate(query, RANK_FORM, LAKE).count('FROM "chargebacks"') == 1


class TestRefused:
    def test_a_collect_or_an_aggregate_under_a_point_in_time_join(self):
        history = table(
            "shop",
            "history",
            {"user_id": "bigint", "ts": "datetime(6)", "amount": "int"},
            ["user_id", "ts"],
            event_time="ts",
        )
        summed = cases.select(["case_id"]).join(
            history.select(["amount"]).aggregate({"amount": ["sum"]}), on=["user_id"]
        )
        collected = cases.select(["case_id"]).join(
            history.select(["amount"]).collect(3), on=["user_id"]
        )

        for dialect in ("duckdb", "spark"):
            with pytest.raises(NotImplementedError, match="aggregation on table history.*step 11"):
                generate(resolve(summed), dialect, HOPSWORKS)
            with pytest.raises(NotImplementedError, match="collect on table history.*step 11"):
                generate(resolve(collected), dialect, HOPSWORKS)

    def test_a_table_without_event_time_under_a_point_in_time_join(self):
        names = table("shop", "names", {"region_id": "int", "name": "varchar(8)"}, ["region_id"])
        query = cases.select(["case_id"]).join(
            profiles.select(["tier"]).join(names.select(["name"]), on=["region_id"]),
            on=["user_id"],
        )

        with pytest.raises(QueryError, match="table names declares no event time"):
            generate(resolve(query), "duckdb", HOPSWORKS)

    def test_a_filter_of_a_joined_table_on_another_table(self):
        query = cases.select(["case_id"]).join(
            profiles.select(["tier"]).filter(cases.is_fraud == True),
            on=["user_id"],
        )

        with pytest.raises(QueryError, match="filter of the joined table profiles reads columns"):
            generate(resolve(query), "spark", HOPSWORKS)
