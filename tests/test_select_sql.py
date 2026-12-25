# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""The statement of a query without a point-in-time join.

`TestBackendStatements` and `TestBackendFilters` hold the expected strings of
the backend's Java tests, each with its file and line in hopsworks-ee (under
hopsworks-common/src/test/io/hops/hopsworks/common/featurestore/query), and
compare them with the generator under the backend's names. Where a string
differs on purpose the test says why. The columns the backend's tests compare
with the text `10` are declared as integers here, so that the typed literal
has the same text.
"""

from datetime import date, datetime

import duckdb
import pyarrow as pa
import pytest

import hops
from hops.errors import IdentifierError, QueryError
from hops.resolve import resolve
from hops.sql import filters, select
from hops.sql.dialect import DUCKDB, SPARK, Dialect, bare, dialect_of
from hops.sql.model import BoolOp, ColumnComparison, Comparison, InList, NullTest
from hops.sql.naming import APPEND, MIRROR, HopsworksNaming, PlainNaming, Relation
from hops.sql.offline import generate
from hops.sql.source import Context
from offline_cases import (
    HOPSWORKS,
    append_table,
    change,
    current_rows,
    duck,
    join,
    mirror_table,
    node,
    one_line,
    ref,
    rows_of,
    spark,
    table,
    tree,
)

fg1 = table("fs1", "fg1_1", {"ft1": "bigint", "ft2": "bigint"}, ["ft1"])
fg2 = table("fs1", "fg2_1", {"ft1": "bigint", "ft2": "bigint"}, ["ft2"])
fg3 = table("fs1", "fg3_1", {"ft1": "bigint", "ft2": "bigint"}, ["ft1"])


def three_way(root_filter=None, second_filter=None):
    second = node(1, "fg1", fg2, ["ft2"], parent=0, filter=second_filter)
    third = node(2, "fg2", fg3, ["ft1"], parent=0)
    return node(
        0,
        "fg0",
        fg1,
        ["ft1"],
        filter=root_filter,
        joins=[
            join("INNER", second, (ref(0, fg1, "ft1"), "ft2")),
            join("INNER", third, (ref(0, fg1, "ft1"), "ft1")),
        ],
    )


class TestBackendStatements:
    def test_single_table(self):
        # TestConstructorController.java:453
        query = tree(node(0, "fg0", fg1, ["ft1"]))

        assert one_line(spark(query)) == "SELECT `fg0`.`ft1` `ft1` FROM `fs1`.`fg1_1` `fg0`"

    def test_prefix(self):
        # TestConstructorController.java:519
        query = tree(node(0, "fg0", fg1, ["ft1"], prefix="pre"))

        assert one_line(spark(query)) == "SELECT `fg0`.`ft1` `preft1` FROM `fs1`.`fg1_1` `fg0`"

    def test_both_dialects_with_the_line_break_before_from(self):
        # TestConstructorController.java:1559-1561: `query` and `queryDuckdb` of one tree.
        fg = table("fs1", "fg1_1", {"pr": "int", "fg1_ft2": "varchar(10)"}, ["pr"])
        query = tree(node(0, "fg0", fg, ["fg1_ft2"]))

        assert spark(query) == "SELECT `fg0`.`fg1_ft2` `fg1_ft2`\nFROM `fs1`.`fg1_1` `fg0`"
        assert duck(query) == 'SELECT "fg0"."fg1_ft2" AS "fg1_ft2"\nFROM "fs1"."fg1_1" AS "fg0"'

    def test_join(self):
        # TestConstructorController.java:895-896. Both features are named ft1,
        # which the resolver refuses and the backend prints.
        right = node(1, "fg1", fg2, ["ft1"], parent=0)
        query = tree(
            node(0, "fg0", fg1, ["ft1"], joins=[join("INNER", right, (ref(0, fg1, "ft1"), "ft1"))])
        )

        assert one_line(spark(query)) == (
            "SELECT `fg0`.`ft1` `ft1`, `fg1`.`ft1` `ft1` FROM `fs1`.`fg1_1` `fg0` INNER JOIN "
            "`fs1`.`fg2_1` `fg1` ON `fg0`.`ft1` = `fg1`.`ft1`"
        )

    def test_three_way_join(self):
        # TestConstructorController.java:1067-1070
        assert one_line(spark(tree(three_way()))) == (
            "SELECT `fg0`.`ft1` `ft1`, `fg1`.`ft2` `ft2`, `fg2`.`ft1` `ft1` "
            "FROM `fs1`.`fg1_1` `fg0` "
            "INNER JOIN `fs1`.`fg2_1` `fg1` ON `fg0`.`ft1` = `fg1`.`ft2` "
            "INNER JOIN `fs1`.`fg3_1` `fg2` ON `fg0`.`ft1` = `fg2`.`ft1`"
        )

    def test_three_way_join_with_filters(self):
        # TestConstructorController.java:1276-1280. The filter of the root
        # reads the third table; the filter of the first join comes last.
        third = node(2, "fg2", fg3, ["ft1", "ft2"], parent=0)
        second = node(
            1,
            "fg1",
            fg2,
            ["ft2"],
            parent=0,
            filter=Comparison(ref(1, fg2, "ft2"), "NOT_EQUALS", 10),
        )
        root = node(
            0,
            "fg0",
            fg1,
            ["ft1"],
            filter=BoolOp(
                "AND",
                Comparison(ref(0, fg1, "ft1"), "EQUALS", 10),
                BoolOp(
                    "OR",
                    Comparison(ref(2, fg3, "ft1"), "EQUALS", 10),
                    Comparison(ref(2, fg3, "ft2"), "EQUALS", 10),
                ),
            ),
            joins=[
                join("INNER", second, (ref(0, fg1, "ft1"), "ft2")),
                join("INNER", third, (ref(0, fg1, "ft1"), "ft1")),
            ],
        )

        assert one_line(spark(tree(root))) == (
            "SELECT `fg0`.`ft1` `ft1`, `fg1`.`ft2` `ft2`, `fg2`.`ft1` `ft1`, `fg2`.`ft2` `ft2` "
            "FROM `fs1`.`fg1_1` `fg0` "
            "INNER JOIN `fs1`.`fg2_1` `fg1` ON `fg0`.`ft1` = `fg1`.`ft2` "
            "INNER JOIN `fs1`.`fg3_1` `fg2` ON `fg0`.`ft1` = `fg2`.`ft1` "
            "WHERE `fg0`.`ft1` = 10 AND (`fg2`.`ft1` = 10 OR `fg2`.`ft2` = 10) "
            "AND `fg1`.`ft2` <> 10"
        )

    def test_join_prefixes(self):
        # TestConstructorController.java:1376-1379, which the backend prints
        # for the online database; the statement has the offline shape.
        first = table("project_fs1", "fg1_1", {"ft1": "bigint"}, ["ft1"])
        second = table("project_fs1", "fg2_1", {"ft2": "bigint"}, ["ft2"])
        fourth = table(
            "project_fs1",
            "fg4_1",
            {"ft1": "bigint", "fg4_ft4_1": "float", "fg4_ft4_2": "float"},
            ["ft1"],
        )
        right = node(1, "fg1", second, ["ft2"], parent=0, prefix="prefix2_")
        far = node(2, "fg2", fourth, ["fg4_ft4_1", "fg4_ft4_2"], parent=0, prefix="prefix4_")
        root = node(
            0,
            "fg0",
            first,
            ["ft1"],
            joins=[
                join("INNER", right, (ref(0, first, "ft1"), "ft2")),
                join("INNER", far, (ref(0, first, "ft1"), "ft1")),
            ],
        )

        assert one_line(spark(tree(root))) == (
            "SELECT `fg0`.`ft1` `ft1`, `fg1`.`ft2` `prefix2_ft2`, "
            "`fg2`.`fg4_ft4_1` `prefix4_fg4_ft4_1`, `fg2`.`fg4_ft4_2` `prefix4_fg4_ft4_2` "
            "FROM `project_fs1`.`fg1_1` `fg0` INNER JOIN `project_fs1`.`fg2_1` `fg1` "
            "ON `fg0`.`ft1` = `fg1`.`ft2` "
            "INNER JOIN `project_fs1`.`fg4_1` `fg2` ON `fg0`.`ft1` = `fg2`.`ft1`"
        )


class TestBackendJoinConditions:
    def condition(self, count):
        names = [f"ft{at}" for at in range(1, count + 1)]
        left = table("fs1", "fg1_1", dict.fromkeys(names, "bigint"), names)
        right = table("fs1", "fg2_1", dict.fromkeys(names, "bigint"), names)
        joined = join(
            "INNER", node(1, "fg2", right, names, parent=0), *((ref(0, left, n), n) for n in names)
        )
        query = tree(node(0, "fg1", left, names, joins=[joined]))
        return select.on_condition(Context.of(query, SPARK, HOPSWORKS), joined)

    def test_three_keys(self):
        # TestJoinController.java:90-91
        assert self.condition(3) == (
            "`fg1`.`ft1` = `fg2`.`ft1` AND `fg1`.`ft2` = `fg2`.`ft2` AND `fg1`.`ft3` = `fg2`.`ft3`"
        )

    def test_four_keys(self):
        # TestJoinController.java:144-146
        assert self.condition(4) == (
            "`fg1`.`ft1` = `fg2`.`ft1` AND `fg1`.`ft2` = `fg2`.`ft2` "
            "AND `fg1`.`ft3` = `fg2`.`ft3` AND `fg1`.`ft4` = `fg2`.`ft4`"
        )


keys = table(
    "fs1",
    "fg1_1",
    {"fg1_pk": "varchar(10)", "fg1_ft": "int", "join": "varchar(10)"},
    ["fg1_pk", "join"],
)
values = table(
    "fs1", "fg2_1", {"fg2_pk": "varchar(10)", "fg2_ft": "double", "fg2_n": "int"}, ["fg2_pk"]
)
texts = table(
    "fs1",
    "fg3_1",
    {"fg3_pk": "varchar(10)", "fg3_ft": "varchar(10)", "join": "varchar(10)"},
    ["fg3_pk", "join"],
)
ALIASES = {0: "fg1", 1: "fg2", 2: "fg3"}
PK1 = ref(0, keys, "fg1_pk")
FT2 = ref(1, values, "fg2_ft")
N2 = ref(1, values, "fg2_n")
PK3 = ref(2, texts, "fg3_pk")
FT3 = ref(2, texts, "fg3_ft")


def condition(filter_node, dialect=SPARK):
    def column(reference):
        return dialect.column(ALIASES[reference.node_id], reference.name)

    return filters.render(filter_node, dialect, column)


class TestBackendFilters:
    """TestFilterController.java. Its fg2_ft and fg3_ft have default values,
    which hops does not have: where the backend prints
    `CASE WHEN x IS NULL THEN d ELSE x END`, the column stands here."""

    def test_string(self):
        # TestFilterController.java:295
        assert condition(Comparison(PK1, "EQUALS", "abc")) == "`fg1`.`fg1_pk` = 'abc'"
        # TestFilterController.java:453
        assert condition(Comparison(PK1, "NOT_EQUALS", "abc")) == "`fg1`.`fg1_pk` <> 'abc'"

    def test_and(self):
        # TestFilterController.java:312-313, without the default of fg2_ft.
        tree_ = BoolOp(
            "AND",
            Comparison(PK1, "EQUALS", "abc"),
            Comparison(N2, "LESS_THAN_OR_EQUAL", 10),
        )

        assert condition(tree_) == "`fg1`.`fg1_pk` = 'abc' AND `fg2`.`fg2_n` <= 10"

    def test_or_under_and_is_parenthesised(self):
        # TestFilterController.java:334-335, without the default of fg2_ft.
        tree_ = BoolOp(
            "AND",
            Comparison(PK1, "EQUALS", "abc"),
            BoolOp(
                "OR",
                Comparison(PK3, "NOT_EQUALS", "abc"),
                Comparison(N2, "LESS_THAN_OR_EQUAL", 10),
            ),
        )

        assert condition(tree_) == (
            "`fg1`.`fg1_pk` = 'abc' AND (`fg3`.`fg3_pk` <> 'abc' OR `fg2`.`fg2_n` <= 10)"
        )

    def test_and_under_or_is_not(self):
        # TestFilterController.java:356-357, without the default of fg2_ft.
        tree_ = BoolOp(
            "OR",
            BoolOp("AND", Comparison(PK1, "EQUALS", "abc"), Comparison(PK3, "NOT_EQUALS", "abc")),
            Comparison(N2, "LESS_THAN_OR_EQUAL", 10),
        )

        assert condition(tree_) == (
            "`fg1`.`fg1_pk` = 'abc' AND `fg3`.`fg3_pk` <> 'abc' OR `fg2`.`fg2_n` <= 10"
        )

    def test_or_on_the_right_of_or_is_parenthesised(self):
        # TestFilterController.java:385-387, without the defaults of fg3_ft and fg2_ft.
        tree_ = BoolOp(
            "OR",
            BoolOp("AND", Comparison(PK1, "EQUALS", "abc"), Comparison(PK3, "NOT_EQUALS", "abc")),
            BoolOp(
                "OR",
                Comparison(FT3, "NOT_EQUALS", "abc"),
                Comparison(N2, "LESS_THAN_OR_EQUAL", 10),
            ),
        )

        assert condition(tree_) == (
            "`fg1`.`fg1_pk` = 'abc' AND `fg3`.`fg3_pk` <> 'abc' "
            "OR (`fg3`.`fg3_ft` <> 'abc' OR `fg2`.`fg2_n` <= 10)"
        )

    def test_in(self):
        # TestFilterController.java:408 and :464
        assert condition(InList(PK1, ("ab", "cd"))) == "`fg1`.`fg1_pk` IN ('ab', 'cd')"

    def test_in_with_a_null(self):
        # TestFilterController.java:475
        assert condition(InList(PK1, ("cd",), or_null=True)) == (
            "`fg1`.`fg1_pk` IN ('cd') OR `fg1`.`fg1_pk` IS NULL"
        )

    def test_in_with_a_null_under_and_is_parenthesised(self):
        tree_ = BoolOp("AND", InList(PK1, ("cd",), or_null=True), Comparison(N2, "EQUALS", 1))

        assert condition(tree_) == (
            "(`fg1`.`fg1_pk` IN ('cd') OR `fg1`.`fg1_pk` IS NULL) AND `fg2`.`fg2_n` = 1"
        )

    def test_in_of_numbers(self):
        # TestFilterController.java:508, without the default of fg2_ft. The
        # backend prints what JSON made of [1, 9]; here the column is a double.
        assert condition(InList(FT2, (1.0, 9.0))) == "`fg2`.`fg2_ft` IN (1.0, 9.0)"

    def test_is_null(self):
        # TestFilterController.java:486
        assert condition(NullTest(PK1)) == "`fg1`.`fg1_pk` IS NULL"
        assert condition(NullTest(PK1, is_null=False)) == "`fg1`.`fg1_pk` IS NOT NULL"

    def test_like(self):
        # TestFilterController.java:419 prints with a plain Calcite dialect.
        # The dialects the backend reads with differ in the escape:
        # TestConstructorControllerPit.java:1061 (DuckDB) and :1082 (Spark).
        pattern = Comparison(PK1, "LIKE", "%abc%")

        assert condition(pattern, DUCKDB) == "\"fg1\".\"fg1_pk\" LIKE '%abc%' ESCAPE '\\'"
        assert condition(pattern, SPARK) == "`fg1`.`fg1_pk` LIKE '%abc%' ESCAPE '\\\\'"

    def test_two_columns(self):
        assert condition(ColumnComparison(PK1, "GREATER_THAN_OR_EQUAL", PK3)) == (
            "`fg1`.`fg1_pk` >= `fg3`.`fg3_pk`"
        )

    def test_date_and_timestamp_literals(self):
        # TestFilterController.java:593 and :605. The backend cuts a timestamp
        # at milliseconds; hops prints the microseconds a value has.
        events = table("fs1", "events_1", {"id": "int", "d": "date", "ts": "datetime(6)"}, ["id"])
        day = Comparison(ref(0, events, "d"), "EQUALS", date(2021, 11, 12))
        instant = Comparison(
            ref(0, events, "ts"), "LESS_THAN", datetime(2021, 11, 12, 9, 55, 32, 84000)
        )

        assert condition(day) == "`fg1`.`d` = DATE '2021-11-12'"
        assert condition(instant) == "`fg1`.`ts` < TIMESTAMP '2021-11-12 09:55:32.084'"

    def test_filters_of_the_joins_follow_the_roots(self):
        # TestFilterController.java:534-537 and :571-574, without the defaults.
        # The filter of the root reads the third table.
        root_filter = BoolOp(
            "AND",
            Comparison(ref(0, keys, "fg1_ft"), "EQUALS", 10),
            BoolOp(
                "OR",
                Comparison(ref(2, texts, "fg3_ft"), "EQUALS", "10"),
                Comparison(ref(2, texts, "join"), "EQUALS", "10"),
            ),
        )
        second = node(
            1,
            "fg2",
            values,
            ["fg2_n"],
            parent=0,
            filter=Comparison(ref(1, values, "fg2_n"), "NOT_EQUALS", 10),
        )
        third = node(2, "fg3", texts, ["fg3_ft"], parent=0)
        root = node(
            0,
            "fg1",
            keys,
            ["fg1_ft"],
            filter=root_filter,
            joins=[
                join("INNER", second, (ref(0, keys, "join"), "fg2_pk")),
                join(
                    "INNER",
                    third,
                    (ref(0, keys, "fg1_pk"), "fg3_pk"),
                    (ref(0, keys, "join"), "join"),
                ),
            ],
        )

        assert spark(tree(root)).splitlines()[-1] == (
            "WHERE `fg1`.`fg1_ft` = 10 "
            "AND (`fg3`.`fg3_ft` = '10' OR `fg3`.`join` = '10') "
            "AND `fg2`.`fg2_n` <> 10"
        )

    def test_three_filters_group_to_the_right(self):
        # FilterController.buildFilterNode joins each filter with all that
        # follow it, which the printed parentheses show, as at
        # TestPitJoinController.java:772.
        third = node(
            2, "fg2", fg3, ["ft1"], parent=0, filter=Comparison(ref(2, fg3, "ft1"), "EQUALS", 3)
        )
        query = tree(
            node(
                0,
                "fg0",
                fg1,
                ["ft1"],
                filter=Comparison(ref(0, fg1, "ft1"), "EQUALS", 1),
                joins=[
                    join(
                        "INNER",
                        node(
                            1,
                            "fg1",
                            fg2,
                            ["ft2"],
                            parent=0,
                            filter=Comparison(ref(1, fg2, "ft2"), "EQUALS", 2),
                        ),
                        (ref(0, fg1, "ft1"), "ft2"),
                    ),
                    join("LEFT", third, (ref(0, fg1, "ft1"), "ft1")),
                ],
            )
        )

        assert spark(query).splitlines()[-1] == (
            "WHERE `fg0`.`ft1` = 1 AND (`fg2`.`ft1` = 3 AND `fg1`.`ft2` = 2)"
        )


profiles = table(
    "shop", "profiles", {"user_id": "bigint", "region_id": "int", "age": "int"}, ["user_id"]
)
regions = table(
    "shop",
    "regions",
    {"region_id": "int", "country_id": "int", "region_name": "varchar(64)"},
    ["region_id"],
)
countries = table(
    "shop", "countries", {"country_id": "int", "country_name": "varchar(64)"}, ["country_id"]
)
orders = table(
    "shop", "orders", {"order_id": "bigint", "buyer": "bigint", "total": "double"}, ["order_id"]
)


def snowflake():
    return (
        orders.select(["total"])
        .join(
            profiles.select(["age"]).join(
                regions.select(["region_name"]).join(
                    countries.select(["country_name"]), on=["country_id"], join_type="inner"
                ),
                on=["region_id"],
            ),
            left_on=["buyer"],
            right_on=["user_id"],
        )
        .join(
            profiles.select(["region_id"]),
            left_on=["buyer"],
            right_on=["user_id"],
            prefix="again_",
        )
    )


class TestStatement:
    def test_nested_joins_follow_the_joins_of_the_root(self):
        # Ported from ConstructorController.collectNestedJoin: the joins of the
        # root first, then those under each of them, with the keys of a nested
        # join under the alias of the table it hangs on.
        assert spark(resolve(snowflake(), "persisted")) == (
            "SELECT `fg0`.`total` `total`, `fg1`.`age` `age`, `fg2`.`region_name` `region_name`, "
            "`fg3`.`country_name` `country_name`, `fg4`.`region_id` `again_region_id`\n"
            "FROM `shop`.`orders` `fg0`\n"
            "LEFT JOIN `shop`.`profiles` `fg1` ON `fg0`.`buyer` = `fg1`.`user_id`\n"
            "LEFT JOIN `shop`.`profiles` `fg4` ON `fg0`.`buyer` = `fg4`.`user_id`\n"
            "LEFT JOIN `shop`.`regions` `fg2` ON `fg1`.`region_id` = `fg2`.`region_id`\n"
            "INNER JOIN `shop`.`countries` `fg3` ON `fg2`.`country_id` = `fg3`.`country_id`"
        )

    def test_the_limit_is_part_of_the_statement(self):
        # A departure from the backend, which leaves the limit to the client.
        query = resolve(orders.select(["total"]).filter(orders.total > 5).limit(3))

        assert spark(query) == (
            "SELECT `fg0`.`total` `total`\nFROM `shop`.`orders` `fg0`\n"
            "WHERE `fg0`.`total` > 5.0\nLIMIT 3"
        )
        assert duck(query).endswith('WHERE "fg0"."total" > 5.0\nLIMIT 3')

    def test_only_the_named_features_are_read(self):
        query = resolve(orders.select(["order_id", "buyer", "total"]))

        assert duck(query, features=["total", "order_id"]) == (
            'SELECT "fg0"."order_id" AS "order_id", "fg0"."total" AS "total"\n'
            'FROM "shop"."orders" AS "fg0"'
        )
        with pytest.raises(QueryError, match="not features of the query"):
            duck(query, features=["nope"])
        with pytest.raises(QueryError, match="selects no features"):
            duck(query, features=[])

    def test_plain_naming_names_the_relation_of_each_table(self):
        naming = PlainNaming({("shop", "orders"): ("lake", "sales", "orders")})
        query = resolve(orders.select(["total"]))

        assert generate(query, "duckdb", naming) == (
            'SELECT "fg0"."total" AS "total"\nFROM "lake"."sales"."orders" AS "fg0"'
        )
        with pytest.raises(
            QueryError, match="no offline relation is known for table shop.profiles"
        ):
            generate(resolve(profiles.select(["age"])), "duckdb", naming)

    def test_relations(self):
        assert Relation("orders").parts == ("orders",)
        assert Relation(["a", "b"]).mode == MIRROR
        assert HopsworksNaming().relation(orders) == Relation(("shop", "orders"), MIRROR)
        with pytest.raises(ValueError, match="unknown mode"):
            Relation(("a",), "other")
        with pytest.raises(ValueError, match="needs a name"):
            Relation(())

    def test_a_name_with_a_quote_is_refused(self):
        naming = PlainNaming({("shop", "orders"): ("la`ke", "orders")})

        with pytest.raises(IdentifierError):
            generate(resolve(orders.select(["total"])), "spark", naming)

    def test_dialects(self):
        assert dialect_of("duckdb") is DUCKDB
        assert dialect_of("spark") is SPARK
        assert dialect_of(SPARK) is SPARK
        with pytest.raises(ValueError, match="unknown offline dialect"):
            dialect_of("ronsql")
        with pytest.raises(ValueError):
            DUCKDB.limit(-1)
        assert bare("right_fg0") == "right_fg0"
        with pytest.raises(IdentifierError):
            bare("a b")

    def test_functions_are_spelled_per_engine(self):
        # DuckDbSqlDialect.unparseCall; the spellings are those of the
        # statements under tests/fixtures/backend/offline.
        def spell(dialect: Dialect):
            return [
                dialect.collect_list("x"),
                dialect.struct([("a", "x"), ("b", "y")]),
                dialect.sort_array("x", True),
                dialect.sort_array("x", False),
                dialect.reverse("x"),
                dialect.slice("x", "1", "n"),
                dialect.empty_array(),
                dialect.unix_timestamp("t"),
                dialect.unix_micros("t"),
                dialect.keep_newer("x", "f(hopsworks_event)", "c"),
                dialect.cast("x", "decimal(14,6)"),
                dialect.cast("x", "double"),
                dialect.cast("x", "int"),
                dialect.cast("x", "bigint"),
            ]

        assert spell(SPARK) == [
            "COLLECT_LIST(x)",
            "STRUCT(x, y)",
            "SORT_ARRAY(x, TRUE)",
            "SORT_ARRAY(x, FALSE)",
            "REVERSE(x)",
            "SLICE(x, 1, n)",
            "ARRAY()",
            "UNIX_TIMESTAMP(t)",
            "UNIX_MICROS(t)",
            "FILTER(x, hopsworks_event -> f(hopsworks_event) > c)",
            "CAST(x AS DECIMAL(14, 6))",
            "CAST(x AS DOUBLE)",
            "CAST(x AS INTEGER)",
            "CAST(x AS BIGINT)",
        ]
        assert spell(DUCKDB) == [
            "LIST(x)",
            'STRUCT_PACK("a" := x, "b" := y)',
            "LIST_SORT(x)",
            "LIST_REVERSE_SORT(x)",
            "LIST_REVERSE(x)",
            "LIST_SLICE(x, 1, 1 + n - 1)",
            "LIST_VALUE()",
            "EPOCH(t)",
            "EPOCH_US(t)",
            "LIST_FILTER(x, lambda hopsworks_event: f(hopsworks_event) > c)",
            "CAST(x AS DECIMAL(14, 6))",
            "CAST(x AS DOUBLE)",
            "CAST(x AS INTEGER)",
            "CAST(x AS BIGINT)",
        ]


class TestEventTimeBounds:
    """Ported from QueryController.appendEventTimeFilter: from the start on,
    before the end, as filters on the root's event time."""

    events = table(
        "shop",
        "events",
        {"id": "bigint", "ts": "datetime(6)", "day": "date", "ms": "bigint", "v": "int"},
        ["id"],
        event_time="ts",
    )

    def where(self, of, **bounds):
        return duck(resolve(of), **bounds).splitlines()[-1]

    def test_both_bounds_follow_the_filter_of_the_query(self):
        events = self.events
        query = events.select(["v"]).filter((events.v > 1) | (events.v < 0))

        assert self.where(
            query, start_time=datetime(2026, 1, 1), end_time="2026-02-01 12:30:00"
        ) == (
            'WHERE ("fg0"."v" > 1 OR "fg0"."v" < 0) '
            'AND "fg0"."ts" >= TIMESTAMP \'2026-01-01 00:00:00.000\' '
            'AND "fg0"."ts" < TIMESTAMP \'2026-02-01 12:30:00.000\''
        )

    def test_a_bound_can_be_a_date_or_milliseconds(self):
        query = self.events.select(["v"])

        assert self.where(query, start_time=date(2026, 1, 1)) == (
            'WHERE "fg0"."ts" >= TIMESTAMP \'2026-01-01 00:00:00.000\''
        )
        assert self.where(query, end_time=1767225600000) == (
            'WHERE "fg0"."ts" < TIMESTAMP \'2026-01-01 00:00:00.000\''
        )

    def test_the_bound_has_the_type_of_the_event_time(self):
        by_day = table("shop", "by_day", {"id": "bigint", "day": "date"}, ["id"], event_time="day")
        by_ms = table("shop", "by_ms", {"id": "bigint", "ms": "bigint"}, ["id"], event_time="ms")

        assert self.where(by_day.select(["id"]), start_time=datetime(2026, 1, 1, 15)) == (
            'WHERE "fg0"."day" >= DATE \'2026-01-01\''
        )
        assert self.where(by_ms.select(["id"]), start_time=datetime(2026, 1, 1)) == (
            'WHERE "fg0"."ms" >= 1767225600000'
        )

    def test_a_bound_between_two_milliseconds_counts_from_the_next(self):
        by_ms = table("shop", "by_ms", {"id": "bigint", "ms": "bigint"}, ["id"], event_time="ms")
        query = by_ms.select(["id"])
        between = datetime(1970, 1, 1, 0, 0, 0, 1500)

        # The row at 1 ms is before a start of 1.5 ms, and before an end of 1.5 ms.
        assert self.where(query, start_time=between) == 'WHERE "fg0"."ms" >= 2'
        assert self.where(query, end_time=between) == 'WHERE "fg0"."ms" < 2'
        assert self.where(query, start_time=1.5, end_time=1.5) == (
            'WHERE "fg0"."ms" >= 2 AND "fg0"."ms" < 2'
        )
        assert self.where(query, start_time=datetime(1969, 12, 31, 23, 59, 59, 998500)) == (
            'WHERE "fg0"."ms" >= -1'
        )
        assert self.where(query, start_time=2, end_time=datetime(1970, 1, 1, 0, 0, 0, 3000)) == (
            'WHERE "fg0"."ms" >= 2 AND "fg0"."ms" < 3'
        )

    def test_a_fraction_of_a_millisecond_is_kept_for_a_timestamp(self):
        assert self.where(self.events.select(["v"]), start_time=1767225600000.5) == (
            'WHERE "fg0"."ts" >= TIMESTAMP \'2026-01-01 00:00:00.000500\''
        )

    def test_a_date_is_compared_with_the_day_of_the_bound(self):
        # As the backend prints it: the day of the start is read, the day of the end is not.
        by_day = table("shop", "by_day", {"id": "bigint", "day": "date"}, ["id"], event_time="day")

        assert self.where(
            by_day.select(["id"]),
            start_time=datetime(2026, 1, 1, 13),
            end_time=datetime(2026, 1, 2, 13),
        ) == ('WHERE "fg0"."day" >= DATE \'2026-01-01\' AND "fg0"."day" < DATE \'2026-01-02\'')

    def test_a_root_without_event_time_cannot_be_bounded(self):
        with pytest.raises(QueryError, match="declares no event time"):
            duck(resolve(orders.select(["total"])), start_time=datetime(2026, 1, 1))


ORDER_FIELDS = {"order_id": pa.int64(), "buyer": pa.int64(), "total": pa.float64()}
PROFILE_FIELDS = {"user_id": pa.int64(), "region_id": pa.int32(), "age": pa.int32()}
REGION_FIELDS = {"region_id": pa.int32(), "country_id": pa.int32(), "region_name": pa.string()}
COUNTRY_FIELDS = {"country_id": pa.int32(), "country_name": pa.string()}

ORDER_CHANGES = [
    change("I", 10, 0, order_id=1, buyer=7, total=10.0),
    change("I", 10, 1, order_id=2, buyer=7, total=20.0),
    change("I", 10, 2, order_id=3, buyer=8, total=30.0),
    change("U", 11, 0, order_id=1, buyer=7, total=15.0),
    change("I", 11, 1, order_id=4, buyer=9, total=40.0),
    change("D", 12, 0, order_id=2, buyer=7, total=20.0),
    change("I", 12, 1, order_id=5, buyer=None, total=None),
    change("U", 13, 4, order_id=3, buyer=8, total=31.0),
    change("U", 13, 5, order_id=3, buyer=8, total=32.0),
    change("R", 14, 0, order_id=4, buyer=10, total=41.0),
    change("D", 15, 0, order_id=6, buyer=11, total=60.0),
    change("I", 9, 3, order_id=6, buyer=11, total=60.0),
]
PROFILE_ROWS = [
    {"user_id": 7, "region_id": 1, "age": 30},
    {"user_id": 8, "region_id": 2, "age": 40},
    {"user_id": 10, "region_id": 3, "age": 50},
]
REGION_ROWS = [
    {"region_id": 1, "country_id": 46, "region_name": "north"},
    {"region_id": 2, "country_id": 99, "region_name": "south"},
]
COUNTRY_ROWS = [{"country_id": 46, "country_name": "Sweden"}]

NAMING = PlainNaming(
    {
        ("shop", "orders"): Relation(("orders",), APPEND),
        ("shop", "profiles"): Relation(("profiles",), MIRROR),
        ("shop", "regions"): Relation(("regions",), MIRROR),
        ("shop", "countries"): Relation(("countries",), MIRROR),
    }
)


@pytest.fixture(scope="module")
def lake():
    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'")
    con.register("orders", append_table(ORDER_FIELDS, ORDER_CHANGES))
    con.register("profiles", mirror_table(PROFILE_FIELDS, PROFILE_ROWS))
    con.register("regions", mirror_table(REGION_FIELDS, REGION_ROWS))
    con.register("countries", mirror_table(COUNTRY_FIELDS, COUNTRY_ROWS))
    yield con
    con.close()


def run(con, query, **options):
    return rows_of(con.sql(generate(resolve(query), "duckdb", NAMING, **options)).to_arrow_table())


class TestExecuted:
    """The statements run on DuckDB over an append-mode root and mirror-mode
    joined tables; the expected rows are computed here in plain Python."""

    current = current_rows(ORDER_CHANGES, ["order_id"])

    def test_the_rows_of_the_test_are_what_they_should_be(self):
        assert sorted(row["order_id"] for row in self.current) == [1, 3, 4, 5]

    def test_select_reads_the_rows_rondb_holds(self, lake):
        expected = sorted(
            ((row["order_id"], row["total"]) for row in self.current),
            key=lambda row: row[0],
        )

        assert sorted(run(lake, orders.select(["order_id", "total"]))) == sorted(
            expected, key=lambda row: (row[0], str(row[1]))
        )

    def test_filter(self, lake):
        query = orders.select(["order_id"]).filter(
            (orders.total > 15.0) & (orders.buyer.isin([8, 10, None]) | (orders.total == 41.0))
        )
        expected = sorted(
            (row["order_id"],)
            for row in self.current
            if row["total"] is not None
            and row["total"] > 15.0
            and (row["buyer"] in (8, 10) or row["buyer"] is None or row["total"] == 41.0)
        )

        assert run(lake, query) == expected == [(3,), (4,)]

    def test_is_null_and_like(self, lake):
        assert run(lake, orders.select(["order_id"]).filter(orders.total == None)) == [(5,)]
        assert run(lake, orders.select(["order_id"]).filter(orders.buyer != None)) == [
            (1,),
            (3,),
            (4,),
        ]
        names = regions.select(["region_id"]).filter(regions.region_name.like("%or%"))
        assert run(lake, names) == [(1,)]

    def test_limit(self, lake):
        rows = run(lake, orders.select(["order_id"]).limit(2))

        assert len(rows) == 2
        assert {row[0] for row in rows} <= {1, 3, 4, 5}

    def test_inner_and_left_joins(self, lake):
        def joined(kind):
            return orders.select(["order_id"]).join(
                profiles.select(["age"]), left_on=["buyer"], right_on=["user_id"], join_type=kind
            )

        ages = {row["user_id"]: row["age"] for row in PROFILE_ROWS}
        left = sorted(
            ((row["order_id"], ages.get(row["buyer"])) for row in self.current),
            key=lambda row: row[0],
        )
        inner = [row for row in left if row[1] is not None]

        assert sorted(run(lake, joined("left"))) == left == [(1, 30), (3, 40), (4, 50), (5, None)]
        assert sorted(run(lake, joined("inner"))) == inner

    def test_nested_joins(self, lake):
        region_of = {row["user_id"]: row["region_id"] for row in PROFILE_ROWS}
        ages = {row["user_id"]: row["age"] for row in PROFILE_ROWS}
        named = {row["region_id"]: row for row in REGION_ROWS}
        country = {row["country_id"]: row["country_name"] for row in COUNTRY_ROWS}
        expected = []
        for row in self.current:
            region = named.get(region_of.get(row["buyer"]))
            # The inner join under the left joins drops the rows it does not match.
            if region is None or region["country_id"] not in country:
                continue
            expected.append(
                (
                    row["total"],
                    ages[row["buyer"]],
                    region["region_name"],
                    country[region["country_id"]],
                    region_of[row["buyer"]],
                )
            )

        assert run(lake, snowflake()) == sorted(expected) == [(15.0, 30, "north", "Sweden", 1)]

    def test_a_filter_on_a_joined_table_applies_to_the_result(self, lake):
        query = orders.select(["order_id"]).join(
            profiles.select(["age"]).filter(profiles.age >= 40),
            left_on=["buyer"],
            right_on=["user_id"],
        )

        assert run(lake, query) == [(3, 40), (4, 50)]

    def test_event_time_bounds(self, lake):
        visits = table(
            "shop", "visits", {"id": "bigint", "ts": "datetime(6)"}, ["id"], event_time="ts"
        )
        times = [datetime(2026, 1, day) for day in (1, 2, 3, 4)]
        lake.register(
            "visits",
            mirror_table(
                {"id": pa.int64(), "ts": pa.timestamp("us")},
                [{"id": at, "ts": ts} for at, ts in enumerate(times)],
            ),
        )
        naming = PlainNaming({("shop", "visits"): ("visits",)})
        statement = generate(
            resolve(visits.select(["id"])),
            "duckdb",
            naming,
            start_time=datetime(2026, 1, 2),
            end_time=datetime(2026, 1, 4),
        )

        assert rows_of(lake.sql(statement).to_arrow_table()) == [(1,), (2,)]


def test_the_context_prints_columns_and_tables():
    query = tree(three_way())
    ctx = Context.of(query, SPARK, HOPSWORKS)

    assert ctx.column(ref(1, fg2, "ft2")) == "`fg1`.`ft2`"
    assert ctx.table(query.node(2)) == "`fs1`.`fg3_1` `fg2`"
    assert ctx.columns == {0: ("ft1",), 1: ("ft2",), 2: ("ft1",)}


def test_a_table_object_declared_twice_reads_one_relation():
    again = hops.Table.declare(
        "shop", "orders", {"order_id": "bigint", "total": "double"}, ["order_id"]
    )

    assert generate(resolve(again.select(["total"])), "duckdb", NAMING).startswith(
        'SELECT "fg0"."total" AS "total"\nFROM (SELECT "total"\nFROM "orders"\nQUALIFY'
    )
