# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal

import pytest

import hops
from hops import Filter, errors, validate
from hops.resolve import AliasConvention, resolve
from hops.schema import ColumnType
from hops.sql import ronsql
from hops.sql.ronsql import (
    KEY,
    KEYS,
    WINDOW,
    Slot,
    Template,
    aggregate_statement,
    bind,
    bind_batch,
    chain_statements,
    collect_statement,
)
from test_resolve import (
    DEFINITION_CASES,
    JOIN_CASES,
    backend_case,
    backend_query,
    backend_tables,
    feature_group_name,
)

PERSISTED = AliasConvention.PERSISTED


def table(name, columns, primary_key, event_time=None, database="fs"):
    return hops.Table.declare(database, name, columns, primary_key, event_time=event_time)


# The tables of TestPreparedStatementBuilder. A feature group `transactions`,
# version 1, is the online table `transactions_1`.
fg_test = table(
    "fg_test_1",
    {
        "pk_feature": "bigint",
        "event_time": "datetime(6)",
        "regular_feature": "bigint",
        "regular_feature_2": "bigint",
    },
    ["pk_feature", "event_time"],
    event_time="event_time",
)
transactions = table(
    "transactions_1",
    {
        "cc_num": "bigint",
        "event_time": "datetime(6)",
        "amount": "int",
        "category": "varchar(64)",
        "day": "date",
        "flagged": "boolean",
        "rate": "double",
    },
    ["cc_num", "event_time"],
    event_time="event_time",
)
labels = table("labels_1", {"user_id": "bigint", "label": "int"}, ["user_id"])
profiles = table(
    "profiles_1", {"user_id": "bigint", "region_id": "int", "tier": "varchar(8)"}, ["user_id"]
)
regions = table(
    "regions_1",
    {"region_id": "int", "region_name": "varchar(64)", "country_id": "int", "id": "int"},
    ["region_id"],
)
countries = table(
    "countries_1", {"country_id": "int", "country_name": "varchar(64)"}, ["country_id"]
)


def test_the_sum_and_average_of_a_year_are_refused():
    built = table("built", {"id": "int", "ts": "datetime", "y": "year"}, ["id", "ts"], "ts")

    def statement(function):
        return aggregate_statement(root_of(built.select([]).aggregate({"y": [function]})))

    for function in ("sum", "avg"):
        with pytest.raises(errors.UnservableError, match="of the YEAR column y"):
            statement(function)
    for function in ("min", "max", "count"):
        statement(function)


@pytest.mark.parametrize(
    ("left", "right", "linked"),
    [
        ("int", "int", True),
        ("int", "bigint", False),
        ("int", "int unsigned", False),
        ("decimal(10,2)", "decimal(12,2)", False),
        ("varchar(8)", "varchar(8)", True),
        ("varchar(8)", "varchar(16)", False),
        (
            ColumnType("string", length=8, collation="utf8mb4_bin"),
            ColumnType("string", length=8, collation="utf8mb4_0900_ai_ci"),
            False,
        ),
        (ColumnType("string", length=8, collation="utf8mb4_bin"), "varchar(8)", True),
    ],
)
def test_a_chain_joins_columns_of_one_type_only(left, right, linked):
    first = table("first", {"user_id": "bigint", "place": left}, ["user_id"])
    second = table("second", {"place": right, "name": "varchar(8)"}, ["place"])
    query = labels.select(["label"]).join(
        first.select([]).join(second.select(["name"]), on=["place"]), on=["user_id"]
    )
    [node] = [join.right for join in root_of(query).joins]

    if linked:
        assert "place" in chain_statements(node, ["name"])[0].text
    else:
        with pytest.raises(errors.UnservableError, match="whose type is not that of place"):
            chain_statements(node, ["name"])


def root_of(query):
    return resolve(query, PERSISTED).root


def snowflake(nested="inner", deeper=None, feature="region_name", prefix="r_"):
    """The feature view of TestPreparedStatementBuilder.snowflakeFixture:
    profiles joined to the root, regions under profiles, countries under
    regions when `deeper` names a join type. Returns the node of profiles."""
    under = regions.select([feature])
    if deeper is not None:
        under.join(
            countries.select(["country_name"]), on=["country_id"], join_type=deeper, prefix="c_"
        )
    query = labels.select(["label"]).join(
        profiles.select(["tier"]).join(under, on=["region_id"], join_type=nested, prefix=prefix),
        on=["user_id"],
    )
    resolved = resolve(query, PERSISTED)
    served = {feature.name for feature in resolved.features}
    return resolved.node(1), served


class TestAggregate:
    def test_one_entity(self):
        # TestPreparedStatementBuilder.java:883-884
        node = root_of(transactions.select([]).aggregate({"amount": ["sum", "avg", "max"]}))

        template = aggregate_statement(node)

        assert template.text == (
            "SELECT SUM(`amount`) AS `amount_sum`, AVG(`amount`) AS `amount_avg`, MAX(`amount`) AS "
            "`amount_max` FROM `transactions_1` WHERE `cc_num` = ?;"
        )
        assert template.database == "fs"
        assert template.slots == (Slot("cc_num", "bigint", KEY),)
        assert template.window_seconds is None and template.key_column is None

    def test_a_batch_groups_by_the_entity_key(self):
        # TestPreparedStatementBuilder.java:448-449
        node = root_of(fg_test.select([]).aggregate({"regular_feature": ["sum"]}))

        template = aggregate_statement(node, grouped=True)

        assert template.text == (
            "SELECT `pk_feature`, SUM(`regular_feature`) AS `regular_feature_sum` "
            "FROM `fg_test_1` WHERE `pk_feature` IN (?) GROUP BY `pk_feature`;"
        )
        assert template.slots == (Slot("pk_feature", "bigint", KEYS),)
        assert template.key_column == "pk_feature"

    def test_greatest_is_folded_with_max(self):
        # TestPreparedStatementBuilder.java:420-424
        spec = {"regular_feature": ["count"], "regular_feature,regular_feature_2": ["greatest"]}
        text = aggregate_statement(root_of(fg_test.select([]).aggregate(spec))).text

        assert "COUNT(`regular_feature`) AS `regular_feature_count`" in text
        assert (
            "MAX(GREATEST(`regular_feature`, `regular_feature_2`)) AS "
            "`regular_feature_regular_feature_2_greatest`" in text
        )
        assert "WHERE `pk_feature` = ?" in text

    def test_the_window_bound_is_the_last_slot(self):
        spend = transactions.select([]).aggregate({"amount": ["sum"]}, window=3600)

        single = aggregate_statement(root_of(spend))
        grouped = aggregate_statement(root_of(spend), grouped=True)

        assert single.text.endswith("WHERE `cc_num` = ? AND `event_time` >= ?;")
        assert grouped.text.endswith(
            "WHERE `cc_num` IN (?) AND `event_time` >= ? GROUP BY `cc_num`;"
        )
        for template in (single, grouped):
            assert template.slots[-1] == Slot("event_time", "timestamp", WINDOW)
            assert template.window_seconds == 3600

    def test_the_result_columns_have_types(self):
        spec = {"*": ["count"], "amount": ["sum", "avg", "min"], "rate": ["sum"], "day": ["max"]}
        template = aggregate_statement(
            root_of(transactions.select([]).aggregate(spec)), grouped=True
        )

        assert template.types == {
            "count": ColumnType("integer", bits=64),
            "amount_sum": ColumnType("integer", bits=64),
            "amount_avg": ColumnType("double"),
            "amount_min": ColumnType("integer", bits=32),
            "rate_sum": ColumnType("double"),
            "day_max": ColumnType("date"),
            "cc_num": ColumnType("integer", bits=64),
        }

    def test_a_composite_key_has_no_batch_statement(self):
        events = table(
            "events_1",
            {"user_id": "bigint", "device": "int", "ts": "datetime", "clicks": "int"},
            ["user_id", "device", "ts"],
            event_time="ts",
        )
        node = root_of(events.select([]).aggregate({"clicks": ["sum"]}))

        assert aggregate_statement(node).text.endswith("WHERE `user_id` = ? AND `device` = ?;")
        with pytest.raises(errors.GroupedStatementError, match="2 columns"):
            aggregate_statement(node, grouped=True)

    def test_a_decimal_sum_is_read_as_a_decimal(self):
        priced = table(
            "priced_1",
            {"id": "bigint", "ts": "datetime", "price": "decimal(10,2)"},
            ["id", "ts"],
            event_time="ts",
        )
        template = aggregate_statement(
            root_of(priced.select([]).aggregate({"price": ["sum", "avg"]}))
        )

        assert template.types == {
            "price_sum": ColumnType("decimal", precision=20, scale=2),
            "price_avg": ColumnType("decimal", precision=14, scale=6),
        }


class TestCollect:
    def test_the_most_recent_rows_of_one_entity(self):
        node = root_of(transactions.select(["amount", "category"]).collect(5))

        template = collect_statement(node)

        assert template.text == (
            "WITH t AS (SELECT `cc_num`, `event_time`, `amount`, `category` FROM "
            "`transactions_1` WHERE `cc_num` = ? ORDER BY `event_time` DESC LIMIT 5) "
            "SELECT `cc_num`, `event_time`, `amount`, `category` FROM t;"
        )
        assert template.slots == (Slot("cc_num", "bigint", KEY),)
        assert list(template.types) == ["cc_num", "event_time", "amount", "category"]
        assert template.types["event_time"] == ColumnType("datetime", scale=6)

    def test_ascending_changes_nothing_in_the_statement(self):
        # TestPreparedStatementBuilder.testBuildRonsqlCollectTemplate_alwaysDescending
        newest_first = transactions.select(["amount"]).collect(5)
        oldest_first = transactions.select(["amount"]).collect(5, ascending=True)

        assert (
            collect_statement(root_of(oldest_first)).text
            == collect_statement(root_of(newest_first)).text
        )

    def test_a_limit_narrows_the_collect_and_never_widens_it(self):
        node = root_of(transactions.select(["amount"]).collect(5))

        assert " LIMIT 2) " in collect_statement(node, limit=2).text
        assert " LIMIT 5) " in collect_statement(node, limit=50).text

    def test_a_numeric_filter_is_part_of_the_statement(self):
        # TestPreparedStatementBuilder.java:907-909
        query = transactions.select(["amount"]).filter(transactions.amount == 7).collect(3)

        assert (
            "WHERE `cc_num` = ? AND `amount` = 7 ORDER BY" in collect_statement(root_of(query)).text
        )


class TestFilters:
    def aggregate(self, condition):
        query = transactions.select([]).filter(condition).aggregate({"amount": ["max"]})
        return aggregate_statement(root_of(query)).text

    @pytest.mark.parametrize(
        ("condition", "printed"),
        [
            (transactions.amount == 7, "`amount` = 7"),
            (transactions.amount != 7, "`amount` <> 7"),
            (transactions.amount > 7, "`amount` > 7"),
            (transactions.amount >= 7, "`amount` >= 7"),
            (transactions.amount < 7, "`amount` < 7"),
            (transactions.amount <= 7, "`amount` <= 7"),
            (transactions.rate > 0.5, "`rate` > 0.5"),
            (transactions.day >= date(2026, 1, 2), "`day` >= '2026-01-02'"),
            (
                transactions["event_time"] < datetime(2026, 1, 2, 3, 4, 5),
                "`event_time` < '2026-01-02 03:04:05'",
            ),
        ],
    )
    def test_comparisons_with_a_value_follow_the_key(self, condition, printed):
        assert self.aggregate(condition).endswith(f"WHERE `cc_num` = ? AND {printed};")

    def test_conditions_are_combined_with_and_before_the_window(self):
        query = (
            transactions.select([])
            .filter((transactions.amount > 0) & (transactions.rate < 2))
            .aggregate({"amount": ["max"]}, window=60)
        )

        assert aggregate_statement(root_of(query), grouped=True).text.endswith(
            "WHERE `cc_num` IN (?) AND `amount` > 0 AND `rate` < 2.0 AND `event_time` >= ? "
            "GROUP BY `cc_num`;"
        )

    def test_a_filter_with_or_is_refused(self):
        with pytest.raises(errors.FilterUnderOrError) as refused:
            self.aggregate((transactions.amount > 1) | (transactions.rate > 1))
        assert refused.value.code == "COLLECT_UNSUPPORTED_ONLINE_FILTER"

    def test_an_or_below_an_and_is_refused(self):
        under = (transactions.amount > 1) | (transactions.rate > 1)
        with pytest.raises(errors.FilterUnderOrError):
            self.aggregate((transactions.amount < 100) & under)

    def test_a_comparison_of_two_columns_is_refused(self):
        with pytest.raises(errors.FilterComparesColumnsError) as refused:
            self.aggregate(transactions.amount > transactions.rate)
        assert refused.value.code == "COLLECT_UNSUPPORTED_ONLINE_FILTER"

    @pytest.mark.parametrize(
        "condition",
        [
            transactions.amount.isin([1, 2]),
            Filter(transactions.amount, Filter.EQ, None),
            Filter(transactions.flagged, Filter.EQ, True),
        ],
    )
    def test_what_is_not_a_comparison_with_a_number_or_a_time_is_refused(self, condition):
        with pytest.raises(errors.FilterNotRenderableError) as refused:
            self.aggregate(condition)
        assert refused.value.code == "COLLECT_UNSUPPORTED_ONLINE_FILTER"

    @pytest.mark.parametrize(
        "condition", [transactions.category == "Food", transactions.category.like("Fo%")]
    )
    def test_a_string_filter_is_not_served(self, condition):
        # TestPreparedStatementBuilder.testStringFiltersAreExactOnMysqlAndNotServedOverRest:
        # the backend gives such a feature group no RonSQL statement.
        with pytest.raises(errors.StringFilterOnlineError) as refused:
            self.aggregate(condition)
        assert refused.value.code is None
        with pytest.raises(errors.OnlineFilterError):
            collect_statement(root_of(transactions.select(["amount"]).filter(condition).collect(3)))

    def test_a_condition_on_another_table_is_not_part_of_the_statement(self):
        query = (
            transactions.select([])
            .aggregate({"amount": ["max"]})
            .join(profiles.select(["tier"]), left_on=["cc_num"], right_on=["user_id"])
            .filter(profiles.tier == "gold")
        )

        assert aggregate_statement(root_of(query)).text.endswith("WHERE `cc_num` = ?;")


class TestChains:
    def test_one_entity_and_a_batch(self):
        # TestPreparedStatementBuilder.java:580-598
        profiles_node, served = snowflake()

        [single] = chain_statements(profiles_node, served)
        [batch] = chain_statements(profiles_node, served, grouped=True)

        assert single.text == (
            "WITH `b` AS (SELECT `region_id`, COUNT(*) AS `hw_cnt`\n"
            "FROM `profiles_1`\n"
            "WHERE `user_id` = ?\n"
            "GROUP BY `region_id`)\n"
            "SELECT `j2`.`region_name` AS `r_region_name`\n"
            "FROM `b`\n"
            "JOIN `regions_1` AS `j2` ON `j2`.`region_id` = `b`.`region_id`;"
        )
        assert batch.text == (
            "WITH `b` AS (SELECT `user_id`, `region_id`, COUNT(*) AS `hw_cnt`\n"
            "FROM `profiles_1`\n"
            "WHERE `user_id` IN (?)\n"
            "GROUP BY `user_id`, `region_id`)\n"
            "SELECT `j2`.`region_name` AS `r_region_name`, `b`.`user_id` AS `user_id`\n"
            "FROM `b`\n"
            "JOIN `regions_1` AS `j2` ON `j2`.`region_id` = `b`.`region_id`;"
        )
        assert single.slots == (Slot("user_id", "bigint", KEY),)
        assert batch.slots == (Slot("user_id", "bigint", KEYS),)
        assert (single.key_column, batch.key_column) == (None, "user_id")
        assert single.types == {"r_region_name": ColumnType("string", length=64)}
        assert batch.types["user_id"] == ColumnType("integer", bits=64)

    def test_left_joins_get_a_statement_per_joined_table(self):
        # TestPreparedStatementBuilder.java:642-659
        profiles_node, served = snowflake(nested="left", deeper="left")

        to_regions, to_countries = chain_statements(profiles_node, served)

        assert to_regions.text == (
            "WITH `b` AS (SELECT `region_id`, COUNT(*) AS `hw_cnt`\n"
            "FROM `profiles_1`\n"
            "WHERE `user_id` = ?\n"
            "GROUP BY `region_id`)\n"
            "SELECT `j2`.`region_name` AS `r_region_name`\n"
            "FROM `b`\n"
            "JOIN `regions_1` AS `j2` ON `j2`.`region_id` = `b`.`region_id`;"
        )
        assert to_countries.text == (
            "WITH `b` AS (SELECT `region_id`, COUNT(*) AS `hw_cnt`\n"
            "FROM `profiles_1`\n"
            "WHERE `user_id` = ?\n"
            "GROUP BY `region_id`)\n"
            "SELECT `j3`.`country_name` AS `c_country_name`\n"
            "FROM `b`\n"
            "JOIN `regions_1` AS `j2` ON `j2`.`region_id` = `b`.`region_id`\n"
            "JOIN `countries_1` AS `j3` ON `j3`.`country_id` = `j2`.`country_id`;"
        )

    def test_inner_joins_get_one_statement_for_all(self):
        profiles_node, served = snowflake(nested="inner", deeper="inner")

        [template] = chain_statements(profiles_node, served)

        assert template.text.endswith(
            "SELECT `j2`.`region_name` AS `r_region_name`, `j3`.`country_name` AS "
            "`c_country_name`\n"
            "FROM `b`\n"
            "JOIN `regions_1` AS `j2` ON `j2`.`region_id` = `b`.`region_id`\n"
            "JOIN `countries_1` AS `j3` ON `j3`.`country_id` = `j2`.`country_id`;"
        )

    def test_only_served_features_are_read(self):
        profiles_node, _ = snowflake(nested="left", deeper="left")

        [template] = chain_statements(profiles_node, {"c_country_name"})

        assert "SELECT `j3`.`country_name` AS `c_country_name`\n" in template.text
        assert chain_statements(profiles_node, {"tier"}) == ()

    def test_an_inner_join_is_followed_also_when_nothing_of_it_is_served(self):
        profiles_node, _ = snowflake(nested="inner", deeper="inner")

        [template] = chain_statements(profiles_node, {"r_region_name"})

        assert "SELECT `j2`.`region_name` AS `r_region_name`\n" in template.text
        assert "JOIN `countries_1` AS `j3`" in template.text

    def test_a_mix_of_inner_and_left_joins_is_refused(self):
        # TestPreparedStatementBuilder.java:661-664
        profiles_node, served = snowflake(nested="left", deeper="inner")

        with pytest.raises(errors.MixedJoinSubtreeError) as refused:
            chain_statements(profiles_node, served)
        assert refused.value.code is None

    def test_a_feature_named_as_the_key_has_no_batch_statement(self):
        # TestPreparedStatementBuilder.java:950-956
        profiles_node, served = snowflake(feature="id", prefix="user_")
        assert "user_id" in served

        assert len(chain_statements(profiles_node, served)) == 1
        with pytest.raises(errors.GroupedStatementError, match="named user_id"):
            chain_statements(profiles_node, served, grouped=True)

    def test_a_join_on_part_of_a_primary_key_is_refused(self):
        # TestPreparedStatementBuilder.java:685-690. Resolving lets such a join
        # through only when it is point-in-time and leaves out the event time.
        accounts = table(
            "accounts_1", {"id": "bigint", "at": "datetime", "owner": "bigint"}, ["id"], "at"
        )
        owners = table(
            "owners_1", {"owner": "bigint", "at": "datetime", "city": "int"}, ["owner"], "at"
        )
        cities = table(
            "cities_1",
            {"city": "int", "at": "datetime", "name": "varchar(9)"},
            ["city", "at"],
            "at",
        )
        query = accounts.select(["id"]).join(
            owners.select(["city"]).join(cities.select(["name"]), on=["city"]), on=["owner"]
        )
        resolved = resolve(query, PERSISTED)

        with pytest.raises(errors.PartialKeyHopError) as refused:
            chain_statements(resolved.node(1), {"name"})
        assert refused.value.code == "JOIN_ON_PARTIAL_PRIMARY_KEY"

    def test_tables_of_two_databases_are_refused(self):
        elsewhere = table(
            "areas_1", {"region_id": "int", "area": "int"}, ["region_id"], database="other"
        )
        query = labels.select(["label"]).join(
            profiles.select(["tier"]).join(elsewhere.select(["area"]), on=["region_id"]),
            on=["user_id"],
        )

        with pytest.raises(errors.CrossDatabaseStatementError, match="other"):
            chain_statements(resolve(query, PERSISTED).node(1), {"area"})

    def test_a_composite_key_has_no_batch_statement(self):
        pairs = table("pairs_1", {"a": "int", "b": "int", "region_id": "int"}, ["a", "b"])
        query = pairs.select(["region_id"]).join(
            pairs.select(["region_id"]).join(regions.select(["region_name"]), on=["region_id"]),
            on=["a", "b"],
            prefix="p_",
        )
        node = resolve(query, PERSISTED).node(1)

        [single] = chain_statements(node, {"region_name"})
        assert "WHERE `a` = ? AND `b` = ?\n" in single.text
        with pytest.raises(errors.GroupedStatementError):
            chain_statements(node, {"region_name"}, grouped=True)


class TestNames:
    """A statement's own names keep clear of the tables and columns it reads,
    and its result columns of each other."""

    def test_a_table_named_t_is_collected_under_another_name(self):
        # RonSQL refuses `WITH t AS (... FROM t ...)`: "CTE 't' must contain
        # at least one aggregate function".
        for name in ("t", "T"):
            history = table(name, {"id": "int", "ts": "datetime", "v": "int"}, ["id", "ts"], "ts")

            text = collect_statement(root_of(history.select(["v"]).collect(3))).text

            assert text == (
                f"WITH t1 AS (SELECT `id`, `ts`, `v` FROM `{name}` WHERE `id` = ? "
                "ORDER BY `ts` DESC LIMIT 3) SELECT `id`, `ts`, `v` FROM t1;"
            )

    def chain(self, root_name="profiles_1", nested_name="regions_1", hop="region_id"):
        root = table(root_name, {"user_id": "bigint", hop: "int", "tier": "int"}, ["user_id"])
        nested = table(nested_name, {hop: "int", "region_name": "varchar(8)"}, [hop])
        query = labels.select(["label"]).join(
            root.select(["tier"]).join(nested.select(["region_name"]), on=[hop]), on=["user_id"]
        )
        [template] = chain_statements(resolve(query, PERSISTED).node(1), {"region_name"})
        return template.text

    def test_a_joined_table_named_b_does_not_meet_a_first_step_of_its_name(self):
        # RonSQL looks `b` up among the statement's own names first: the join
        # would be to the first step, which it refuses.
        text = self.chain(nested_name="b")

        assert text.startswith("WITH `b1` AS (SELECT `region_id`, COUNT(*) AS `hw_cnt`\n")
        assert text.endswith("FROM `b1`\nJOIN `b` AS `j2` ON `j2`.`region_id` = `b1`.`region_id`;")
        assert "WITH `b1` AS (" in self.chain(root_name="B")
        assert "WITH `b2` AS (" in self.chain(root_name="b", nested_name="b1")

    def test_a_join_column_named_as_the_count_gets_another_name_for_the_count(self):
        text = self.chain(hop="hw_cnt")

        assert text.startswith("WITH `b` AS (SELECT `hw_cnt`, COUNT(*) AS `hw_cnt1`\n")

    def test_an_aggregate_named_as_the_key_has_no_batch_statement(self):
        # RonSQL refuses "Two SELECT outputs are named `count`".
        counted = table(
            "counted_1", {"count": "int", "ts": "datetime", "n": "int"}, ["count", "ts"], "ts"
        )
        node = root_of(counted.select([]).aggregate({"*": ["count"]}))

        assert aggregate_statement(node).text == (
            "SELECT COUNT(*) AS `count` FROM `counted_1` WHERE `count` = ?;"
        )
        with pytest.raises(errors.GroupedStatementError, match="named count"):
            aggregate_statement(node, grouped=True)


class TestColumnTypes:
    """RonSQL neither returns nor aggregates a TEXT, BLOB or BIT column."""

    noted = table(
        "noted_1",
        {
            "id": "int",
            "ts": "datetime",
            "n": "int",
            "note": "text",
            "raw": "blob",
            "flags": "bit(8)",
            "small": "varbinary(8)",
        },
        ["id", "ts"],
        "ts",
    )

    def test_a_text_column_cannot_be_collected(self):
        with pytest.raises(errors.UnservableError, match="column note of table noted_1 is a TEXT"):
            collect_statement(root_of(self.noted.select(["note"]).collect(2)))

    @pytest.mark.parametrize(
        ("spec", "kind"),
        [({"note": ["max"]}, "TEXT"), ({"raw": ["count"]}, "BLOB"), ({"flags": ["count"]}, "BIT")],
    )
    def test_such_a_column_cannot_be_aggregated(self, spec, kind):
        node = root_of(self.noted.select([]).aggregate(spec))

        with pytest.raises(errors.UnservableError, match=f"is a {kind} column"):
            aggregate_statement(node)
        assert aggregate_statement(root_of(self.noted.select([]).aggregate({"small": ["count"]})))

    @pytest.mark.parametrize(
        ("column", "kind"), [("note", "TEXT"), ("raw", "BLOB"), ("flags", "BIT")]
    )
    def test_such_a_column_cannot_be_read_under_a_join(self, column, kind):
        extra = table(
            "extra_1",
            {"region_id": "int", column: self.noted.schema.column(column).type},
            ["region_id"],
        )
        query = labels.select(["label"]).join(
            profiles.select(["tier"]).join(extra.select([column]), on=["region_id"]),
            on=["user_id"],
        )
        node = resolve(query, PERSISTED).node(1)

        with pytest.raises(
            errors.UnservableError, match=f"column {column} of table extra_1 is a {kind}"
        ):
            chain_statements(node, {column})
        assert chain_statements(node, {"tier"}) == ()


class TestKeys:
    def test_a_binary_key_cannot_be_written_into_a_statement(self):
        hashed = table(
            "hashed_1", {"id": "varbinary(16)", "ts": "datetime", "n": "int"}, ["id", "ts"], "ts"
        )
        with pytest.raises(errors.UnservableKeyError, match="binary"):
            aggregate_statement(root_of(hashed.select([]).aggregate({"n": ["sum"]})))


class TestBind:
    """Ported from TestRonsqlTemplateSubstitution, TestRonsqlAggregateWindow,
    TestRonsqlSchemaTypedLiterals and TestRonsqlPlaceholderAwareness of
    hopsworks-api's tests/core/test_vector_server_ronsql.py."""

    NOW = datetime(2026, 6, 21, 12, 0, 0, 250000, tzinfo=timezone.utc)

    def collect(self, key="cc_num"):
        named = table(
            "named_1",
            {"user_name": "varchar(64)", "event_time": "datetime", "amount": "int"},
            ["user_name", "event_time"],
            "event_time",
        )
        source = named if key == "user_name" else transactions
        return collect_statement(root_of(source.select(["amount"]).collect(100)))

    def test_the_key_is_filled_in(self):
        statement = bind(self.collect(), [7])

        assert "`cc_num` = 7 " in statement
        assert "?" not in statement

    def test_a_statement_needs_every_key(self):
        with pytest.raises(ValueError, match="takes 1 key values, not 0"):
            bind(self.collect(), [])
        with pytest.raises(ValueError, match="takes 1 key values, not 2"):
            bind(self.collect(), [7, 8])

    def test_a_string_key_is_quoted_and_cannot_end_its_literal(self):
        statement = bind(self.collect("user_name"), ["a'; DROP TABLE x; --"])

        assert "`user_name` = 'a''; DROP TABLE x; --' ORDER BY" in statement

    def test_a_question_mark_in_a_value_is_not_a_slot(self):
        statement = bind(self.collect("user_name"), ["who?"])

        assert "`user_name` = 'who?' ORDER BY" in statement

    def test_the_literal_follows_the_type_of_the_key_column(self):
        assert "`cc_num` = 7 " in bind(self.collect(), ["7"])
        assert "`user_name` = '7' " in bind(self.collect("user_name"), [7])
        with pytest.raises(errors.LiteralError):
            bind(self.collect(), ["seven"])
        with pytest.raises(errors.LiteralError, match="longer than 1024"):
            bind(self.collect("user_name"), ["x" * 1025])
        with pytest.raises(errors.LiteralError, match="backslash"):
            bind(self.collect("user_name"), ["DOMAIN\\user"])

    def test_the_window_starts_at_the_time_of_the_read_less_the_window(self):
        spend = transactions.select([]).aggregate({"amount": ["sum"]}, window=3600)
        template = aggregate_statement(root_of(spend))

        statement = bind(template, [7], self.NOW)

        assert statement.endswith(
            "WHERE `cc_num` = 7 AND `event_time` >= '2026-06-21 11:00:00.250000';"
        )
        with pytest.raises(ValueError, match="needs the time of the read"):
            bind(template, [7])

    def test_the_time_of_the_read_is_taken_in_utc(self):
        spend = transactions.select([]).aggregate({"amount": ["sum"]}, window=60)
        template = aggregate_statement(root_of(spend))
        east = datetime(2026, 6, 21, 14, 0, tzinfo=timezone(timedelta(hours=2)))

        assert bind(template, [7], east).endswith("`event_time` >= '2026-06-21 11:59:00';")

    def test_a_batch_fills_the_list_and_the_window(self):
        spend = transactions.select([]).aggregate({"amount": ["sum"]}, window=3600)
        template = aggregate_statement(root_of(spend), grouped=True)

        [statement] = bind_batch(template, [7, "8", Decimal(9)], self.NOW)

        assert statement == (
            "SELECT `cc_num`, SUM(`amount`) AS `amount_sum` FROM `transactions_1` WHERE `cc_num` "
            "IN (7, 8, 9) AND `event_time` >= '2026-06-21 11:00:00.250000' GROUP BY `cc_num`;"
        )
        assert bind(template, [[7, 8]], self.NOW) == bind_batch(template, [7, 8], self.NOW)[0]

    def test_a_long_list_is_split(self):
        # test_batch_in_list_is_chunked
        template = aggregate_statement(
            root_of(transactions.select([]).aggregate({"amount": ["sum"]})), grouped=True
        )

        statements = bind_batch(template, range(600))

        assert [statement.count(",") for statement in statements] == [256, 256, 88]
        assert " IN (0, 1, 2, " in statements[0]
        assert " IN (512, 513, " in statements[2]
        assert bind_batch(template, []) == []

    def test_the_split_counts_the_bytes_of_the_keys(self):
        # test_chunking_is_byte_aware and test_the_in_list_byte_cap_counts_utf8_bytes
        template = Template("fs", ("SELECT 1 WHERE `k` IN (", ");"), (Slot("k", "string", KEYS),))
        ascii_keys = ["k" * 1000 + str(number) for number in range(100)]
        wide_keys = ["é" * 500 + str(number) for number in range(100)]

        for keys in (ascii_keys, wide_keys):
            statements = bind_batch(template, keys)
            assert len(statements) > 1
            assert all(len(s.encode()) < ronsql.IN_MAX_BYTES + 1100 for s in statements)
            assert sum(statement.count("',") + 1 for statement in statements) == 100

    def test_a_template_of_one_entity_has_no_batch(self):
        with pytest.raises(ValueError, match="of one entity"):
            bind_batch(self.collect(), [1, 2])


@pytest.fixture
def limits_of_the_cases(monkeypatch):
    monkeypatch.setattr(validate, "MAX_COLLECT_N", 50)
    monkeypatch.setattr(validate, "MAX_COLLECT_CELLS", 100)


# Cases of which hops does not give what the backend's export expects, and why.
ON_PURPOSE = {
    # The export predates the rule: PreparedStatementBuilder at the head of the
    # branch gives a feature group with a string filter no RonSQL statement
    # (restServable, lines 348-350 and 383), and hops refuses the view.
    "filter_like": errors.StringFilterOnlineError,
    # Refused when the query is resolved, and without the backend's code: no
    # statement of any dialect takes a string with a backslash or a control
    # character.
    "filter_backslash_rejected": errors.LiteralError,
    "filter_control_rejected": errors.LiteralError,
}
# Why the backend gives these nested joins no statements, as hops says it.
GATED = {
    "snowflake_mixed_gated": errors.MixedJoinSubtreeError,
    "snowflake_cross_store_gated": errors.CrossDatabaseStatementError,
}


def served_names(case, resolved):
    """The features a statement of the case's options returns. Ported from
    PreparedStatementBuilder.getTrainingDatasetFeatures."""
    options = case["options"]
    names = set()
    for join in case["joins"]:
        node = resolved.node(join["index"])
        for feature, output in zip(join["features"], node.outputs):
            if options["inferenceHelpers"]:
                serve = feature["inferenceHelper"]
            else:
                with_helpers = options["logging"] or options["vectorWithHelpers"]
                serve = not (
                    feature["label"]
                    or feature["trainingHelper"]
                    or (feature["inferenceHelper"] and not with_helpers)
                )
            if serve:
                names.add(output.name)
    return names


def one_line(template):
    # The export is of a commit that printed a statement with joins on one
    # line; the head of the branch breaks it before each clause.
    return template.text.replace("\n", " ")


@pytest.mark.usefixtures("limits_of_the_cases")
class TestBackendCases:
    """The statements of the backend's exported cases. Of a case's statements
    only those RonSQL serves are compared: a `queryOnline` is for the MySQL
    protocol, which hops does not speak."""

    def test_every_case_is_looked_at(self):
        assert len(JOIN_CASES) + len(DEFINITION_CASES) == 45
        assert set(ON_PURPOSE) | set(GATED) <= set(JOIN_CASES)

    @pytest.mark.parametrize("name", DEFINITION_CASES)
    def test_definition(self, name):
        case = backend_case(name)
        definition = case["definition"]
        source = backend_tables(case)[definition["fg"]]

        def statement():
            query = source.select(definition["sourceFeatures"])
            if definition["collectN"] is not None:
                query.collect(
                    definition["collectN"],
                    order_by=definition["orderBy"],
                    ascending=definition["ascending"],
                )
            if definition["aggregate"]:
                query.aggregate(definition["aggregate"], window=definition["window"])
            node = resolve(query, PERSISTED).root
            make = collect_statement if node.collect is not None else aggregate_statement
            return make(node)

        if case["expectedError"] is None:
            assert [slot.column for slot in statement().slots if slot.role == KEY] == ["entity_id"]
        else:
            with pytest.raises(errors.QueryError) as refused:
                statement()
            assert refused.value.code == case["expectedError"]

    @pytest.mark.parametrize("name", sorted(ON_PURPOSE))
    def test_different_on_purpose(self, name):
        case = backend_case(name)

        def statement():
            query, root_prefix = backend_query(case)
            resolved = resolve(
                query, PERSISTED, root_prefix=root_prefix, name_of=feature_group_name
            )
            return aggregate_statement(resolved.root)

        with pytest.raises(ON_PURPOSE[name]):
            statement()

    def test_a_filter_with_or_is_refused_with_the_backends_code(self):
        # The case states only that the filters hold an OR, without its operands.
        case = backend_case("filter_or_rejected")
        events = backend_tables(case)[1]
        query = events.select([]).aggregate(case["joins"][0]["aggregate"])
        query.filter((events.amount > 1) | (events.fee > 1))

        with pytest.raises(errors.FilterUnderOrError) as refused:
            aggregate_statement(resolve(query, PERSISTED, root_prefix="f_").root)
        assert refused.value.code == case["expectedError"]

    def test_a_join_on_part_of_a_key_is_refused_with_the_backends_code(self):
        case = backend_case("snowflake_partial_key")
        query, root_prefix = backend_query(case)

        with pytest.raises(errors.QueryError) as refused:
            resolve(query, PERSISTED, root_prefix=root_prefix, name_of=feature_group_name)
        assert refused.value.code == case["expectedError"] == errors.PartialKeyHopError.code

    @pytest.mark.parametrize(
        "name",
        [
            name
            for name in JOIN_CASES
            if name not in ON_PURPOSE
            and name not in ("filter_or_rejected", "snowflake_partial_key")
        ],
    )
    def test_statements(self, name):
        case = backend_case(name)
        assert case["expectedError"] is None
        query, root_prefix = backend_query(case)
        resolved = resolve(query, PERSISTED, root_prefix=root_prefix, name_of=feature_group_name)
        served = served_names(case, resolved)
        batch = case["options"]["batch"]
        compared = 0

        for expected in case["expected"]["statements"]:
            node = resolved.node(expected["preparedStatementIndex"])
            keys = [parameter["name"] for parameter in expected["preparedStatementParameters"]]
            templates = None
            if node.aggregate is not None:
                prefix = node.prefix or ""
                assert expected["aggregateFeatureNames"] == [
                    prefix + output.name for output in node.aggregate.outputs
                ]
                assert expected["aggregateWindow"] == node.aggregate.window_seconds
                if expected["queryRonsql"] is None:
                    # A batch of a composite key: the backend has no statement
                    # for it either and its client reads entity by entity.
                    assert batch and len(keys) > 1
                    with pytest.raises(errors.GroupedStatementError):
                        aggregate_statement(node, grouped=True)
                    assert [slot.column for slot in aggregate_statement(node).slots] == keys
                else:
                    template = aggregate_statement(node, grouped=batch)
                    assert template.text == expected["queryRonsql"]
                    assert template.window_seconds == expected["aggregateWindow"]
                    templates = [template]
            elif node.collect is not None:
                template = collect_statement(node)
                assert expected["collectFeatureName"] == node.collect.output_name
                assert expected["collectSourceFeatures"] == list(template.types)
                assert expected["collectN"] == node.collect.n
                assert expected["collectOrderBy"] == node.collect.order_by.name
                assert expected["collectAscending"] == node.collect.ascending
                if batch:
                    # Neither has a statement for the rows of several entities.
                    assert expected["queryRonsql"] is None
                else:
                    assert template.text == expected["queryRonsql"]
                    templates = [template]
            elif expected["snowflakeTemplate"]:
                if expected["snowflakeTemplates"] is None:
                    with pytest.raises(GATED[name]):
                        chain_statements(node, served, grouped=batch)
                else:
                    templates = list(chain_statements(node, served, grouped=batch))
                    assert [one_line(t) for t in templates] == expected["snowflakeTemplates"]
            else:
                assert expected["queryRonsql"] is None

            for template in templates or ():
                compared += 1
                assert template.database == expected["ronsqlDatabase"]
                assert [s.column for s in template.slots if s.role != WINDOW] == keys
                if batch:
                    assert [s.role for s in template.slots if s.role != WINDOW] == [KEYS]
                    assert template.key_column == keys[0]

        assert compared == case["expectedTemplates"]
