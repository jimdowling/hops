# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""The relation an offline statement reads for a table: the table itself in
mirror mode, the newest row of each primary key without the deleted keys in
append mode."""

from dataclasses import replace
from datetime import datetime
from decimal import Decimal

import duckdb
import pyarrow as pa
import pytest

import hops
from hops.errors import QueryError
from hops.offline import TableOffline
from hops.resolve import resolve
from hops.schema import ColumnType, Ring, TableSchema
from hops.sql.dialect import DUCKDB, SPARK
from hops.sql.naming import APPEND, MIRROR, PlainNaming, Relation
from hops.sql.offline import generate
from hops.sql.source import LAKESYNC_COLUMNS, node_columns, source_relation
from offline_cases import append_table, change, current_rows, mirror_table, rows_of, table

tx = table(
    "shop",
    "transactions",
    {"user_id": "bigint", "ts": "datetime(6)", "amount": "decimal(10,2)", "note": "varchar(32)"},
    ["user_id", "ts"],
    event_time="ts",
)
APPENDED = PlainNaming(
    {("shop", "transactions"): Relation(("lake", "shop", "transactions"), APPEND)}
)
MIRRORED = PlainNaming(
    {("shop", "transactions"): Relation(("lake", "shop", "transactions"), MIRROR)}
)


class TestStatements:
    def test_a_mirror_table_is_read_as_it_is(self):
        assert source_relation(tx, ["amount"], DUCKDB, MIRRORED) == '"lake"."shop"."transactions"'
        assert source_relation(tx, ["amount"], SPARK, MIRRORED) == "`lake`.`shop`.`transactions`"

    def test_duckdb_reads_the_newest_row_of_each_key_with_qualify(self):
        assert source_relation(tx, ["note", "user_id", "amount"], DUCKDB, APPENDED) == (
            '(SELECT "user_id", "amount", "note"\n'
            'FROM "lake"."shop"."transactions"\n'
            'QUALIFY ROW_NUMBER() OVER (PARTITION BY "user_id", "ts" '
            'ORDER BY "_gci" DESC, "_seq" DESC) = 1 AND "_op" <> \'D\')'
        )

    def test_spark_ranks_in_a_subquery(self):
        assert source_relation(tx, ["user_id", "amount"], SPARK, APPENDED) == (
            "(SELECT `user_id`, `amount`\n"
            "FROM (SELECT `user_id`, `amount`, `_op`, ROW_NUMBER() OVER (PARTITION BY `user_id`, `ts` "
            "ORDER BY `_gci` DESC, `_seq` DESC) hopsworks_source_rank\n"
            "FROM `lake`.`shop`.`transactions`) hopsworks_source\n"
            "WHERE hopsworks_source_rank = 1 AND `_op` <> 'D')"
        )

    def test_without_columns_the_key_is_read(self):
        assert source_relation(tx, [], DUCKDB, APPENDED).startswith('(SELECT "user_id", "ts"\n')

    def test_the_statement_reads_it_under_the_alias_of_the_node(self):
        query = resolve(tx.select(["amount"]).filter(tx.note == "x"))

        assert generate(query, "duckdb", APPENDED) == (
            'SELECT "fg0"."amount" AS "amount"\n'
            'FROM (SELECT "amount", "note"\n'
            'FROM "lake"."shop"."transactions"\n'
            'QUALIFY ROW_NUMBER() OVER (PARTITION BY "user_id", "ts" '
            'ORDER BY "_gci" DESC, "_seq" DESC) = 1 AND "_op" <> \'D\') AS "fg0"\n'
            'WHERE "fg0"."note" = \'x\''
        )

    def test_a_ring_buffer_table_is_refused(self):
        ring = hops.Table.declare(
            "shop",
            "recent",
            {"user_id": "bigint", "slot": "int", "meta": "varbinary(8)", "amount": "int"},
            ["user_id", "slot"],
            ring=Ring(100, "slot", "meta"),
        )
        naming = PlainNaming({("shop", "recent"): ("recent",)})

        with pytest.raises(QueryError, match="shop.recent is a ring buffer"):
            generate(resolve(ring.select(["amount"])), "duckdb", naming)

    def test_the_columns_lakesync_adds(self):
        assert LAKESYNC_COLUMNS == (
            "_op",
            "_gci",
            "_seq",
            "_capture_ts",
            "_ingestion_ts",
            "_batch_id",
        )


class TestColumnsRead:
    customers = table(
        "shop",
        "customers",
        {"user_id": "bigint", "country": "varchar(2)", "tier": "int", "updated": "datetime"},
        ["user_id"],
        event_time="updated",
    )
    plain = table("shop", "plain", {"user_id": "bigint", "x": "int", "y": "int"}, ["user_id"])

    def test_features_join_keys_and_filtered_columns(self):
        plain, customers = self.plain, self.customers
        query = resolve(
            plain.select(["x"])
            .join(customers.select(["country"]), on=["user_id"])
            .filter(customers.tier > 1)
        )

        assert node_columns(query) == {0: ("user_id", "x"), 1: ("user_id", "country", "tier")}

    def test_event_times_of_a_point_in_time_query(self):
        query = resolve(tx.select(["amount"]).join(self.customers.select(["tier"]), on=["user_id"]))

        assert query.point_in_time
        assert node_columns(query) == {
            0: ("user_id", "ts", "amount"),
            1: ("user_id", "tier", "updated"),
        }

    def test_what_a_collect_and_an_aggregate_fold(self):
        collected = resolve(tx.select(["amount"]).collect(2))
        summed = resolve(tx.select(["note"]).aggregate({"note": ["count"], "amount": ["sum"]}))

        assert node_columns(collected) == {0: ("user_id", "ts", "amount")}
        assert node_columns(summed) == {0: ("user_id", "ts", "amount", "note")}

    def test_a_projection_reads_fewer_columns(self):
        query = resolve(self.plain.select(["x", "y"]))

        assert node_columns(replace(query, features=query.features[:1])) == {0: ("x",)}
        assert node_columns(query, {0: ["user_id"]}) == {0: ("user_id", "x", "y")}


T1, T2, T3 = (datetime(2026, 1, day, 8, 30) for day in (1, 2, 3))
FIELDS = {
    "user_id": pa.int64(),
    "ts": pa.timestamp("us"),
    "amount": pa.decimal128(10, 2),
    "note": pa.string(),
}


def tx_change(op, gci, seq, user_id, ts, amount, note=None):
    return change(op, gci, seq, user_id=user_id, ts=ts, amount=Decimal(amount), note=note)


CHANGES = [
    # Inserted and never touched.
    tx_change("I", 10, 0, 1, T1, "10.00", "kept"),
    # Updated twice in one checkpoint and once in a later one.
    tx_change("I", 10, 1, 1, T2, "20.00", "first"),
    tx_change("U", 11, 0, 1, T2, "21.00", "second"),
    tx_change("U", 11, 1, 1, T2, "22.00", "third"),
    tx_change("U", 12, 0, 1, T2, "23.00", None),
    # Inserted and deleted: the delete row holds the row as it was.
    tx_change("I", 10, 2, 2, T1, "30.00", "gone"),
    tx_change("D", 13, 0, 2, T1, "30.00", "gone"),
    # Deleted and inserted again.
    tx_change("I", 10, 3, 2, T2, "40.00", "old"),
    tx_change("D", 11, 2, 2, T2, "40.00", "old"),
    tx_change("I", 14, 0, 2, T2, "41.00", "again"),
    # Read back from RonDB after changes were missed.
    tx_change("I", 10, 4, 3, T1, "50.00", "before the gap"),
    tx_change("R", 15, 0, 3, T1, "55.00", "read back"),
    # Only ever read back.
    tx_change("R", 15, 1, 3, T3, "60.00", "found"),
    # The newest change stands first in the file.
    tx_change("U", 16, 0, 4, T1, "71.00", "new"),
    tx_change("I", 12, 1, 4, T1, "70.00", "old"),
    # Two rows of one entity with one amount, and a deleted key between them.
    tx_change("I", 12, 2, 4, T2, "71.00", "same amount"),
    tx_change("I", 12, 3, 4, T3, "1.00", "deleted in its own checkpoint"),
    tx_change("D", 12, 4, 4, T3, "1.00", "deleted in its own checkpoint"),
]


@pytest.fixture(scope="module")
def con():
    connection = duckdb.connect()
    connection.execute("SET TimeZone = 'UTC'")
    connection.register("transactions_changes", append_table(FIELDS, CHANGES))
    yield connection
    connection.close()


LOCAL = PlainNaming({("shop", "transactions"): Relation(("transactions_changes",), APPEND)})
# The form Spark is given, spelled so that DuckDB runs it.
RANKED_IN_A_SUBQUERY = replace(DUCKDB, qualify=False)


class TestExecuted:
    expected = current_rows(CHANGES, ["user_id", "ts"])

    def read(self, con, dialect, columns):
        relation = source_relation(tx, columns, dialect, LOCAL)
        return con.sql(f"SELECT * FROM {relation} AS t").to_arrow_table()

    def test_what_the_changes_leave(self):
        assert sorted((row["user_id"], row["ts"], row["note"]) for row in self.expected) == [
            (1, T1, "kept"),
            (1, T2, None),
            (2, T2, "again"),
            (3, T1, "read back"),
            (3, T3, "found"),
            (4, T1, "new"),
            (4, T2, "same amount"),
        ]

    @pytest.mark.parametrize("dialect", [DUCKDB, RANKED_IN_A_SUBQUERY], ids=["qualify", "subquery"])
    def test_the_newest_row_of_each_key_without_deleted_keys(self, con, dialect):
        result = self.read(con, dialect, ["user_id", "ts", "amount", "note"])

        assert result.column_names == ["user_id", "ts", "amount", "note"]
        assert rows_of(result) == sorted(
            ((row["user_id"], row["ts"], row["amount"], row["note"]) for row in self.expected),
            key=lambda row: tuple((value is None, str(value)) for value in row),
        )

    @pytest.mark.parametrize("dialect", [DUCKDB, RANKED_IN_A_SUBQUERY], ids=["qualify", "subquery"])
    def test_a_projection_keeps_every_key(self, con, dialect):
        result = self.read(con, dialect, ["note"])

        assert result.column_names == ["note"]
        assert sorted(str(note) for (note,) in rows_of(result)) == sorted(
            str(row["note"]) for row in self.expected
        )

    def test_a_statement_over_the_relation(self, con):
        query = resolve(tx.select(["user_id", "note"]).filter(tx.amount >= 55))
        result = con.sql(generate(query, "duckdb", LOCAL)).to_arrow_table()

        assert rows_of(result) == [(3, "found"), (3, "read back"), (4, "new"), (4, "same amount")]

    def test_a_column_named_like_the_rank_of_the_subquery(self, con):
        # A table can have a column of the name the generator would take.
        ranked = table("shop", "ranked", {"id": "bigint", "hopsworks_source_rank": "int"}, ["id"])
        con.register(
            "ranked_changes",
            append_table(
                {"id": pa.int64(), "hopsworks_source_rank": pa.int32()},
                [
                    change("I", 1, 0, id=1, hopsworks_source_rank=7),
                    change("U", 2, 0, id=1, hopsworks_source_rank=8),
                    change("I", 2, 1, id=2, hopsworks_source_rank=1),
                ],
            ),
        )
        naming = PlainNaming({("shop", "ranked"): Relation(("ranked_changes",), APPEND)})
        query = resolve(ranked.select(["id", "hopsworks_source_rank"]))

        for dialect in (DUCKDB, RANKED_IN_A_SUBQUERY):
            result = con.sql(generate(query, dialect, naming)).to_arrow_table()
            assert rows_of(result) == [(1, 8), (2, 1)]
        relation = source_relation(ranked, ["hopsworks_source_rank"], SPARK, naming)
        assert ") hopsworks_source_rank_\nFROM" in relation
        assert relation.endswith("WHERE hopsworks_source_rank_ = 1 AND `_op` <> 'D')")

    @pytest.mark.parametrize("mode", [MIRROR, APPEND])
    def test_a_table_without_a_snapshot_gives_no_rows(self, con, mode):
        # Whatever is committed to it after it was looked up: here it has rows.
        naming = PlainNaming(
            {("shop", "transactions"): Relation(("transactions_changes",), mode, empty=True)}
        )
        relation = source_relation(tx, ["user_id", "note"], DUCKDB, naming)

        assert relation == ('(SELECT "user_id", "note"\nFROM "transactions_changes"\nWHERE 1 = 0)')
        result = con.sql(f"SELECT * FROM {relation} AS t").to_arrow_table()
        assert (result.column_names, result.num_rows) == (["user_id", "note"], 0)

    def test_a_mirror_table_gives_its_rows(self, con):
        rows = [{"user_id": 1, "ts": T1, "amount": Decimal("1.50"), "note": "a"}]
        con.register("transactions_mirror", mirror_table(FIELDS, rows))
        naming = PlainNaming({("shop", "transactions"): ("transactions_mirror",)})
        result = con.sql(generate(resolve(tx.select(["user_id", "note"])), "duckdb", naming))

        assert result.fetchall() == [(1, "a")]


class TestTextKeys:
    """A string key under a collation in which two different strings are equal."""

    def named(self, name, collation):
        return hops.Table(
            TableSchema.declare(
                "shop",
                name,
                {
                    "name": ColumnType("string", length=16, collation=collation),
                    "ts": "datetime(6)",
                    "amount": "int",
                },
                ["name", "ts"],
            ),
            event_time="ts",
        )

    def lake(self, mode):
        columns = {"name": [], "ts": [], "amount": [], "_op": [], "_gci": [], "_seq": []}
        rows = pa.table({name: pa.array([], pa.string()) for name in columns})
        return TableOffline({("shop", name): (rows, mode) for name in ("spend", "people")})

    @pytest.mark.parametrize(
        ("collation", "refused"),
        [("utf8mb4_0900_ai_ci", True), ("utf8mb4_bin", True), ("utf8mb4_0900_bin", False)]
        + [("", False)],
    )
    def test_what_groups_joins_and_ranks_by_it(self, collation, refused):
        spend, people = self.named("spend", collation), self.named("people", collation)
        plain = spend.select(["amount"])
        grouped = spend.select([]).aggregate({"amount": ["sum"]})
        joined = spend.select(["amount"]).join(people.select(["amount"]), on=["name"], prefix="p_")
        for query, mode in ((plain, APPEND), (grouped, MIRROR), (joined, MIRROR)):
            offline = self.lake(mode)
            naming = offline.naming([spend, people])
            if refused:
                with pytest.raises(QueryError, match=f"has the collation {collation}"):
                    generate(resolve(query), "duckdb", naming)
            else:
                generate(resolve(query), "duckdb", naming)
        # The rows of a mirror-mode table are read as they are.
        generate(resolve(plain), "duckdb", self.lake(MIRROR).naming([spend]))
