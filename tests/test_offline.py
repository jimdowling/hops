# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""`hops.offline`: the object a feature view reads its offline tables through.

`TableOffline` runs for real on an in-process DuckDB. `CatalogOffline` needs an
Iceberg catalog to read; here it talks to a stand-in for the DuckDB connection,
which shows what it sends when it attaches and how it reads a table's mode and
snapshot. `tests/integration/offline_check.py` reads a real catalog.
"""

import importlib
from datetime import datetime, timezone
from decimal import Decimal

import duckdb
import pyarrow as pa
import pytest

import hops
from hops.errors import LiteralError, QueryError
from hops.offline import CatalogOffline, Offline, TableOffline
from hops.resolve import resolve
from hops.sql.naming import APPEND, MIRROR, Relation
from offline_cases import append_table, change, mirror_table, rows_of, table

accounts = table(
    "shop",
    "accounts",
    {"id": "bigint", "owner": "varchar(32)", "balance": "decimal(12,2)", "seen": "timestamp(6)"},
    ["id"],
)
owners = table("shop", "owners", {"owner": "varchar(32)", "tier": "int"}, ["owner"])
ACCOUNT_FIELDS = {
    "id": pa.int64(),
    "owner": pa.string(),
    "balance": pa.decimal128(12, 2),
    # A RonDB TIMESTAMP column is a timestamp with time zone in Iceberg.
    "seen": pa.timestamp("us", tz="UTC"),
}


def seen(hour):
    return datetime(2026, 1, 1, hour, tzinfo=timezone.utc)


ACCOUNT_CHANGES = [
    change("I", 1, 0, id=1, owner="ann", balance=Decimal("10.00"), seen=seen(1)),
    change("I", 1, 1, id=2, owner="bob", balance=Decimal("20.00"), seen=seen(2)),
    change("U", 2, 0, id=1, owner="ann", balance=Decimal("15.50"), seen=seen(3)),
    change("I", 2, 1, id=3, owner="cy", balance=None, seen=seen(4)),
    change("D", 3, 0, id=2, owner="bob", balance=Decimal("20.00"), seen=seen(2)),
]
OWNER_ROWS = [{"owner": "ann", "tier": 1}, {"owner": "cy", "tier": 2}]


def lake():
    return TableOffline(
        {
            ("shop", "accounts"): append_table(ACCOUNT_FIELDS, ACCOUNT_CHANGES),
            ("shop", "owners"): mirror_table(
                {"owner": pa.string(), "tier": pa.int32()}, OWNER_ROWS
            ),
        }
    )


class TestTableOffline:
    def test_the_mode_is_told_from_the_columns(self):
        offline = lake()

        assert offline.relation(accounts).mode == APPEND
        assert offline.relation(owners).mode == MIRROR
        assert offline.relation(accounts).snapshot is None

    def test_the_mode_can_be_given(self):
        changes = append_table(ACCOUNT_FIELDS, ACCOUNT_CHANGES)
        offline = TableOffline({("shop", "accounts"): (changes, "mirror")})

        assert offline.relation(accounts).mode == MIRROR
        # Read as it is, every change is a row.
        assert offline.read(resolve(accounts.select(["id"]))).num_rows == len(ACCOUNT_CHANGES)

    def test_read_gives_the_rows_rondb_holds_as_arrow(self):
        offline = lake()
        result = offline.read(resolve(accounts.select(["id", "owner", "balance"])))

        assert isinstance(result, pa.Table)
        assert result.column_names == ["id", "owner", "balance"]
        assert rows_of(result) == [(1, "ann", Decimal("15.50")), (3, "cy", None)]
        assert offline.snapshots == {("shop", "accounts"): None}

    def test_read_of_a_join_and_only_some_features(self):
        offline = lake()
        query = resolve(
            accounts.select(["id", "balance"]).join(owners.select(["tier"]), on=["owner"])
        )

        assert rows_of(offline.read(query, features=["id", "tier"])) == [(1, 1), (3, 2)]
        assert offline.snapshots == {("shop", "accounts"): None, ("shop", "owners"): None}

    def test_a_duckdb_relation_can_be_given(self):
        source = duckdb.connect()
        relation = source.sql("SELECT 7::BIGINT AS id, 'dee' AS owner")
        offline = TableOffline({("shop", "accounts"): relation})

        assert offline.read(resolve(accounts.select(["id", "owner"]))).to_pylist() == [
            {"id": 7, "owner": "dee"}
        ]

    def test_the_session_is_in_utc(self):
        offline = lake()

        assert offline.execute("SELECT current_setting('TimeZone') AS zone").to_pylist() == [
            {"zone": "UTC"}
        ]

    def test_a_timestamp_literal_meets_a_column_with_time_zone_in_utc(self):
        offline = lake()
        query = resolve(accounts.select(["id"]).filter(accounts.seen >= datetime(2026, 1, 1, 3)))

        assert rows_of(offline.read(query)) == [(1,), (3,)]
        # A bound of the read is such a literal too.
        events = table(
            "shop", "accounts", {"id": "bigint", "seen": "timestamp(6)"}, ["id"], event_time="seen"
        )
        bounded = offline.read(
            resolve(events.select(["id"])), start_time=seen(3), end_time="2026-01-01 04:00:00"
        )
        assert rows_of(bounded) == [(1,)]

    def test_a_table_that_was_not_given(self):
        other = table("shop", "other", {"id": "bigint"}, ["id"])

        with pytest.raises(QueryError, match="no offline table was given for shop.other"):
            lake().read(resolve(other.select(["id"])))

    def test_close_and_read_again(self):
        offline = lake()
        offline.read(resolve(owners.select(["tier"])))
        offline.close()

        assert rows_of(offline.read(resolve(owners.select(["tier"])))) == [(1,), (2,)]

    def test_naming_for_a_statement(self):
        offline = lake()
        naming = offline.naming([accounts, owners])

        assert naming.relation(owners) == offline.relation(owners)
        assert isinstance(offline, Offline)


class Answer:
    def __init__(self, rows):
        self.rows = rows

    def fetchall(self):
        return self.rows


class StandIn:
    """Stands in for a DuckDB connection: records what is executed and answers
    the questions `CatalogOffline.relation` asks. `properties` has those of a
    table by its name, and None stands for a DuckDB that cannot read them.
    The snapshots of a table are in the order of their sequence numbers;
    `current` has the one its main branch is at when that is not the last.
    `refs` is false for a DuckDB without iceberg_refs."""

    class CatalogException(Exception):
        pass

    def __init__(self, tables):
        self.tables = tables
        self.properties = {}
        self.current = {}
        self.refs = True
        self.executed = []
        self.asked = []

    def connect(self):
        return self

    def execute(self, statement, parameters=None):
        self.executed.append((statement, parameters))

    def sql(self, statement):
        self.asked.append(statement)
        if "iceberg_table_properties" in statement:
            if self.properties is None:
                raise self.CatalogException("Table Function does not exist!")
            found = next((p for name, p in self.properties.items() if name in statement), {})
            return Answer(list(found.items()))
        if "duckdb_functions()" in statement:
            return Answer([(1,)] if self.refs else [])
        for name, (columns, snapshots) in self.tables.items():
            if name in statement:
                if statement.startswith("DESCRIBE"):
                    return Answer([(column, "VARCHAR") for column in columns])
                if "iceberg_refs" in statement:
                    snapshots = snapshots and [self.current.get(name, snapshots[-1])]
                return Answer([(snapshots[-1],)] if snapshots else [])
        raise self.CatalogException("Table does not exist!")


@pytest.fixture
def stand_in(monkeypatch):
    connection = StandIn(
        {
            '"lake"."shop"."accounts"': (["id", "owner", "_op", "_gci", "_seq"], [11, 12]),
            '"lake"."crm"."owners"': (["owner", "tier"], [5]),
            '"lake"."shop"."empty"': (["id"], []),
        }
    )
    # `hops.offline` is the function; the module of that name is reached this way.
    monkeypatch.setattr(importlib.import_module("hops.offline"), "_duckdb", lambda: connection)
    return connection


def catalog(**options):
    return hops.offline(
        "https://catalog.example/api/catalog/",
        "warehouse",
        client_id="the-client",
        client_secret="the-secret",
        oauth2_scope="PRINCIPAL_ROLE:ALL",
        access_delegation_mode="none",
        s3_endpoint="http://store.example:9000",
        s3_access_key="the-key",
        s3_secret_key="the-secret-key",
        s3_region="us-east-1",
        s3_url_style="path",
        **options,
    )


class TestCatalogOffline:
    def test_nothing_is_contacted_before_the_first_read(self, stand_in):
        offline = catalog()

        assert isinstance(offline, CatalogOffline)
        assert stand_in.executed == []

    def test_what_attaching_does(self, stand_in):
        catalog().connect()

        assert stand_in.executed == [
            ("SET TimeZone = 'UTC'", None),
            ("INSTALL iceberg", None),
            ("LOAD iceberg", None),
            ("INSTALL httpfs", None),
            ("LOAD httpfs", None),
            (
                (
                    "CREATE OR REPLACE SECRET hops_store (TYPE s3, KEY_ID ?, SECRET ?, REGION ?, "
                    "URL_STYLE ?, ENDPOINT ?, USE_SSL false)"
                ),
                ["the-key", "the-secret-key", "us-east-1", "path", "store.example:9000"],
            ),
            (
                (
                    "CREATE OR REPLACE SECRET hops_catalog (TYPE iceberg, CLIENT_ID ?, "
                    "CLIENT_SECRET ?, OAUTH2_SERVER_URI ?, OAUTH2_SCOPE ?)"
                ),
                [
                    "the-client",
                    "the-secret",
                    "https://catalog.example/api/catalog/v1/oauth/tokens",
                    "PRINCIPAL_ROLE:ALL",
                ],
            ),
            (
                (
                    "ATTACH 'warehouse' AS lake (TYPE iceberg, "
                    "ENDPOINT 'https://catalog.example/api/catalog', SECRET hops_catalog, "
                    "ACCESS_DELEGATION_MODE 'none')"
                ),
                None,
            ),
        ]

    def test_no_credential_is_part_of_a_statement(self, stand_in):
        catalog().connect()

        for statement, _ in stand_in.executed:
            assert "the-secret" not in statement and "the-key" not in statement

    def test_a_token_and_a_catalog_that_hands_out_credentials(self, stand_in):
        hops.offline(
            "https://catalog.example", "wh", token="t0", install_extensions=False
        ).connect()

        assert stand_in.executed[1:] == [
            ("LOAD iceberg", None),
            ("LOAD httpfs", None),
            ("CREATE OR REPLACE SECRET hops_catalog (TYPE iceberg, TOKEN ?)", ["t0"]),
            (
                (
                    "ATTACH 'wh' AS lake (TYPE iceberg, ENDPOINT 'https://catalog.example', "
                    "SECRET hops_catalog)"
                ),
                None,
            ),
        ]

    def test_half_a_pair_of_credentials_is_refused(self):
        with pytest.raises(ValueError, match="client_id and client_secret"):
            hops.offline("https://catalog.example", "wh", client_id="x")
        with pytest.raises(ValueError, match="s3_access_key and s3_secret_key"):
            hops.offline("https://catalog.example", "wh", s3_secret_key="x")

    def test_a_warehouse_name_cannot_carry_a_statement(self, stand_in):
        with pytest.raises(LiteralError, match="control character or a backslash"):
            hops.offline("https://catalog.example", "wh\n; DROP").connect()
        hops.offline("https://catalog.example", "o'hare").connect()
        assert stand_in.executed[-1][0].startswith("ATTACH 'o''hare' AS lake")

    @pytest.mark.parametrize("value", ["a\\b", "w" * 1025], ids=["backslash", "too long"])
    def test_what_is_attached_is_refused_like_a_literal_of_a_query(self, stand_in, value):
        for arguments in (
            {"catalog_uri": "https://catalog.example", "warehouse": value},
            {"catalog_uri": f"https://{value}", "warehouse": "wh"},
            {
                "catalog_uri": "https://catalog.example",
                "warehouse": "wh",
                "access_delegation_mode": value,
            },
        ):
            with pytest.raises(LiteralError):
                hops.offline(**arguments).connect()
        assert not any(statement.startswith("ATTACH") for statement, _ in stand_in.executed)

    def test_a_table_is_found_under_its_database_and_name(self, stand_in):
        offline = catalog(
            namespaces={"shop2": "shop"}, tables={("shop", "owners"): ("crm", "owners")}
        )
        moved = table("shop2", "accounts", {"id": "bigint"}, ["id"])

        assert offline.identifier(accounts) == ("shop", "accounts")
        assert offline.identifier(moved) == ("shop", "accounts")
        assert offline.identifier(owners) == ("crm", "owners")

    def test_mode_and_newest_snapshot_of_a_table(self, stand_in):
        offline = catalog(tables={("shop", "owners"): ("crm", "owners")})
        empty = table("shop", "empty", {"id": "bigint"}, ["id"])

        assert offline.relation(accounts) == Relation(("lake", "shop", "accounts"), APPEND, 12)
        assert offline.relation(owners) == Relation(("lake", "crm", "owners"), MIRROR, 5)
        # A table lakeSync has created and not written to yet has no snapshot.
        assert offline.relation(empty) == Relation(("lake", "shop", "empty"), MIRROR, empty=True)
        assert stand_in.asked[:4] == [
            'DESCRIBE "lake"."shop"."accounts"',
            'SELECT key, value FROM iceberg_table_properties("lake"."shop"."accounts")',
            "SELECT 1 FROM duckdb_functions() WHERE function_name = 'iceberg_refs' LIMIT 1",
            """SELECT snapshot_id FROM iceberg_refs("lake"."shop"."accounts") WHERE name = 'main'""",
        ]

    def test_a_table_that_was_rolled_back_is_read_at_its_current_snapshot(self, stand_in):
        stand_in.current['"lake"."shop"."accounts"'] = 11

        assert catalog().relation(accounts).snapshot == 11

    def test_a_duckdb_without_refs_reads_the_newest_snapshot(self, stand_in):
        stand_in.refs = False

        assert catalog().relation(accounts).snapshot == 12
        assert stand_in.asked[-1] == (
            'SELECT snapshot_id FROM iceberg_snapshots("lake"."shop"."accounts") '
            "ORDER BY sequence_number DESC LIMIT 1"
        )

    @pytest.mark.parametrize(
        ("properties", "mode"),
        [
            ({"lakesync.mode": "mirror"}, MIRROR),
            ({"lakesync.mode": "append"}, APPEND),
            ({"write.parquet.compression-codec": "zstd"}, APPEND),
            (None, APPEND),
        ],
    )
    def test_a_column_of_the_name_op_does_not_make_an_append_table(
        self, stand_in, properties, mode
    ):
        stand_in.properties = properties and {'"lake"."shop"."accounts"': properties}

        assert catalog().relation(accounts).mode == mode

    def test_the_mode_is_read_once_and_the_snapshot_every_time(self, stand_in):
        offline = catalog()
        offline.relation(accounts)
        stand_in.tables['"lake"."shop"."accounts"'][1].append(13)

        assert offline.relation(accounts).snapshot == 13
        assert [text for text in stand_in.asked if text.startswith("DESCRIBE")] == [
            'DESCRIBE "lake"."shop"."accounts"'
        ]

    def test_a_table_without_offline_copy(self, stand_in):
        missing = table("shop", "missing", {"id": "bigint"}, ["id"])

        with pytest.raises(QueryError, match="shop.missing has no offline copy at shop.missing"):
            catalog().relation(missing)

    def test_a_read_pins_every_table_to_its_snapshot(self, stand_in, monkeypatch):
        offline = catalog(tables={("shop", "owners"): ("crm", "owners")})
        statements = []
        monkeypatch.setattr(
            CatalogOffline, "execute", lambda self, statement: statements.append(statement)
        )
        query = resolve(accounts.select(["id"]).join(owners.select(["tier"]), on=["owner"]))

        offline.read(query)

        assert len(statements) == 1
        assert statements[0] == (
            'SELECT "fg1"."id" AS "id", "fg0"."tier" AS "tier"\n'
            'FROM (SELECT "id", "owner"\n'
            'FROM "lake"."shop"."accounts" AT (VERSION => 12)\n'
            'QUALIFY ROW_NUMBER() OVER (PARTITION BY "id" ORDER BY "_gci" DESC, "_seq" DESC) = 1 '
            'AND "_op" <> \'D\') AS "fg1"\n'
            'LEFT JOIN (SELECT "owner", "tier"\n'
            'FROM "lake"."crm"."owners" AT (VERSION => 5)) AS "fg0" '
            'ON "fg1"."owner" = "fg0"."owner"'
        )
        assert offline.snapshots == {("shop", "accounts"): 12, ("shop", "owners"): 5}

    def test_a_table_without_a_snapshot_is_read_as_no_rows(self, stand_in, monkeypatch):
        # A first snapshot committed after the lookup is not read either.
        offline = catalog()
        statements = []
        monkeypatch.setattr(
            CatalogOffline, "execute", lambda self, statement: statements.append(statement)
        )
        empty = table("shop", "empty", {"id": "bigint", "v": "int"}, ["id"])

        offline.read(resolve(empty.select(["v"])))

        assert statements == [
            (
                'SELECT "fg0"."v" AS "v"\nFROM (SELECT "v"\nFROM "lake"."shop"."empty"\n'
                'WHERE 1 = 0) AS "fg0"'
            )
        ]
        assert offline.snapshots == {("shop", "empty"): None}


class Moving(Offline):
    """Offline tables whose every lookup finds a newer snapshot, all of them
    kept in one Iceberg table."""

    def __init__(self):
        super().__init__()
        self.lookups = 0
        self.statements = []

    def relation(self, table):
        self.lookups += 1
        return Relation(("lake", "shop", "both"), MIRROR, 10 + self.lookups)

    def execute(self, statement):
        self.statements.append(statement)


class TestOneSnapshotOfATable:
    first = table("shop", "first", {"id": "bigint", "x": "int"}, ["id"])
    second = table("shop", "second", {"id": "bigint", "y": "int"}, ["id"])

    def test_two_tables_kept_in_one_offline_table_are_read_at_one_snapshot(self):
        offline = Moving()
        query = resolve(self.first.select(["x"]).join(self.second.select(["y"]), on=["id"]))

        offline.read(query)

        assert offline.statements[0].count("AT (VERSION => 11)") == 2
        assert "VERSION => 12" not in offline.statements[0]
        assert offline.snapshots == {("shop", "first"): 11, ("shop", "second"): 11}

    def test_a_table_read_twice_is_looked_up_once(self):
        offline = Moving()
        query = resolve(self.first.select(["x"]).join(self.first.select(["id"]), prefix="again_"))

        offline.read(query)

        assert offline.lookups == 1
        assert offline.statements[0].count("AT (VERSION => 11)") == 2

    def test_the_naming_of_a_statement_shares_the_snapshot_too(self):
        naming = Moving().naming([self.first, self.second, self.first])

        assert naming.relation(self.first) == naming.relation(self.second)
        assert naming.relation(self.first).snapshot == 11


def test_spark_reads_a_snapshot_by_its_id():
    from hops.sql.dialect import SPARK
    from hops.sql.naming import PlainNaming
    from hops.sql.source import source_relation

    naming = PlainNaming({("shop", "owners"): Relation(("lake", "crm", "owners"), MIRROR, 5)})

    assert source_relation(owners, ["tier"], SPARK, naming) == (
        "(SELECT `tier`\nFROM `lake`.`crm`.`owners` VERSION AS OF 5)"
    )
