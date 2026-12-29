# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
import pathlib
import re
import sqlite3
import threading
import time
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal

import numpy as np
import pytest

import hops
from hops import errors, serving
from hops.resolve import AliasConvention, resolve
from hops.resolve import serving_keys as keys_of
from hops.schema import ColumnType, Index, TableSchema
from hops.serving import AggregateRead, ChainRead, CollectRead, PointRead, compile_plan
from hops.sql import ronsql

NOW = datetime.now(timezone.utc).replace(tzinfo=None, microsecond=0)


def ago(**duration):
    return NOW - timedelta(**duration)


class FakeConnection:
    """Stands in for `hops.Connection` with the tables in an SQLite database in
    memory. SQLite reads the statements hops generates as they are, once it
    has GREATEST and LEAST, so a read is checked by what its statements
    return and not only by their text.

    `requests` lists what was asked: `("batch", [(table, key, columns), ...])`
    and `("query", statement, database)`, and `timeouts` the timeout each
    request was given. A request takes `delay` seconds.

    Two things are as RonDB has them and SQLite would not by itself. A string
    column compares as its collation says: without case for a `_ci` one, and
    without the spaces at its end for a `_bin` one that is not `_0900_bin`. A
    FLOAT in the result of a statement has six digits.
    """

    def __init__(self, *tables):
        self.requests = []
        self.timeouts = []
        self.delay = 0.0
        self.db = sqlite3.connect(":memory:")
        self.db.row_factory = sqlite3.Row
        for name, pick in (("GREATEST", max), ("LEAST", min)):
            self.db.create_function(
                name, -1, lambda *values, pick=pick: None if None in values else pick(values)
            )
        for table in tables:
            self.create(table)

    @staticmethod
    def _collated(column):
        collation = column.type.collation.lower()
        if collation.endswith("_ci"):
            return f"`{column.name}` COLLATE NOCASE"
        if collation.endswith("_bin") and not collation.endswith("_0900_bin"):
            return f"`{column.name}` COLLATE RTRIM"
        return f"`{column.name}`"

    def create(self, table):
        columns = ", ".join(self._collated(column) for column in table.schema.columns)
        key = ", ".join(f"`{name}`" for name in table.primary_key)
        self.db.execute(f"CREATE TABLE `{table.name}` ({columns}, PRIMARY KEY ({key}))")

    def insert(self, table, rows):
        for row in rows:
            names = ", ".join(f"`{name}`" for name in row)
            marks = ", ".join("?" for _ in row)
            values = [self._stored(value) for value in row.values()]
            self.db.execute(f"INSERT INTO `{table.name}` ({names}) VALUES ({marks})", values)

    @staticmethod
    def _stored(value):
        if isinstance(value, datetime):
            return value.strftime("%Y-%m-%d %H:%M:%S.%f")
        if isinstance(value, date):
            return value.isoformat()
        if isinstance(value, (bool, Decimal)):
            return float(value) if isinstance(value, Decimal) else int(value)
        return value

    @staticmethod
    def _read(value, column_type):
        if value is None or column_type is None:
            return value
        if column_type.kind in ("datetime", "timestamp"):
            return datetime.strptime(value, "%Y-%m-%d %H:%M:%S.%f")
        if column_type.kind == "date":
            return date.fromisoformat(value)
        if column_type.kind == "decimal":
            return Decimal(str(value))
        if column_type.kind == "boolean":
            return bool(value)
        if column_type.kind in ("float", "double"):
            return float(value)
        return value

    def _asked(self, request, timeout):
        self.requests.append(request)
        self.timeouts.append(timeout)
        time.sleep(self.delay)

    def _batch_read(self, operations, *, timeout=None):
        asked = [(table.name, dict(key), columns) for table, key, columns in operations]
        self._asked(("batch", asked), timeout)
        found = []
        for table, key, columns in operations:
            where = " AND ".join(f"`{name}` = ?" for name in key)
            names = ", ".join(f"`{name}`" for name in columns) if columns else "*"
            row = self.db.execute(
                f"SELECT {names} FROM `{table.name}` WHERE {where}",
                [self._stored(value) for value in key.values()],
            ).fetchone()
            found.append(
                row
                and {
                    name: self._read(value, table.schema.column(name).type)
                    for name, value in dict(row).items()
                }
            )
        return found

    def query(self, sql, database=None, *, arrow=False, types=None, timeout=None):
        self._asked(("query", sql, database), timeout)
        types = types or {}
        rows = [
            {name: self._read(value, types.get(name)) for name, value in dict(row).items()}
            for row in self.db.execute(sql.rstrip(";")).fetchall()
        ]
        for row in rows:
            for name, value in row.items():
                if value is not None and name in types and types[name].kind == "float":
                    row[name] = float(f"{value:.6g}")
        return rows

    def statements(self):
        return [request[1] for request in self.requests if request[0] == "query"]

    def batches(self):
        return [request[1] for request in self.requests if request[0] == "batch"]


def declare(name, columns, primary_key, event_time=None, **more):
    return hops.Table.declare("shop", name, columns, primary_key, event_time=event_time, **more)


accounts = declare(
    "accounts",
    {"account_id": "bigint", "owner_id": "int", "plan": "varchar(16)", "balance": "double"},
    ["account_id"],
)
limits = declare("limits", {"account_id": "bigint", "daily_limit": "int"}, ["account_id"])
owners = declare(
    "owners",
    {"owner_id": "int", "country": "varchar(2)", "region_id": "int", "tier": "int"},
    ["owner_id"],
)
regions = declare(
    "regions",
    {"region_id": "int", "region_name": "varchar(32)", "country_id": "int"},
    ["region_id"],
)
countries = declare(
    "countries", {"country_id": "int", "country_name": "varchar(32)"}, ["country_id"]
)
tx = declare(
    "tx",
    {
        "account_id": "bigint",
        "ts": "datetime(6)",
        "amount": "int",
        "fee": "int",
        "tip": "int",
        "category": "varchar(16)",
    },
    ["account_id", "ts"],
    event_time="ts",
)
chargebacks = declare(
    "chargebacks",
    {"account_id": "bigint", "owner_id": "int", "is_fraud": "int"},
    ["account_id"],
)

ACCOUNTS = [
    {"account_id": 1, "owner_id": 10, "plan": "gold", "balance": 100.5},
    {"account_id": 2, "owner_id": 20, "plan": "free", "balance": 0.0},
    {"account_id": 3, "owner_id": 30, "plan": "free", "balance": 7.25},
    {"account_id": 4, "owner_id": None, "plan": "lost", "balance": 1.0},
]
LIMITS = [{"account_id": 1, "daily_limit": 500}, {"account_id": 2, "daily_limit": 50}]
OWNERS = [
    {"owner_id": 10, "country": "SE", "region_id": 100, "tier": 3},
    {"owner_id": 20, "country": "NO", "region_id": 200, "tier": 1},
    {"owner_id": 30, "country": "FI", "region_id": 999, "tier": 2},
]
REGIONS = [
    {"region_id": 100, "region_name": "Svealand", "country_id": 1},
    {"region_id": 200, "region_name": "Vestlandet", "country_id": 77},
]
COUNTRIES = [{"country_id": 1, "country_name": "Sweden"}]
TX = [
    {"account_id": 1, "ts": ago(minutes=5), "amount": 30, "fee": 1, "tip": 4, "category": "food"},
    {"account_id": 1, "ts": ago(minutes=20), "amount": 50, "fee": 2, "tip": 0, "category": "fuel"},
    {"account_id": 1, "ts": ago(minutes=40), "amount": -5, "fee": 9, "tip": 1, "category": "food"},
    {"account_id": 1, "ts": ago(hours=3), "amount": 700, "fee": 3, "tip": 2, "category": "rent"},
    {"account_id": 2, "ts": ago(hours=5), "amount": 9, "fee": 1, "tip": 1, "category": "food"},
    {"account_id": 3, "ts": ago(minutes=1), "amount": 4, "fee": 1, "tip": None, "category": "x"},
]


@pytest.fixture(autouse=True)
def requests_in_turn(monkeypatch):
    """The requests of a round one after the other, on the calling thread: the
    order of `FakeConnection.requests` is then the order of the plan."""
    monkeypatch.setattr(serving, "_at_once", lambda calls: [call() for call in calls])


@pytest.fixture
def db():
    connection = FakeConnection(accounts, limits, owners, regions, countries, tx, chargebacks)
    for table, rows in (
        (accounts, ACCOUNTS),
        (limits, LIMITS),
        (owners, OWNERS),
        (regions, REGIONS),
        (countries, COUNTRIES),
        (tx, TX),
    ):
        connection.insert(table, rows)
    return connection


def plan_of(query, labels=(), features=None):
    resolved = resolve(query, AliasConvention.PERSISTED)
    label_only = [
        node.id
        for node in resolved.nodes
        if node.outputs and all(output.name in labels for output in node.outputs)
    ]
    served = [f for f in resolved.features if f.name not in labels]
    if features is not None:
        served = [f for f in resolved.features if f.name in features]
    return compile_plan(resolved, keys_of(resolved, label_only), served, labels)


def spend(window=3600):
    return tx.select([]).aggregate(
        {"*": ["count"], "amount": ["sum", "avg", "max"], "fee,tip": ["greatest"]}, window=window
    )


def recent(account_id, window=timedelta(hours=1)):
    return [row for row in TX if row["account_id"] == account_id and row["ts"] >= NOW - window]


def expected_spend(account_id):
    rows = recent(account_id)
    amounts = [row["amount"] for row in rows]
    pairs = [max(row["fee"], row["tip"]) for row in rows if row["tip"] is not None]
    return {
        "count": len(rows),
        "amount_sum": sum(amounts) if rows else None,
        "amount_avg": sum(amounts) / len(amounts) if rows else None,
        "amount_max": max(amounts) if rows else None,
        "fee_tip_greatest": max(pairs) if pairs else None,
    }


class TestPointReads:
    def test_tables_whose_key_the_entry_gives_share_one_request(self, db):
        query = accounts.select(["account_id", "plan", "balance"]).join(
            limits.select(["daily_limit"]), on=["account_id"]
        )
        plan = plan_of(query)

        [vector] = plan.read(db, [{"account_id": 1}])

        assert plan.features == ("account_id", "plan", "balance", "daily_limit")
        assert vector == {"account_id": 1, "plan": "gold", "balance": 100.5, "daily_limit": 500}
        assert db.requests == [
            (
                "batch",
                [
                    ("accounts", {"account_id": 1}, ("plan", "balance")),
                    ("limits", {"account_id": 1}, ("daily_limit",)),
                ],
            )
        ]

    def test_a_batch_is_one_request_and_reads_a_key_once(self, db):
        plan = plan_of(
            accounts.select(["plan"]).join(limits.select(["daily_limit"]), on=["account_id"])
        )

        vectors = plan.read(db, [{"account_id": 2}, {"account_id": 1}, {"account_id": "2"}])

        assert vectors == [
            {"plan": "free", "daily_limit": 50},
            {"plan": "gold", "daily_limit": 500},
            {"plan": "free", "daily_limit": 50},
        ]
        [operations] = db.batches()
        assert [(name, key) for name, key, _ in operations] == [
            ("accounts", {"account_id": 2}),
            ("accounts", {"account_id": 1}),
            ("limits", {"account_id": 2}),
            ("limits", {"account_id": 1}),
        ]

    def test_a_table_that_gives_only_key_columns_is_not_read(self, db):
        plan = plan_of(
            accounts.select(["account_id"]).join(limits.select(["daily_limit"]), on=["account_id"])
        )

        [vector] = plan.read(db, [{"account_id": "1"}])

        assert vector == {"account_id": 1, "daily_limit": 500}
        assert db.batches() == [[("limits", {"account_id": 1}, ("daily_limit",))]]

    def test_a_column_of_a_row_that_was_not_asked_for_is_left_out(self, db, monkeypatch):
        plan = plan_of(accounts.select(["plan"]))
        row = {"plan": "gold", "secret": 1}
        monkeypatch.setattr(db, "_batch_read", lambda operations, timeout=None: [row])

        assert plan.read(db, [{"account_id": 1}]) == [{"plan": "gold"}]

    def test_a_key_has_the_type_and_the_range_of_its_column(self):
        wide = declare("wide", {"id": "bigint unsigned", "v": "int"}, ["id"])
        small = declare("small", {"id": "int", "v": "int"}, ["id"])
        db = FakeConnection(wide, small)
        largest = 2**64 - 1
        monkey = []
        db._batch_read = lambda operations, timeout=None: monkey.extend(operations) or [{"v": 1}]

        assert plan_of(wide.select(["id", "v"])).read(db, [{"id": str(largest)}]) == [
            {"id": largest, "v": 1}
        ]
        [(_, key, _)] = monkey
        assert key == {"id": largest} and type(key["id"]) is int
        for table, value in ((wide, -1), (wide, 2**64), (small, 2**31)):
            with pytest.raises(errors.EntryError, match="is a int that is not a value of a"):
                plan_of(table.select(["v"])).read(db, [{"id": value}])
        assert len(monkey) == 1

    def test_a_string_key_is_read_by_key_whatever_it_holds(self):
        users = declare("users", {"uid": "varchar(3000)", "v": "int"}, ["uid"])
        visits = declare(
            "visits",
            {"uid": "varchar(3000)", "ts": "datetime(6)", "pages": "int"},
            ["uid", "ts"],
            event_time="ts",
        )
        db = FakeConnection(users, visits)
        asked = []
        db._batch_read = lambda operations, timeout=None: asked.extend(operations) or [{"v": 1}]
        uids = ["ACME\\bob", "tab\there", "x" * 2000]
        for uid in uids:
            assert plan_of(users.select(["v"])).read(db, [{"uid": uid}]) == [{"v": 1}]
        assert [key["uid"] for _, key, _ in asked] == uids
        # In a statement such a key would have to be printed, which is refused, and without
        # the key in the message.
        counted = plan_of(visits.select([]).aggregate({"*": ["count"]}))
        for uid in uids:
            with pytest.raises(
                errors.EntryError, match="cannot be written in the statement"
            ) as refused:
                counted.read(db, [{"uid": uid}])
            assert uid[:4] not in str(refused.value)

    def test_a_key_of_a_joined_table_is_its_feature_under_the_prefix(self, db):
        query = accounts.select(["plan"]).join(
            limits.select(["account_id", "daily_limit"]), on=["account_id"], prefix="l_"
        )

        assert plan_of(query).read(db, [{"account_id": 2}]) == [
            {"plan": "free", "l_account_id": 2, "l_daily_limit": 50}
        ]


class TestFollowedKeys:
    """A table joined on a column of the root that is not in the root's key."""

    def query(self):
        return accounts.select(["plan"]).join(
            owners.select(["country", "tier"]), on=["owner_id"], prefix="o_"
        )

    def test_the_plan_reads_the_join_column_with_the_root(self):
        root, joined = self.query_plan().reads

        assert (root.columns, root.follow) == (("plan",), ("owner_id",))
        assert [(s.column, s.entry, s.follow) for s in joined.keys] == [
            ("owner_id", "o_owner_id", "owner_id")
        ]

    def query_plan(self):
        return plan_of(self.query())

    def test_the_key_is_taken_from_the_root_row_in_a_second_request(self, db):
        vectors = self.query_plan().read(db, [{"account_id": 1}, {"account_id": 2}])

        assert vectors == [
            {"plan": "gold", "o_country": "SE", "o_tier": 3},
            {"plan": "free", "o_country": "NO", "o_tier": 1},
        ]
        assert db.batches() == [
            [
                ("accounts", {"account_id": 1}, ("plan", "owner_id")),
                ("accounts", {"account_id": 2}, ("plan", "owner_id")),
            ],
            [
                ("owners", {"owner_id": 10}, ("country", "tier")),
                ("owners", {"owner_id": 20}, ("country", "tier")),
            ],
        ]

    def test_an_entry_that_gives_the_key_needs_one_request(self, db):
        [vector] = self.query_plan().read(db, [{"account_id": 1, "o_owner_id": 20}])

        assert vector == {"plan": "gold", "o_country": "NO", "o_tier": 1}
        assert db.batches() == [
            [
                ("accounts", {"account_id": 1}, ("plan",)),
                ("owners", {"owner_id": 20}, ("country", "tier")),
            ]
        ]

    def test_entries_that_give_it_and_entries_that_do_not_mix(self, db):
        vectors = self.query_plan().read(
            db, [{"account_id": 1, "o_owner_id": 20}, {"account_id": 3}]
        )

        assert [vector["o_country"] for vector in vectors] == ["NO", "FI"]
        assert [len(operations) for operations in db.batches()] == [3, 1]

    def test_a_passed_join_column_is_the_key(self, db):
        query = accounts.select(["plan", "owner_id"]).join(
            owners.select(["country"]), on=["owner_id"], prefix="o_"
        )
        plan = plan_of(query)
        entry = {"account_id": 1}

        # The whole root is passed: only the joined table is read.
        passed = {"plan": "mine", "owner_id": 20}
        assert plan.read(db, [entry], passed=[passed]) == [{**passed, "o_country": "NO"}]
        assert plan.read(db, [{}], passed=[passed]) == [{**passed, "o_country": "NO"}]
        assert db.batches() == [[("owners", {"owner_id": 20}, ("country",))]] * 2
        # The key of the entry goes before it, and the rest of the root is read.
        [vector] = plan.read(db, [{**entry, "o_owner_id": 30}], passed=[passed])
        assert vector == {**passed, "o_country": "FI"}
        [vector] = plan.read(db, [entry], passed=[{"owner_id": 20}])
        assert vector == {"plan": "gold", "owner_id": 20, "o_country": "NO"}
        # None joins nothing.
        nothing = {"plan": "mine", "owner_id": None}
        [vector] = plan.read(db, [entry], passed=[nothing], allow_missing=True)
        assert vector == {**nothing, "o_country": None}

    def test_a_key_the_first_round_read_is_not_read_again(self, db):
        # Accounts 1 and 5 have one owner: the entry gives it for one, the
        # root's row for the other.
        db.insert(accounts, [{"account_id": 5, "owner_id": 10, "plan": "duo", "balance": 0.0}])

        vectors = self.query_plan().read(
            db, [{"account_id": 1, "o_owner_id": 10}, {"account_id": 5}]
        )

        assert [vector["o_country"] for vector in vectors] == ["SE", "SE"]
        assert [name for name, _, _ in db.batches()[0]] == ["accounts", "accounts", "owners"]
        assert len(db.batches()) == 1

    def test_a_row_the_first_round_missed_is_missing_for_every_entry_that_has_its_key(self, db):
        db.insert(accounts, [{"account_id": 5, "owner_id": 77, "plan": "duo", "balance": 0.0}])

        vectors = self.query_plan().read(
            db, [{"account_id": 1, "o_owner_id": 77}, {"account_id": 5}], allow_missing=True
        )

        assert [vector["o_country"] for vector in vectors] == [None, None]
        assert len(db.batches()) == 1

    def test_a_root_row_without_the_value_leaves_the_features_missing(self, db):
        plan = self.query_plan()

        with pytest.raises(errors.MissingFeaturesError, match="o_country"):
            plan.read(db, [{"account_id": 4}])
        assert plan.read(db, [{"account_id": 4}], allow_missing=True) == [
            {"plan": "lost", "o_country": None, "o_tier": None}
        ]

    def test_a_root_that_gives_nothing_else_is_read_for_the_key_only(self, db):
        plan = plan_of(
            accounts.select(["account_id"]).join(owners.select(["tier"]), on=["owner_id"])
        )

        assert plan.read(db, [{"account_id": 3}]) == [{"account_id": 3, "tier": 2}]
        assert db.batches() == [
            [("accounts", {"account_id": 3}, ("owner_id",))],
            [("owners", {"owner_id": 30}, ("tier",))],
        ]
        db.requests.clear()
        assert plan.read(db, [{"account_id": 3, "owner_id": 10}]) == [{"account_id": 3, "tier": 3}]
        assert db.batches() == [[("owners", {"owner_id": 10}, ("tier",))]]

    def test_a_root_of_labels_has_no_row_to_take_the_key_from(self, db):
        query = chargebacks.select(["is_fraud"]).join(owners.select(["tier"]), on=["owner_id"])
        plan = plan_of(query, labels=["is_fraud"])

        assert [type(read) for read in plan.reads] == [PointRead]
        assert plan.reads[0].keys[0].follow is None
        with pytest.raises(errors.EntryError, match="'account_id' is not a serving key"):
            plan.read(db, [{"account_id": 1}])
        assert plan.read(db, [{"owner_id": 30}]) == [{"tier": 2}]


class TestAggregates:
    def view(self, window=3600):
        return plan_of(
            accounts.select(["plan"]).join(spend(window), on=["account_id"], prefix="h_")
        )

    def test_one_entity(self, db):
        [vector] = self.view().read(db, [{"account_id": 1}])

        assert vector == {
            "plan": "gold",
            **{f"h_{name}": value for name, value in expected_spend(1).items()},
        }
        assert vector["h_count"] == 3 and vector["h_amount_sum"] == 75
        assert len(db.batches()) == 1 and len(db.statements()) == 1
        assert re.fullmatch(
            r"SELECT COUNT\(\*\) AS `count`, .* FROM `tx` WHERE `account_id` = 1 AND `ts` >= "
            r"'\d{4}-\d\d-\d\d \d\d:\d\d:\d\d(\.\d{6})?';",
            db.statements()[0],
        )
        assert db.requests[-1][2] == "shop"

    def test_an_entity_without_rows_in_the_window_counts_zero(self, db):
        [vector] = self.view().read(db, [{"account_id": 2}])

        assert vector == {
            "plan": "free",
            "h_count": 0,
            "h_amount_sum": None,
            "h_amount_avg": None,
            "h_amount_max": None,
            "h_fee_tip_greatest": None,
        }

    def test_a_batch_is_one_grouped_statement(self, db):
        entries = [{"account_id": key} for key in (3, 1, 2, 1, "3")]

        vectors = self.view().read(db, entries)

        for entry, vector in zip(entries, vectors):
            expected = expected_spend(int(entry["account_id"]))
            assert {name[2:]: vector[name] for name in vector if name != "plan"} == expected
        [statement] = db.statements()
        assert "WHERE `account_id` IN (3, 1, 2) AND `ts` >= '" in statement
        assert statement.endswith("GROUP BY `account_id`;")

    def test_a_long_batch_is_split_and_every_window_ends_at_one_instant(self, db, monkeypatch):
        monkeypatch.setattr(ronsql, "IN_CHUNK", 2)
        plan = plan_of(
            spend(3600).join(tx.select(["amount"]).collect(2), on=["account_id"], prefix="last_")
        )

        vectors = plan.read(db, [{"account_id": key} for key in (1, 2, 3, 4, 5)])

        assert [vector["count"] for vector in vectors] == [3, 0, 1, 0, 0]
        grouped = [s for s in db.statements() if "GROUP BY" in s]
        assert [re.search(r"IN \((.*?)\)", s).group(1) for s in grouped] == ["1, 2", "3, 4", "5"]
        assert len({re.search(r">= ('.*?')", s).group(1) for s in grouped}) == 1

    def test_without_a_window_every_row_counts(self, db):
        [vector] = self.view(window=None).read(db, [{"account_id": 1}])

        assert (vector["h_count"], vector["h_amount_max"]) == (4, 700)
        assert db.statements()[0].endswith("WHERE `account_id` = 1;")

    def test_a_filter_applies_before_the_rows_are_folded(self, db):
        query = tx.select([]).filter(tx.amount > 0).aggregate({"amount": ["count", "min"]})

        assert plan_of(query).read(db, [{"account_id": 1}]) == [
            {"amount_count": 3, "amount_min": 30}
        ]

    def test_the_entity_key_is_a_feature_when_selected(self, db):
        query = accounts.select(["plan"]).join(
            tx.select(["account_id"]).aggregate({"*": ["count"]}), on=["account_id"], prefix="h_"
        )

        assert plan_of(query).read(db, [{"account_id": "2"}]) == [
            {"plan": "free", "h_account_id": 2, "h_count": 1}
        ]

    def test_each_statement_reads_its_own_key(self, db):
        # TestEntityKeysByJoin of hopsworks-api's test_vector_server_ronsql.py
        counted = {"*": ["count"]}
        plan = plan_of(
            accounts.select(["plan"])
            .join(tx.select([]).aggregate(counted), on=["account_id"], prefix="own_")
            .join(
                tx.select([]).aggregate(counted),
                left_on=["owner_id"],
                right_on=["account_id"],
                prefix="owner_",
            )
        )
        db.insert(tx, [{"account_id": 10, "ts": NOW, "amount": 1, "fee": 1, "tip": 1}])

        followed = plan.read(db, [{"account_id": 1}])
        given = plan.read(db, [{"account_id": 1, "owner_account_id": 2}])

        assert followed == [{"plan": "gold", "own_count": 4, "owner_count": 1}]
        assert given == [{"plan": "gold", "own_count": 4, "owner_count": 1}]
        first, second = db.statements()[:2], db.statements()[2:]
        assert [re.search(r"= (\d+);", s).group(1) for s in first] == ["1", "10"]
        assert sorted(re.search(r"= (\d+);", s).group(1) for s in second) == ["1", "2"]
        db.requests.clear()
        # The second entry's key is the first entry's: one statement reads both.
        both = plan.read(db, [{"account_id": 1, "owner_account_id": 10}, {"account_id": 1}])
        assert both == followed * 2 and len(db.statements()) == 2

    def test_a_composite_key_is_read_entity_by_entity(self):
        clicks = declare(
            "clicks",
            {"user": "int", "device": "int", "ts": "datetime(6)", "n": "int"},
            ["user", "device", "ts"],
            event_time="ts",
        )
        db = FakeConnection(clicks)
        db.insert(clicks, [{"user": 1, "device": 1, "ts": NOW, "n": 5}])
        plan = plan_of(clicks.select([]).aggregate({"n": ["sum"]}))

        assert plan.reads[0].grouped is None
        vectors = plan.read(db, [{"user": 1, "device": 1}, {"user": 1, "device": 2}])
        assert vectors == [{"n_sum": 5}, {"n_sum": None}]
        assert len(db.statements()) == 2

    @pytest.mark.parametrize(
        ("collation", "grouped", "sums"),
        [
            # Compared by code point and not padded: every key is its own.
            ("utf8mb4_0900_bin", True, [1, 2, 4, None]),
            # Padded: "a" and "a " are one entity for the server.
            ("utf8mb4_bin", False, [5, 2, 5, None]),
            # Without case: "a" and "A" are one.
            ("utf8mb4_0900_ai_ci", False, [3, 3, 4, None]),
            # Not known, as in a schema declared in code.
            ("", False, [1, 2, 4, None]),
        ],
    )
    def test_a_string_key_is_grouped_only_under_a_collation_that_tells_every_key_apart(
        self, collation, grouped, sums
    ):
        named = declare(
            "named",
            {
                "name": ColumnType("string", length=32, collation=collation),
                "ts": "datetime",
                "n": "int",
            },
            ["name", "ts"],
            event_time="ts",
        )
        db = FakeConnection(named)
        db.insert(
            named,
            [
                {"name": "a", "ts": NOW, "n": 1},
                {"name": "A", "ts": ago(seconds=1), "n": 2},
                {"name": "a ", "ts": ago(seconds=2), "n": 4},
            ],
        )
        plan = plan_of(named.select([]).aggregate({"n": ["sum"]}))
        entries = [{"name": name} for name in ("a", "A", "a ", "b")]

        vectors = plan.read(db, entries)

        assert (plan.reads[0].grouped is not None) is grouped
        assert [vector["n_sum"] for vector in vectors] == sums
        assert len(db.statements()) == (1 if grouped else 4)
        # One entity alone gets what it gets in a batch.
        assert [plan.read(db, [entry])[0]["n_sum"] for entry in entries] == sums

    @pytest.mark.parametrize(
        "collation", ["utf8mb4_general_ci", "utf8mb4_0900_as_cs", "latin1_bin"]
    )
    def test_other_collations_group_keys_that_differ(self, collation):
        named = declare(
            "named",
            {"name": ColumnType("string", length=32, collation=collation), "ts": "datetime"},
            ["name", "ts"],
            event_time="ts",
        )

        assert plan_of(named.select([]).aggregate({"*": ["count"]})).reads[0].grouped is None

    @pytest.mark.parametrize(("kind", "grouped"), [("float", False), ("double", True)])
    def test_a_float_key_is_read_entity_by_entity(self, kind, grouped):
        # The next float above 1, which RonSQL prints as 1 in a grouped row.
        above_one = 1.0000001192092896
        measured = declare(
            "measured", {"k": kind, "ts": "datetime", "n": "int"}, ["k", "ts"], event_time="ts"
        )
        db = FakeConnection(measured)
        db.insert(measured, [{"k": above_one, "ts": NOW, "n": 7}])
        plan = plan_of(measured.select([]).aggregate({"n": ["sum"]}))

        vectors = plan.read(db, [{"k": above_one}, {"k": 1.0}])

        assert (plan.reads[0].grouped is not None) is grouped
        assert vectors == [{"n_sum": 7}, {"n_sum": None}]

    def test_an_aggregate_named_as_the_key_is_read_entity_by_entity(self):
        counted = declare(
            "counted", {"count": "int", "ts": "datetime", "n": "int"}, ["count", "ts"], "ts"
        )
        db = FakeConnection(counted)
        db.insert(
            counted,
            [{"count": 5, "ts": NOW, "n": 1}, {"count": 5, "ts": ago(seconds=1), "n": 1}],
        )
        plan = plan_of(counted.select([]).aggregate({"*": ["count"]}))

        vectors = plan.read(db, [{"count": 5}, {"count": 6}])

        assert plan.reads[0].grouped is None
        assert vectors == [{"count": 2}, {"count": 0}]

    @pytest.mark.parametrize("collation", ["utf8mb4_0900_ai_ci", "utf8mb4_bin", ""])
    def test_the_extreme_of_a_string_needs_an_order_by_code_point(self, collation):
        def query(of):
            named = declare(
                "named",
                {
                    "id": "int",
                    "ts": "datetime",
                    "name": ColumnType("string", length=16, collation=of),
                },
                ["id", "ts"],
                event_time="ts",
            )
            return named.select([]).aggregate({"name": ["max"], "*": ["count"]}, window=60)

        with pytest.raises(errors.UnservableError, match="name_max of table named is the max"):
            plan_of(query(collation))
        plan_of(query(collation), features=["count"])
        plan_of(query("utf8mb4_0900_bin"))


class TestCollects:
    def view(self, n=3, ascending=False):
        return plan_of(
            accounts.select(["plan"]).join(
                tx.select(["amount", "category"]).collect(n, ascending=ascending),
                on=["account_id"],
                prefix="last_",
            )
        )

    def rows(self, account_id, n=3):
        newest = sorted(
            (row for row in TX if row["account_id"] == account_id),
            key=lambda row: row["ts"],
            reverse=True,
        )
        return [{name: row[name] for name in ("ts", "amount", "category")} for row in newest[:n]]

    def test_the_rows_are_folded_newest_first_without_the_entity_key(self, db):
        [vector] = self.view().read(db, [{"account_id": 1}])

        assert vector == {"plan": "gold", "last_tx_collect": self.rows(1)}
        assert [row["amount"] for row in vector["last_tx_collect"]] == [30, 50, -5]
        [statement] = db.statements()
        assert statement == (
            "WITH t AS (SELECT `account_id`, `ts`, `amount`, `category` FROM `tx` WHERE "
            "`account_id` = 1 ORDER BY `ts` DESC LIMIT 3) SELECT `account_id`, `ts`, `amount`, "
            "`category` FROM t;"
        )

    def test_ascending_lists_the_same_rows_oldest_first(self, db):
        [vector] = self.view(ascending=True).read(db, [{"account_id": 1}])

        assert vector["last_tx_collect"] == self.rows(1)[::-1]

    def test_rows_are_sorted_whatever_order_they_arrive_in(self):
        # TestSortCollectRows of hopsworks-api's test_vector_server_ronsql.py
        [_, read] = self.view().reads
        rows = [{"ts": ago(hours=hours), "amount": hours, "category": "c"} for hours in (2, 1, 3)]

        vector = read.vector((1,), rows)

        assert [row["amount"] for row in vector["last_tx_collect"]] == [1, 2, 3]

    def test_an_entity_without_rows_has_an_empty_list(self, db):
        assert self.view().read(db, [{"account_id": 99}], allow_missing=True) == [
            {"plan": None, "last_tx_collect": []}
        ]

    def test_a_batch_is_read_entity_by_entity_and_an_entity_once(self, db):
        vectors = self.view(n=2).read(db, [{"account_id": key} for key in (1, 2, 1)])

        assert [vector["last_tx_collect"] for vector in vectors] == [
            self.rows(1, 2),
            self.rows(2, 2),
            self.rows(1, 2),
        ]
        assert [re.search(r"= (\d+) ", s).group(1) for s in db.statements()] == ["1", "2"]

    def test_a_filter_chooses_the_rows_that_are_collected(self, db):
        query = tx.select(["amount"]).filter(tx.amount < 100).filter(tx.fee >= 2).collect(5)

        [vector] = plan_of(query).read(db, [{"account_id": 1}])

        assert [row["amount"] for row in vector["tx_collect"]] == [50, -5]

    def test_a_table_named_as_the_statements_first_step_is_read(self):
        t = declare("t", {"id": "int", "ts": "datetime", "v": "int"}, ["id", "ts"], "ts")
        db = FakeConnection(t)
        db.insert(t, [{"id": 1, "ts": NOW, "v": 10}, {"id": 1, "ts": ago(hours=1), "v": 20}])

        [vector] = plan_of(t.select(["v"]).collect(3)).read(db, [{"id": 1}])

        assert [row["v"] for row in vector["t_collect"]] == [10, 20]
        assert db.statements()[0].startswith("WITH t1 AS (SELECT `id`, `ts`, `v` FROM `t` WHERE")

    def ranked(self, collation):
        return declare(
            "ranked",
            {
                "id": "int",
                "rank_name": ColumnType("string", length=16, collation=collation),
                "v": "int",
            },
            ["id", "rank_name"],
        )

    def test_a_string_order_column_is_sorted_as_the_server_orders_it(self):
        ranked = self.ranked("utf8mb4_bin")
        db = FakeConnection(ranked)
        db.insert(ranked, [{"id": 1, "rank_name": name, "v": 1} for name in ("Z", "a", "b")])
        plan = plan_of(ranked.select(["v"]).collect(2, order_by="rank_name"))

        [vector] = plan.read(db, [{"id": 1}])

        assert [row["rank_name"] for row in vector["ranked_collect"]] == ["b", "a"]

    @pytest.mark.parametrize("collation", ["utf8mb4_0900_ai_ci", "utf8mb4_0900_as_cs", ""])
    def test_a_string_order_column_that_is_not_ordered_by_code_point_is_refused(self, collation):
        # Under a collation without case the server gives "Z" and "b" as the
        # two last of "Z", "a", "b"; sorted here they would come as "b", "Z".
        ranked = self.ranked(collation)
        query = ranked.select(["v"]).collect(2, order_by="rank_name")

        with pytest.raises(errors.UnservableError, match="orders by the string column rank_name"):
            plan_of(query)
        resolved = resolve(query, AliasConvention.PERSISTED)
        with pytest.raises(errors.UnservableError, match="rank_name"):
            serving.scan_rows(resolved, keys_of(resolved), resolved.features, None, {"id": 1})

    def test_a_text_column_cannot_be_collected(self):
        noted = declare(
            "noted", {"id": "int", "ts": "datetime", "note": "text"}, ["id", "ts"], "ts"
        )

        with pytest.raises(errors.UnservableError, match="column note of table noted is a TEXT"):
            plan_of(noted.select(["note"]).collect(2))

    def test_a_table_without_an_ordered_index_is_refused(self):
        hashed = hops.Table(
            TableSchema.declare(
                "shop",
                "hashed",
                {"id": "int", "ts": "datetime", "n": "int"},
                ["id", "ts"],
                indexes=[Index("PRIMARY", ("id", "ts"), ordered=False, unique=True)],
            ),
            event_time="ts",
        )

        with pytest.raises(errors.CollectNoOrderedIndexError) as refused:
            plan_of(hashed.select(["n"]).collect(3))
        assert refused.value.code == "COLLECT_NO_SERVABLE_INDEX"
        assert plan_of(hashed.select([]).aggregate({"n": ["sum"]})).reads


class TestChains:
    def keyed(self, how="left"):
        """The same joins under a root whose key is the key of `owners`."""
        directory = declare("directory", {"owner_id": "int", "listed": "int"}, ["owner_id"])
        return directory.select(["owner_id"]).join(
            owners.select(["tier"]).join(
                regions.select(["region_name"]).join(
                    countries.select(["country_name"]), on=["country_id"], join_type=how
                ),
                on=["region_id"],
                join_type=how,
            ),
            on=["owner_id"],
        )

    def test_the_plan_has_a_read_by_key_and_the_statements(self):
        _, by_key, chain = plan_of(self.keyed()).reads

        assert isinstance(by_key, PointRead) and isinstance(chain, ChainRead)
        assert chain.features == ("region_name", "country_name")
        assert (len(chain.single), len(chain.grouped)) == (2, 2)
        assert [s.column for s in chain.keys] == ["owner_id"]

    def test_left_joins_keep_what_is_reached(self, db):
        plan = plan_of(self.keyed("left"))

        vectors = plan.read(db, [{"owner_id": key} for key in (10, 20, 30)], allow_missing=True)

        assert vectors == [
            {"owner_id": 10, "tier": 3, "region_name": "Svealand", "country_name": "Sweden"},
            {"owner_id": 20, "tier": 1, "region_name": "Vestlandet", "country_name": None},
            {"owner_id": 30, "tier": 2, "region_name": None, "country_name": None},
        ]
        assert len(db.batches()) == 1 and len(db.statements()) == 2
        assert all("WHERE `owner_id` IN (10, 20, 30)\n" in s for s in db.statements())

    def test_inner_joins_give_all_or_nothing(self, db):
        plan = plan_of(self.keyed("inner"))

        vectors = plan.read(db, [{"owner_id": key} for key in (10, 20)], allow_missing=True)

        assert vectors == [
            {"owner_id": 10, "tier": 3, "region_name": "Svealand", "country_name": "Sweden"},
            {"owner_id": 20, "tier": 1, "region_name": None, "country_name": None},
        ]
        assert len(db.statements()) == 1

    def test_one_entity_takes_the_statements_of_one_entity(self, db):
        plan = plan_of(self.keyed("left"))

        assert plan.read(db, [{"owner_id": 10}]) == [
            {"owner_id": 10, "tier": 3, "region_name": "Svealand", "country_name": "Sweden"}
        ]
        assert all("WHERE `owner_id` = 10\n" in statement for statement in db.statements())
        with pytest.raises(errors.MissingFeaturesError, match=r"\['country_name'\]"):
            plan.read(db, [{"owner_id": 20}])

    def test_statements_follow_a_key_taken_from_the_root_row(self, db):
        query = accounts.select(["plan"]).join(
            owners.select(["tier"]).join(regions.select(["region_name"]), on=["region_id"]),
            on=["owner_id"],
        )

        vectors = plan_of(query).read(db, [{"account_id": 1}, {"account_id": 2}])

        assert vectors == [
            {"plan": "gold", "tier": 3, "region_name": "Svealand"},
            {"plan": "free", "tier": 1, "region_name": "Vestlandet"},
        ]
        assert [request[0] for request in db.requests] == ["batch", "batch", "query"]

    def test_a_joined_table_named_as_the_statements_first_step_is_read(self):
        b = declare("b", {"id": "int", "label": "varchar(8)"}, ["id"])
        db = FakeConnection(owners, b)
        db.insert(owners, OWNERS)
        db.insert(b, [{"id": 100, "label": "north"}])
        directory = declare("directory", {"owner_id": "int", "listed": "int"}, ["owner_id"])
        query = directory.select(["owner_id"]).join(
            owners.select(["tier"]).join(
                b.select(["label"]), left_on=["region_id"], right_on=["id"]
            ),
            on=["owner_id"],
        )

        vectors = plan_of(query).read(db, [{"owner_id": 10}, {"owner_id": 20}], allow_missing=True)

        assert [vector["label"] for vector in vectors] == ["north", None]
        assert "WITH `b1` AS (" in db.statements()[0] and "JOIN `b` AS `j2`" in db.statements()[0]

    def test_a_text_or_blob_or_bit_column_under_a_join_cannot_be_read(self):
        for kind in ("text", "blob", "bit(8)"):
            notes = declare("notes", {"region_id": "int", "note": kind}, ["region_id"])
            query = accounts.select(["plan"]).join(
                owners.select(["tier"]).join(notes.select(["note"]), on=["region_id"]),
                on=["owner_id"],
            )

            with pytest.raises(errors.UnservableError, match="column note of table notes is a"):
                plan_of(query)

    def test_a_mix_of_inner_and_left_joins_is_refused(self):
        query = accounts.select(["plan"]).join(
            owners.select(["tier"]).join(
                regions.select(["region_name"]).join(
                    countries.select(["country_name"]), on=["country_id"], join_type="inner"
                ),
                on=["region_id"],
                join_type="left",
            ),
            on=["owner_id"],
        )

        with pytest.raises(errors.MixedJoinSubtreeError):
            plan_of(query)

    def test_features_under_a_table_of_labels_cannot_be_read(self):
        query = accounts.select(["plan"]).join(
            owners.select(["tier"]).join(regions.select(["region_name"]), on=["region_id"]),
            on=["owner_id"],
        )

        with pytest.raises(errors.UnservableKeyError, match="owners"):
            plan_of(query, labels=["tier"])


class TestEntries:
    def plan(self):
        return plan_of(
            accounts.select(["plan"])
            .join(limits.select(["daily_limit"]), on=["account_id"])
            .join(spend(), on=["account_id"], prefix="h_")
        )

    @pytest.mark.parametrize("entry", [{}, None, [("account_id", 1)], {"account_id": None}])
    def test_an_entry_is_a_dict_with_values(self, db, entry):
        with pytest.raises(errors.EntryError):
            self.plan().read(db, [entry])
        assert db.requests == []

    def test_a_name_that_is_no_serving_key_is_refused(self, db):
        with pytest.raises(errors.EntryError, match="'user' is not a serving key.*'account_id'"):
            self.plan().read(db, [{"account_id": 1, "user": 2}])
        assert db.requests == []

    def test_the_columns_of_one_key_come_together_or_not_at_all(self, db):
        pairs = declare("pairs", {"a": "int", "b": "int", "n": "int"}, ["a", "b"])
        plan = plan_of(
            accounts.select(["plan"]).join(
                pairs.select(["n"]), left_on=["account_id", "owner_id"], right_on=["a", "b"]
            )
        )

        with pytest.raises(errors.EntryError, match="give all of them or none"):
            plan.read(db, [{"b": 2}], allow_missing=True)
        assert db.requests == []
        # The other column is taken from the root's row when the entry leaves it out.
        db.create(pairs)
        db.insert(pairs, [{"a": 1, "b": 10, "n": 7}])
        assert plan.read(db, [{"account_id": 1}]) == [{"plan": "gold", "n": 7}]

    def test_a_missing_key_is_refused_before_anything_is_read(self, db):
        plan = plan_of(
            chargebacks.select(["is_fraud"])
            .join(owners.select(["tier"]), on=["owner_id"])
            .join(limits.select(["daily_limit"]), on=["account_id"]),
            labels=["is_fraud"],
        )

        with pytest.raises(errors.EntryError, match="allow_missing=True") as refused:
            plan.read(db, [{"account_id": 1, "owner_id": 10}, {"account_id": 1}])
        assert "entry at 1" in str(refused.value) and "['tier']" in str(refused.value)
        assert db.requests == []
        assert plan.read(db, [{"account_id": 1}], allow_missing=True) == [
            {"tier": None, "daily_limit": 500}
        ]

    def test_a_value_that_is_not_of_the_keys_type_is_refused_without_showing_it(self, db):
        with pytest.raises(errors.EntryError) as refused:
            self.plan().read(db, [{"account_id": "secret-entity"}])

        assert "'account_id'" in str(refused.value) and "bigint" in str(refused.value)
        assert "secret-entity" not in str(refused.value)
        assert refused.value.__cause__ is None and refused.value.__suppress_context__

    def test_values_are_read_by_the_type_of_the_key(self, db):
        plan = self.plan()

        vectors = plan.read(db, [{"account_id": key} for key in ("1", 1.0, np.int64(1))])

        assert [vector["daily_limit"] for vector in vectors] == [500, 500, 500]
        assert len(db.batches()[0]) == 2

    def test_a_missing_row_is_an_error_unless_allowed(self, db):
        with pytest.raises(errors.MissingFeaturesError, match=r"\['daily_limit'\]"):
            self.plan().read(db, [{"account_id": 3}])
        with pytest.raises(errors.MissingFeaturesError, match="entry at 1"):
            self.plan().read(db, [{"account_id": 1}, {"account_id": 3}])

        [vector] = self.plan().read(db, [{"account_id": 3}], allow_missing=True)

        assert (vector["plan"], vector["daily_limit"], vector["h_count"]) == ("free", None, 1)


class TestDeadline:
    """A view of two rounds: the root, then a table by a key of the root's row
    and the statement under it."""

    def plan(self):
        return plan_of(
            accounts.select(["plan"])
            .join(
                owners.select(["tier"]).join(regions.select(["region_name"]), on=["region_id"]),
                on=["owner_id"],
            )
            .join(spend(), on=["account_id"], prefix="h_")
        )

    def test_each_request_gets_the_time_that_is_left(self, db):
        db.delay = 0.02

        [vector] = self.plan().read(db, [{"account_id": 1}], timeout=5)

        assert (vector["tier"], vector["region_name"], vector["h_count"]) == (3, "Svealand", 3)
        assert [request[0] for request in db.requests] == ["batch", "query", "batch", "query"]
        assert all(0 < timeout <= 5 for timeout in db.timeouts)
        assert db.timeouts == sorted(db.timeouts, reverse=True)
        assert db.timeouts[0] - db.timeouts[-1] >= 0.06

    def test_without_a_timeout_each_request_has_the_connections(self, db):
        self.plan().read(db, [{"account_id": 1}])

        assert db.timeouts == [None] * 4

    def test_a_timeout_that_has_passed_sends_nothing(self, db):
        with pytest.raises(errors.UnavailableError, match="within its timeout of 0 seconds"):
            self.plan().read(db, [{"account_id": 1}], timeout=0)
        assert db.requests == []

    def test_a_read_that_runs_out_of_time_stops(self, db):
        # The two requests of the first round start in time, at 0 and 0.2 s;
        # those of the second would start at 0.4 s.
        db.delay = 0.2

        with pytest.raises(errors.UnavailableError) as late:
            self.plan().read(db, [{"account_id": 1}], timeout=0.3)

        assert late.value.status == 0
        assert late.value.message == (
            "the online read did not finish within its timeout of 0.3 seconds"
        )
        assert [request[0] for request in db.requests] == ["batch", "query"]

    def test_an_answer_that_comes_after_the_time_is_up_is_a_timeout(self, db):
        # A connection that takes longer than it is given: the only request
        # of the read is answered, late.
        db.delay = 0.2
        plan = plan_of(accounts.select(["plan"]))

        with pytest.raises(errors.UnavailableError, match="within its timeout of 0.05 seconds"):
            plan.read(db, [{"account_id": 1}], timeout=0.05)
        assert len(db.requests) == 1

    def test_a_read_that_sends_nothing_does_not_run_out_of_time(self, db):
        plan = plan_of(accounts.select(["account_id"]))

        assert plan.read(db, [{"account_id": 1}], timeout=0) == [{"account_id": 1}]
        assert db.requests == []

    def test_a_request_without_an_answer_in_time_is_the_timeout_of_the_read(self, db):
        unanswered = errors.UnavailableError(0, "no answer from the server: timeout")

        def query(sql, database=None, **options):
            time.sleep(options["timeout"])
            raise unanswered

        db.query = query

        with pytest.raises(errors.UnavailableError, match="within its timeout of 0.05") as late:
            self.plan().read(db, [{"account_id": 1}], timeout=0.05)
        assert late.value.__cause__ is unanswered

    def test_a_server_that_is_away_before_the_time_is_up_is_not_a_timeout(self, db):
        away = errors.UnavailableError(0, "cannot connect")

        def query(sql, database=None, **options):
            raise away

        db.query = query

        with pytest.raises(errors.UnavailableError) as raised:
            self.plan().read(db, [{"account_id": 1}], timeout=30)
        assert raised.value is away


class TestRequestsAtOnce:
    """Ported in intent from the tests of the shared pool in hopsworks-api's
    test_vector_server_ronsql.py: results keep their order, requests overlap,
    and no more than the bound are under way."""

    class Slow:
        def __init__(self, rows):
            self.rows = rows
            self.lock = threading.Lock()
            self.under_way = 0
            self.most = 0

        def query(self, sql, database=None, *, arrow=False, types=None, timeout=None):
            with self.lock:
                self.under_way += 1
                self.most = max(self.most, self.under_way)
            time.sleep(0.02)
            with self.lock:
                self.under_way -= 1
            key = int(re.search(r"= (\d+) ", sql).group(1))
            if key == 113:
                raise errors.RonDBError(500, "unlucky")
            return [dict(row, account_id=key) for row in self.rows.get(key, [])]

    @pytest.fixture(autouse=True)
    def requests_in_turn(self):
        """Not here: these tests are of the pool."""

    def plan(self):
        return plan_of(tx.select(["amount"]).collect(2))

    def test_a_batch_of_statements_overlaps_within_the_bound(self):
        rows = {key: [{"ts": ago(minutes=key), "amount": key}] for key in range(1, 41)}
        slow = self.Slow(rows)

        vectors = self.plan().read(slow, [{"account_id": key} for key in range(1, 41)])

        assert [vector["tx_collect"][0]["amount"] for vector in vectors] == list(range(1, 41))
        # The pool's threads and the calling thread.
        assert 1 < slow.most <= serving.MAX_PARALLEL + 1

    def test_the_requests_of_one_read_fit_the_connections_the_client_keeps_open(self):
        """A request beyond them opens a connection, which is closed when it is done."""
        native = pathlib.Path(__file__).parent.parent / "src" / "python.rs"
        kept = int(re.search(r"const MAX_IDLE: usize = (\d+);", native.read_text()).group(1))

        assert serving.MAX_PARALLEL + 1 <= kept

    def test_a_read_goes_on_when_the_pool_is_busy(self, monkeypatch):
        release = threading.Event()
        busy = serving.ThreadPoolExecutor(1)
        monkeypatch.setattr(serving, "_pool", busy)
        busy.submit(release.wait)
        slow = self.Slow({})
        try:
            vectors = self.plan().read(slow, [{"account_id": key} for key in range(1, 6)])
        finally:
            release.set()
            busy.shutdown()

        assert vectors == [{"tx_collect": []}] * 5 and slow.most == 1

    def test_the_child_of_a_fork_gets_a_lock_that_nobody_holds(self, monkeypatch):
        # What the child of a fork finds when another thread held the lock:
        # the lock held, and the thread that would release it gone.
        held = threading.Lock()
        held.acquire()
        monkeypatch.setattr(serving, "_pool_lock", held)
        monkeypatch.setattr(serving, "_pool", None)

        serving._forget_pool()

        assert serving._pool_lock is not held and not serving._pool_lock.locked()
        vectors = self.plan().read(self.Slow({}), [{"account_id": key} for key in (1, 2)])
        assert vectors == [{"tx_collect": []}] * 2
        serving._pool.shutdown()

    def test_one_request_runs_on_the_calling_thread(self):
        threads = []

        class Here:
            def query(self, sql, database=None, *, arrow=False, types=None, timeout=None):
                threads.append(threading.current_thread())
                return []

        assert self.plan().read(Here(), [{"account_id": 1}]) == [{"tx_collect": []}]
        assert threads == [threading.current_thread()]

    def test_an_error_of_one_request_is_the_error_of_the_read(self):
        with pytest.raises(errors.RonDBError, match="unlucky"):
            self.plan().read(self.Slow({}), [{"account_id": key} for key in range(110, 120)])


class TestFilters:
    def test_a_filter_under_or_on_an_aggregate_refuses_the_view(self):
        query = tx.select([]).filter((tx.amount > 1) | (tx.fee > 1)).aggregate({"*": ["count"]})

        with pytest.raises(errors.UnservableError) as refused:
            plan_of(query)
        assert refused.value.code == "COLLECT_UNSUPPORTED_ONLINE_FILTER"

    def test_a_condition_written_elsewhere_on_a_folded_table_is_refused(self):
        query = (
            accounts.select(["plan"])
            .join(tx.select([]).aggregate({"*": ["count"]}), on=["account_id"])
            .join(limits.select(["daily_limit"]).filter(tx.amount > 5), on=["account_id"])
        )

        with pytest.raises(errors.OnlineFilterError, match="filter of table limits reads amount"):
            plan_of(query)

    def test_a_filter_on_a_table_read_by_key_does_not_hide_its_row(self, db):
        plan = plan_of(accounts.select(["plan"]).filter(accounts.plan == "gold"))

        assert plan.read(db, [{"account_id": 2}]) == [{"plan": "free"}]


class TestWhatIsServed:
    def test_labels_are_not_read_and_helpers_have_a_plan_of_their_own(self, db):
        query = (
            chargebacks.select(["is_fraud"])
            .join(accounts.select(["plan", "balance"]), on=["account_id"])
            .join(spend(), on=["account_id"], prefix="h_")
        )

        vectors = plan_of(query, labels=["is_fraud"])
        helpers = plan_of(query, labels=["is_fraud"], features=["balance"])

        assert [type(read) for read in vectors.reads] == [PointRead, AggregateRead]
        assert vectors.read(db, [{"account_id": 2}])[0]["plan"] == "free"
        assert [type(read) for read in helpers.reads] == [PointRead]
        assert helpers.read(db, [{"account_id": 2}]) == [{"balance": 0.0}]
        assert all(name != "chargebacks" for batch in db.batches() for name, _, _ in batch)

    def test_an_aggregate_and_a_collect_of_one_table_are_both_read(self, db):
        # TestSameFeatureGroupTwice of hopsworks-api's test_vector_server_ronsql.py
        plan = plan_of(
            accounts.select(["plan"])
            .join(tx.select([]).aggregate({"*": ["count"]}), on=["account_id"], prefix="h_")
            .join(tx.select(["amount"]).collect(1), on=["account_id"], prefix="last_")
        )

        [vector] = plan.read(db, [{"account_id": 2}])

        assert vector["h_count"] == 1
        assert [row["amount"] for row in vector["last_tx_collect"]] == [9]

    def test_a_helper_of_a_table_under_a_join_is_read_with_its_statement(self, db):
        # TestNestedInferenceHelpers of hopsworks-api's test_vector_server_ronsql.py
        query = owners.select(["tier"]).join(
            owners.select(["country"]).join(regions.select(["region_name"]), on=["region_id"]),
            on=["owner_id"],
            prefix="o_",
        )

        helpers = plan_of(query, features=["region_name"])

        assert [type(read) for read in helpers.reads] == [ChainRead]
        assert helpers.read(db, [{"owner_id": 10}]) == [{"region_name": "Svealand"}]
        assert db.batches() == [] and len(db.statements()) == 1

    def test_the_reads_of_a_view_with_every_shape(self):
        query = (
            accounts.select(["plan"])
            .join(
                owners.select(["tier"]).join(regions.select(["region_name"]), on=["region_id"]),
                on=["owner_id"],
            )
            .join(spend(), on=["account_id"], prefix="h_")
            .join(tx.select(["amount"]).collect(3), on=["account_id"], prefix="last_")
        )

        reads = plan_of(query).reads

        assert [type(read) for read in reads] == [
            PointRead,
            PointRead,
            ChainRead,
            AggregateRead,
            CollectRead,
        ]
        assert [read.node_id for read in reads] == [0, 1, 1, 3, 4]


class TestScan:
    def scan(self, db, query, entry, limit=None, labels=()):
        resolved = resolve(query, AliasConvention.PERSISTED)
        served = [f for f in resolved.features if f.name not in labels]
        return serving.scan_rows(resolved, keys_of(resolved), served, db, entry, limit)

    def collect(self, n=3, ascending=False):
        return accounts.select(["plan"]).join(
            tx.select(["amount"]).collect(n, ascending=ascending),
            on=["account_id"],
            prefix="last_",
        )

    def test_the_rows_of_a_collect(self, db):
        names, rows = self.scan(db, self.collect(), {"account_id": 1})

        assert names == ["account_id", "ts", "amount"]
        assert [row["amount"] for row in rows] == [30, 50, -5]
        assert rows[0] == {"account_id": 1, "ts": TX[0]["ts"], "amount": 30}
        assert " LIMIT 3) " in db.statements()[0] and db.batches() == []

    @pytest.mark.parametrize(("ascending", "amounts"), [(False, [30, 50]), (True, [50, 30])])
    def test_a_limit_keeps_the_most_recent_rows(self, db, ascending, amounts):
        # TestScanRowsRonsql.test_a_limit_keeps_the_most_recent_rows
        _, rows = self.scan(db, self.collect(ascending=ascending), {"account_id": 1}, limit=2)

        assert [row["amount"] for row in rows] == amounts
        assert " LIMIT 2) " in db.statements()[0]

    def test_a_limit_does_not_widen_the_collect(self, db):
        _, rows = self.scan(db, self.collect(n=2), {"account_id": 1}, limit=50)

        assert len(rows) == 2

    @pytest.mark.parametrize("limit", [0, -1, 1.5, "3", True])
    def test_a_limit_is_a_positive_integer(self, db, limit):
        with pytest.raises(ValueError, match="positive integer"):
            self.scan(db, self.collect(), {"account_id": 1}, limit=limit)

    def test_several_collects_are_ambiguous(self, db):
        query = self.collect().join(
            tx.select(["fee"]).collect(2), on=["account_id"], prefix="fees_"
        )

        with pytest.raises(errors.FeatureViewError, match="ambiguous"):
            self.scan(db, query, {"account_id": 1})

    def test_an_aggregate_or_a_join_without_a_collect_is_refused(self, db):
        joined = accounts.select(["plan"]).join(limits.select(["daily_limit"]), on=["account_id"])

        for query in (spend(), joined):
            with pytest.raises(errors.FeatureViewError, match="one collected table"):
                self.scan(db, query, {"account_id": 1}, limit=5)

    def test_the_entity_key_is_required(self, db):
        with pytest.raises(errors.EntryError, match=r"needs the serving keys \['account_id'\]"):
            self.scan(db, tx.select(["amount"]).collect(3), {"account_id": None})

    def test_the_rows_of_one_table(self, db, monkeypatch):
        asked = {}

        def scan(table, columns, limit, index, timeout):
            asked.update(
                table=table.name, columns=columns, limit=limit, index=index, timeout=timeout
            )
            return [{"ts": ago(minutes=5), "amount": 30}, {"ts": ago(minutes=20), "amount": 50}]

        monkeypatch.setattr(db, "_scan_rows", scan, raising=False)

        names, rows = self.scan(db, tx.select(["ts", "amount"]), {"account_id": "1"}, limit=2)

        assert names == ["ts", "amount"]
        assert rows == [
            {"ts": ago(minutes=5), "amount": 30},
            {"ts": ago(minutes=20), "amount": 50},
        ]
        bound = {"values": [1], "inclusive": True}
        assert asked == {
            "table": "tx",
            "columns": ["ts", "amount"],
            "limit": 2,
            "timeout": None,
            "index": {
                "name": "PRIMARY",
                "key_columns": ["account_id", "ts"],
                "order": "desc",
                "ranges": [{"lower": bound, "upper": bound}],
            },
        }
        assert db.requests == []

    def test_a_scan_has_a_timeout(self, db, monkeypatch):
        asked = []
        monkeypatch.setattr(
            db, "_scan_rows", lambda *args: asked.append(args[-1]) or [], raising=False
        )
        collected = accounts.select(["plan"]).join(
            tx.select(["amount"]).collect(3), on=["account_id"], prefix="last_"
        )
        resolved = resolve(collected, AliasConvention.PERSISTED)
        one_table = resolve(tx.select(["amount"]), AliasConvention.PERSISTED)

        def scan(query, timeout):
            return serving.scan_rows(
                query, keys_of(query), query.features, db, {"account_id": 1}, 2, timeout
            )

        scan(resolved, 5)
        scan(one_table, 5)

        assert 0 < db.timeouts[0] <= 5 and 0 < asked[0] <= 5
        for query in (resolved, one_table):
            with pytest.raises(errors.UnavailableError, match="within its timeout of 0 seconds"):
                scan(query, 0)
        assert len(db.requests) == 1

    def test_one_table_needs_a_limit_no_filter_and_a_history(self, db):
        plain = tx.select(["amount"])

        with pytest.raises(ValueError, match="needs a limit"):
            self.scan(db, plain, {"account_id": 1})
        with pytest.raises(errors.FeatureViewError, match="does not apply the filter"):
            self.scan(db, tx.select(["amount"]).filter(tx.amount > 0), {"account_id": 1}, limit=5)
        with pytest.raises(errors.FeatureViewError, match="keeps no history per entity"):
            self.scan(db, accounts.select(["plan"]), {"account_id": 1}, limit=5)

    def test_one_table_needs_an_ordered_index_on_its_key(self, db):
        hashed = hops.Table(
            TableSchema.declare(
                "shop",
                "hashed",
                {"id": "int", "ts": "datetime", "n": "int"},
                ["id", "ts"],
                indexes=[Index("PRIMARY", ("id", "ts"), ordered=False, unique=True)],
            ),
            event_time="ts",
        )

        with pytest.raises(errors.FeatureViewError, match="no ordered index"):
            self.scan(db, hashed.select(["n"]), {"id": 1}, limit=5)
