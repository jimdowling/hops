# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""Feature views made, saved and loaded through a connection, and the timeout of
its reads. The connection is a real one, to a stand-in for the REST server."""

import json
import os
import time
import warnings
from datetime import timedelta

import pytest

import hops
from hops import errors, serving
from hops.errors import FeatureViewError
from hops.schema import Index, TableSchema
from rest_standin import Standin


@pytest.fixture
def server():
    standin = Standin()
    yield standin
    standin.close()


@pytest.fixture
def requests_in_turn(monkeypatch):
    """The requests of a round one after the other, so that the stand-in's
    replies are taken in a known order."""
    monkeypatch.setattr(serving, "_at_once", lambda calls: [call() for call in calls])


def tables(connection=None):
    accounts = hops.Table.declare(
        "shop",
        "accounts",
        {"account_id": "bigint", "plan": "varchar(16)", "balance": "decimal(12,2)"},
        ["account_id"],
        connection=connection,
    )
    tx = hops.Table.declare(
        "shop",
        "tx",
        {"account_id": "bigint", "ts": "datetime(6)", "amount": "int", "category": "varchar(8)"},
        ["account_id", "ts"],
        event_time="ts",
        connection=connection,
    )
    return accounts, tx


def query(accounts, tx):
    spent = tx.select([]).filter(tx.amount > 0)
    spent.aggregate({"*": ["count"], "amount": ["sum"]}, window=timedelta(hours=1))
    return accounts.select(["plan", "balance"]).join(spent, on=["account_id"], prefix="h_")


def by_text(tx):
    """A view that no statement serves: an aggregate filtered on a string."""
    return tx.select([]).filter(tx.category == "food").aggregate({"*": ["count"]})


def schema_reply(table, **changed):
    return table.schema.to_json() | changed


def two_tables(connection):
    accounts = hops.Table.declare(
        "shop",
        "accounts",
        {"account_id": "bigint", "plan": "varchar(16)", "region": "bigint"},
        ["account_id"],
        connection=connection,
    )
    limits = hops.Table.declare(
        "shop",
        "limits",
        {"account_id": "bigint", "daily": "int", "monthly": "int"},
        ["account_id"],
        connection=connection,
    )
    return accounts, limits


class TestSeveralTablesByKey:
    """A view whose tables are all read by primary key, with the keys in the entry."""

    def view(self, server, features=("plan", "account_id"), joined=("daily", "monthly")):
        connection = server.connection()
        accounts, limits = two_tables(connection)
        query = accounts.select(list(features)).join(
            limits.select(list(joined)), on=["account_id"], prefix="l_"
        )
        return connection.create_feature_view("limits", query, 1)

    def test_one_request_reads_both_tables_and_each_key_once(self, server):
        fv = self.view(server)
        server.found(
            {"plan": "gold"},
            {"plan": "free"},
            {"daily": 10, "monthly": 300},
            {"daily": 1, "monthly": 30},
        )

        vectors = fv.get_feature_vectors([{"account_id": 7}, {"account_id": 8}, {"account_id": 7}])

        assert vectors == [["gold", 7, 10, 300], ["free", 8, 1, 30], ["gold", 7, 10, 300]]
        [request] = server.requests
        assert [o["relative-url"] for o in request.operations] == [
            "shop/accounts/pk-read",
            "shop/accounts/pk-read",
            "shop/limits/pk-read",
            "shop/limits/pk-read",
        ]

    def test_a_row_that_is_missing(self, server):
        fv = self.view(server)
        server.found({"plan": "gold"}, None)
        with pytest.raises(errors.MissingFeaturesError, match=r"\['l_daily', 'l_monthly'\]"):
            fv.get_feature_vector({"account_id": 7})

        server.found({"plan": "gold"}, None)
        assert fv.get_feature_vector({"account_id": 7}, allow_missing=True) == [
            "gold",
            7,
            None,
            None,
        ]
        server.found(None, {"daily": 10, "monthly": 300}, None, None)
        with pytest.raises(errors.MissingFeaturesError, match="of the entry at 0"):
            fv.get_feature_vectors([{"account_id": 7}, {"account_id": 8}])

    def test_it_gives_what_the_read_with_a_dict_per_row_gives(self, server, monkeypatch):
        fv = self.view(server)
        entries = [{"account_id": n} for n in (3, 4, 3)]
        replies = ({"plan": "a"}, {"plan": "b"}, {"daily": 1, "monthly": 2}, None)

        server.found(*replies)
        by_values = fv.get_feature_vectors(entries, allow_missing=True)
        monkeypatch.setattr(serving.ServingPlan, "read_values", lambda *args, **kwargs: None)
        server.found(*replies)
        by_rows = fv.get_feature_vectors(entries, allow_missing=True)

        assert by_values == by_rows == [["a", 3, 1, 2], ["b", 4, None, None], ["a", 3, 1, 2]]
        assert server.requests[0].operations == server.requests[1].operations

    def test_a_key_taken_from_the_other_table_is_read_in_two_rounds(self, server, requests_in_turn):
        connection = server.connection()
        accounts, _ = two_tables(connection)
        regions = hops.Table.declare(
            "shop", "regions", {"region": "bigint", "tax": "int"}, ["region"], connection=connection
        )
        query = accounts.select(["plan"]).join(regions.select(["tax"]), on=["region"], prefix="r_")
        fv = connection.create_feature_view("taxed", query, 1)
        server.found({"plan": "gold", "region": 4})
        server.found({"tax": 25})

        assert fv.get_feature_vector({"account_id": 7}) == ["gold", 25]
        assert len(server.requests) == 2


class TestCreate:
    def test_a_view_reads_through_the_connection_that_made_it(self, server, requests_in_turn):
        connection = server.connection()
        accounts, tx = tables()

        fv = connection.create_feature_view(
            "accounts", query(accounts, tx), 2, inference_helper_columns=["balance"]
        )

        assert isinstance(fv, hops.FeatureView) and fv.connection is connection
        assert (fv.name, fv.version, fv.inference_helper_columns) == ("accounts", 2, ["balance"])
        assert server.requests == []
        server.found({"plan": "gold"})
        server.reply('{"data": [{"count": 3, "amount_sum": 75}]}')
        assert fv.get_feature_vector({"account_id": 7}) == ["gold", 3, 75]
        read, statement = server.requests
        assert [o["relative-url"] for o in read.operations] == ["shop/accounts/pk-read"]
        assert read.operations[0]["body"]["readColumns"] == [{"column": "plan"}]
        assert statement.json["database"] == "shop"
        assert statement.json["query"].startswith(
            "SELECT COUNT(*) AS `count`, SUM(`amount`) AS `amount_sum` FROM `tx` WHERE "
            "`account_id` = 7 AND `amount` > 0 AND `ts` >= '"
        )

    def test_a_table_of_a_connection_to_another_server_is_warned_of(self, server, requests_in_turn):
        connection = server.connection()
        elsewhere = hops.connect("other.example", "app", "secret", database="shop")
        accounts, _ = tables(elsewhere)
        same, _ = tables(hops.connect("db.example", "app", "secret", database="shop"))
        fv = connection.create_feature_view("accounts", accounts.select(["plan"]), 1)
        quiet = connection.create_feature_view("accounts", same.select(["plan"]), 2)

        server.found({"plan": "gold"})
        with pytest.warns(UserWarning, match="other.example:4406.*to db.example:4406") as caught:
            assert fv.get_feature_vector({"account_id": 7}) == ["gold"]
        assert caught[0].filename == __file__
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for view in (fv, quiet):
                server.found({"plan": "gold"})
                assert view.get_feature_vector({"account_id": 7}) == ["gold"]

    def test_the_roles_and_the_description_are_the_views(self, server):
        accounts, tx = tables()

        fv = server.connection().create_feature_view(
            "accounts",
            query(accounts, tx),
            1,
            labels=["plan"],
            training_helper_columns=["balance"],
            description="per account",
        )

        assert (fv.labels, fv.training_helper_columns) == (["plan"], ["balance"])
        assert fv.description == "per account"
        with pytest.raises(FeatureViewError, match="not a feature"):
            server.connection().create_feature_view("x", query(accounts, tx), 1, labels=["no"])

    def test_a_view_that_cannot_be_served_is_refused_when_it_is_made(self, server):
        _, tx = tables()

        with pytest.raises(errors.UnservableError, match="string column category"):
            server.connection().create_feature_view("food", by_text(tx), 1)

    def test_a_view_for_offline_reads_is_made_and_refuses_its_first_online_read(self, server):
        _, tx = tables()

        fv = server.connection().create_feature_view("food", by_text(tx), 1, online=False)

        with pytest.raises(errors.StringFilterOnlineError):
            fv.get_feature_vector({"account_id": 1})
        assert server.requests == []


class TestSave:
    def view(self):
        accounts, tx = tables()
        return hops.FeatureView(
            "accounts", query(accounts, tx), 3, inference_helper_columns=["balance"]
        )

    def test_the_file_is_the_json_of_the_view(self, tmp_path):
        fv = self.view()
        path = tmp_path / "accounts.json"

        fv.save(path)

        document = json.loads(path.read_text(encoding="utf-8"))
        assert document == fv.to_dict() and document["formatVersion"] == 3
        assert hops.FeatureView.from_dict(document).to_dict() == fv.to_dict()
        assert os.listdir(tmp_path) == ["accounts.json"]

    def test_a_file_that_exists_is_replaced(self, tmp_path):
        path = tmp_path / "accounts.json"
        path.write_text("an older view")

        self.view().save(str(path))

        assert json.loads(path.read_text())["name"] == "accounts"
        assert os.listdir(tmp_path) == ["accounts.json"]

    def test_a_save_that_fails_leaves_the_old_file_and_nothing_else(self, tmp_path, monkeypatch):
        path = tmp_path / "accounts.json"
        path.write_text("an older view")

        def full(source, target):
            raise OSError("no space left on device")

        monkeypatch.setattr(os, "replace", full)

        with pytest.raises(OSError, match="no space left"):
            self.view().save(path)
        assert path.read_text() == "an older view"
        assert os.listdir(tmp_path) == ["accounts.json"]


class TestLoad:
    def saved(self, tmp_path):
        accounts, tx = tables()
        fv = hops.FeatureView(
            "accounts", query(accounts, tx), 3, inference_helper_columns=["balance"]
        )
        path = tmp_path / "accounts.json"
        fv.save(path)
        return fv, path, accounts, tx

    def test_a_loaded_view_is_the_saved_one_on_this_connection(
        self, server, tmp_path, requests_in_turn
    ):
        fv, path, accounts, tx = self.saved(tmp_path)
        connection = server.connection()
        server.reply(schema_reply(accounts))
        server.reply(schema_reply(tx))

        loaded = connection.load_feature_view(path)

        assert [(request.method, request.path) for request in server.requests] == [
            ("GET", "/0.1.0/shop/accounts/schema"),
            ("GET", "/0.1.0/shop/tx/schema"),
        ]
        assert loaded.to_dict() == fv.to_dict()
        assert loaded.connection is connection
        assert loaded.query.joins[0].query.table.event_time == "ts"
        assert [f.name for f in loaded.vector_features] == ["plan", "h_count", "h_amount_sum"]
        server.found({"plan": "free"})
        server.reply('{"data": [{"count": 0, "amount_sum": null}]}')
        assert loaded.get_feature_vector({"account_id": 9}) == ["free", 0, None]

    def test_a_changed_primary_key_is_refused(self, server, tmp_path):
        _, path, accounts, tx = self.saved(tmp_path)
        server.reply(schema_reply(accounts))
        server.reply(schema_reply(tx, primaryKey=["account_id", "ts", "category"]))

        with pytest.raises(FeatureViewError) as refused:
            server.connection().load_feature_view(path)

        message = str(refused.value)
        assert "table shop.tx is not as the feature view" in message
        assert "primary key is ['account_id', 'ts', 'category']" in message
        assert "declared as ['account_id', 'ts']" in message

    def test_a_column_that_is_gone_or_of_another_kind_is_refused(self, server, tmp_path):
        _, path, accounts, _ = self.saved(tmp_path)
        columns = [
            column | {"type": {"kind": "integer", "bits": 32}}
            for column in schema_reply(accounts)["columns"]
            if column["name"] != "balance"
        ]
        server.reply(schema_reply(accounts, columns=columns))

        with pytest.raises(FeatureViewError) as refused:
            server.connection().load_feature_view(path)

        message = str(refused.value)
        assert "shop.accounts" in message and "no column 'balance'" in message
        assert "column 'plan' is integer, declared as string" in message
        assert len(server.requests) == 1

    def test_a_table_without_a_primary_key_now_is_refused(self, server, tmp_path):
        _, path, accounts, _ = self.saved(tmp_path)
        server.reply(schema_reply(accounts, primaryKey=[]))

        with pytest.raises(FeatureViewError, match="it has no primary key"):
            server.connection().load_feature_view(path)

    @pytest.mark.parametrize(
        ("status", "body", "reason"),
        [
            (404, "<html><head><title>404 Not Found</title></head></html>", "no schema call"),
            (401, "the user lacks a privilege that the request needs", "may not read all"),
        ],
    )
    def test_a_schema_the_server_does_not_give_is_not_compared(
        self, server, tmp_path, status, body, reason
    ):
        fv, path, _, _ = self.saved(tmp_path)
        server.reply(body, status)
        server.reply(body, status)

        with pytest.warns(UserWarning, match=reason) as warned:
            loaded = server.connection().load_feature_view(path)

        assert loaded.to_dict() == fv.to_dict()
        assert [str(warning.message).split(" is not compared")[0] for warning in warned] == [
            "table shop.accounts",
            "table shop.tx",
        ]

    def test_a_server_that_does_not_answer_is_an_error(self, server, tmp_path):
        _, path, _, _ = self.saved(tmp_path)
        server.reply("down for maintenance", 503)

        with pytest.raises(hops.UnavailableError):
            server.connection().load_feature_view(path)

    def test_a_file_of_another_format_is_refused(self, server, tmp_path):
        fv, path, _, _ = self.saved(tmp_path)
        path.write_text(json.dumps(fv.to_dict() | {"formatVersion": 99}))

        with pytest.raises(FeatureViewError, match="format version 99"):
            server.connection().load_feature_view(path)
        assert server.requests == []


class TestTimeouts:
    def orders(self, connection):
        return connection.table("orders", schema={"id": "int", "total": "int"}, primary_key=["id"])

    def test_a_query_without_an_answer_in_its_timeout_is_unavailable(self, server):
        connection = server.connection()
        server.reply('{"data": [{"n": 1}]}', delay=0.5)
        server.reply('{"data": [{"n": 1}]}', delay=0.05)

        started = time.monotonic()
        with pytest.raises(hops.UnavailableError, match="no answer"):
            connection.query("select count(*) as n from orders", timeout=0.1)
        assert time.monotonic() - started < 0.4
        assert connection.query("select count(*) as n from orders", timeout=2) == [{"n": 1}]

    def test_a_batch_read_of_several_requests_has_one_timeout_for_all(self, server):
        connection = server.connection(batch_rows=1)
        connection._batch_size = 1
        orders = self.orders(connection)
        operations = [(orders, {"id": key}, ["total"]) for key in (1, 2, 3)]
        for _ in operations:
            server.reply('{"result": [{"code": 200, "body": {"data": {"total": 5}}}]}', delay=0.3)

        started = time.monotonic()
        with pytest.raises(hops.UnavailableError):
            connection._batch_read(operations, timeout=0.45)

        # The second request had the 0.15 s that were left, not 0.45 s of its own.
        assert time.monotonic() - started < 0.6
        assert len(server.requests) == 2

    def test_a_batch_read_without_a_timeout_takes_what_it_takes(self, server):
        connection = server.connection(batch_rows=1)
        connection._batch_size = 1
        orders = self.orders(connection)
        for _ in range(2):
            server.reply('{"result": [{"code": 200, "body": {"data": {"total": 5}}}]}', delay=0.05)

        rows = connection._batch_read([(orders, {"id": key}, ["total"]) for key in (1, 2)])

        assert rows == [{"total": 5}, {"total": 5}]

    def test_a_batch_read_whose_time_is_up_sends_nothing_more(self, server):
        connection = server.connection()
        orders = self.orders(connection)

        with pytest.raises(hops.UnavailableError, match="within 0 seconds"):
            connection._batch_read([(orders, {"id": 1}, ["total"])], timeout=0)
        assert server.requests == []

    def test_a_table_scan_has_a_timeout(self, server):
        orders = self.orders(server.connection())
        server.reply('{"data": [{"id": 1, "total": 5}]}', delay=0.5)

        with pytest.raises(hops.UnavailableError, match="no answer"):
            orders.scan(["id", "total"], timeout=0.1)


def test_the_rows_of_one_table_are_read_with_the_connection_of_the_view(server):
    other = Standin()
    try:
        orders = server.connection().table(
            "events",
            schema=TableSchema.declare(
                "shop",
                "events",
                {"id": "int", "ts": "datetime", "n": "int"},
                ["id", "ts"],
                indexes=[Index("PRIMARY", ("id", "ts"), ordered=True, unique=True)],
            ),
            event_time="ts",
        )
        fv = hops.FeatureView("events", orders.select(["n"]), 1, connection=other.connection())
        other.reply({"data": [{"n": 5}]})

        assert fv.scan_vectors({"id": 1}, limit=1, return_type="list") == [{"n": 5}]
        assert (len(other.requests), len(server.requests)) == (1, 0)
    finally:
        other.close()
