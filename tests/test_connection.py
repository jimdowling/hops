# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

import datetime as dt
import os
import subprocess
import sys
import warnings
from decimal import Decimal

import pyarrow as pa
import pytest

import hops
from hops.schema import ColumnType, TableSchema
from rest_standin import Standin

SCHEMA_REPLY = {
    "database": "shop",
    "table": "orders",
    "tableId": 12,
    "schemaVersion": 1,
    "columns": [
        {"name": "id", "type": {"kind": "integer", "bits": 64}, "nullable": False},
        {"name": "total", "type": {"kind": "decimal", "precision": 10, "scale": 2}},
    ],
    "primaryKey": ["id"],
    "indexes": [{"name": "PRIMARY", "columns": ["id"], "ordered": True, "unique": True}],
}


@pytest.fixture
def server():
    standin = Standin()
    yield standin
    standin.close()


def test_connecting_sends_nothing_and_checks_what_it_is_given():
    connection = hops.connect("db.example", "app", "secret", database="shop")
    assert connection.database == "shop"
    for arguments, message in [
        (("", "app", "secret"), "host is empty"),
        (("db.example", "", "secret"), "user is empty"),
        (("db.example", "app"), "a user without a password"),
        (("db.example", None, "secret"), "a password without a user"),
        (("db.example", "a:b", "secret"), "user name"),
    ]:
        with pytest.raises(ValueError, match=message):
            hops.connect(*arguments)
    with pytest.raises(ValueError, match="batch_size"):
        hops.connect("db.example", "app", "secret", batch_size=0)
    with pytest.raises(ValueError, match="max_request_bytes"):
        hops.connect("db.example", "app", "secret", max_request_bytes=100)
    with pytest.raises(FileNotFoundError):
        hops.connect("db.example", "app", "secret", ca_file="/no/such/ca.pem")
    for host in ("db.example:4406", "https://db.example", "db.example/0.1.0"):
        with pytest.raises(ValueError, match="the port goes in `port`"):
            hops.connect(host, "app", "secret")
    for host in ("::1", "[::1]", "2001:db8::7", "10.0.0.7", "db.example"):
        hops.connect(host, "app", "secret")


def test_a_ca_file_holds_certificates(tmp_path):
    empty = tmp_path / "ca.pem"
    empty.write_text("not a certificate")
    with pytest.raises(ValueError, match="holds no certificate"):
        hops.connect("db.example", "app", "secret", ca_file=str(empty))


def test_verification_is_on_unless_it_is_turned_off_which_warns():
    with pytest.warns(UserWarning, match="not verified"):
        hops.connect("db.example", "app", "secret", verify=False)


def test_the_connection_is_tls_and_a_server_that_speaks_none_gets_no_request(server):
    connection = hops.connect("127.0.0.1", "app", "secret", port=server.port, timeout=2)
    with pytest.raises(hops.UnavailableError, match="cannot connect"):
        connection.ping()
    assert all(b"secret" not in request.body for request in server.requests)


def test_ping_and_close(server):
    server.reply()
    with server.connection() as connection:
        connection.ping()
    assert (server.requests[0].method, server.requests[0].path) == ("GET", "/0.1.0/ping")
    with pytest.raises(RuntimeError, match="closed"):
        connection.ping()


@pytest.mark.skipif(not hasattr(os, "fork"), reason="the platform has no fork")
def test_a_forked_child_gets_connections_of_its_own(server):
    server.reply()
    server.reply()
    connection = server.connection()
    connection.ping()
    parents = connection._client
    with warnings.catch_warnings():
        # Python warns of a fork with the stand-in's thread running.
        warnings.simplefilter("ignore", DeprecationWarning)
        child = os.fork()
    if child == 0:
        # Whatever happens, the child ends here and not in pytest.
        code = 4
        try:
            replaced = connection._client is not parents
            connection.ping()
            code = 0 if replaced else 3
        finally:
            os._exit(code)
    _, status = os.waitpid(child, 0)
    assert os.waitstatus_to_exitcode(status) == 0
    assert connection._client is parents
    assert [request.path for request in server.requests] == ["/0.1.0/ping"] * 2


def test_a_closed_connection_stays_closed_in_a_child(server):
    connection = server.connection()
    connection.close()
    connection._reopen()
    with pytest.raises(RuntimeError, match="closed"):
        connection.ping()


def test_a_table_gets_its_schema_from_the_server(server):
    server.reply(SCHEMA_REPLY)
    table = server.connection().table("orders", event_time=None)
    assert (server.requests[0].method, server.requests[0].path) == (
        "GET",
        "/0.1.0/shop/orders/schema",
    )
    assert isinstance(table, hops.Table)
    assert (table.database, table.name, table.primary_key) == ("shop", "orders", ("id",))
    assert table.schema.column("total").type.kind == "decimal"
    assert table.schema.table_id == 12
    server.reply('{"code": 200, "operationId": "", "data": {"id": 7, "total": 12.50}}')
    row = table.get({"id": 7})
    assert row == {"id": 7, "total": Decimal("12.50")}


def test_a_table_names_its_database_in_three_ways(server):
    for _ in range(3):
        server.reply(SCHEMA_REPLY | {"database": "crm"})
    server.connection().table("crm.orders")
    server.connection().table("orders", database="crm")
    server.connection(database="crm").table("orders")
    assert [request.path for request in server.requests] == ["/0.1.0/crm/orders/schema"] * 3
    with pytest.raises(ValueError, match="no database"):
        server.connection(database=None).table("orders")
    with pytest.raises(ValueError, match="not in database"):
        server.connection().table("crm.orders", database="shop")


def test_a_server_without_the_schema_call_asks_for_a_declared_schema(server):
    server.reply("<html>\n<head><title>404 Not Found</title></head>\n</html>", 404)
    with pytest.raises(hops.RonDBError, match="declare the table's columns") as raised:
        server.connection().table("orders")
    assert raised.value.status == 404
    assert type(raised.value) is hops.RonDBError


def test_a_refused_schema_call_says_what_it_needs_and_how_to_do_without(server):
    server.reply("the user lacks a privilege that the request needs", 401)
    with pytest.raises(hops.AuthError) as raised:
        server.connection().table("orders")
    assert raised.value.status == 401
    assert raised.value.message == (
        "the user lacks a privilege that the request needs. Reading the schema of shop.orders "
        "needs the table to exist and SELECT on all its columns; without that, declare the "
        "table's columns with schema= and primary_key="
    )


def test_a_table_without_a_primary_key_is_refused(server):
    server.reply(SCHEMA_REPLY | {"primaryKey": [], "indexes": []})
    with pytest.raises(ValueError, match="hops needs a table with a primary key"):
        server.connection().table("orders")


def test_a_declared_schema_asks_the_server_nothing(server):
    connection = server.connection()
    table = connection.table(
        "orders", schema={"id": "bigint", "day": "date"}, primary_key=["id"], event_time="day"
    )
    assert table.schema.column_names == ("id", "day")
    assert table.event_time == "day"
    declared = TableSchema.declare("crm", "people", {"id": "int", "name": "varchar(64)"}, ["id"])
    assert connection.table("crm.people", schema=declared).schema is declared
    assert server.requests == []
    for arguments, message in [
        ({"schema": {"id": "bigint"}}, "needs primary_key"),
        ({"schema": declared}, "the schema is of crm.people, not shop.orders"),
        ({"primary_key": ["id"]}, "goes with a schema given as columns"),
    ]:
        with pytest.raises(ValueError, match=message):
            connection.table("orders", **arguments)
    with pytest.raises(ValueError, match="belongs to the TableSchema"):
        connection.table("crm.people", schema=declared, primary_key=["id"])


def test_a_query_returns_rows_or_an_arrow_table(server):
    reply = '{"data":\n[{"customer":"ada","spent":12.5000,"last":"2026-01-02"}\n]\n}\n'
    for _ in range(3):
        server.reply(reply)
    connection = server.connection()
    sql = "select customer, avg(total) as spent, max(day) as last from orders group by customer"
    assert connection.query(sql) == [{"customer": "ada", "spent": 12.5, "last": "2026-01-02"}]
    assert server.requests[0].json == {
        "query": sql + ";",
        "database": "shop",
        "outputFormat": "JSON",
    }
    types = {"spent": "decimal(14,4)", "last": "date"}
    [row] = connection.query(sql, "crm", types=types)
    assert (str(row["spent"]), row["last"]) == ("12.5000", dt.date(2026, 1, 2))
    assert server.requests[1].json["database"] == "crm"
    table = connection.query(sql, arrow=True, types=types)
    assert isinstance(table, pa.Table)
    assert table.schema.types == [pa.string(), pa.decimal128(14, 4), pa.date32()]
    with pytest.raises(ValueError, match="no database"):
        server.connection(database=None).query(sql)


def test_a_batch_read_returns_rows_or_none_in_the_order_of_its_operations(server):
    connection = server.connection()
    orders = connection.table(
        "orders", schema={"id": "int", "total": "decimal(10,2)"}, primary_key=["id"]
    )
    people = connection.table(
        "crm.people", schema={"id": "int", "name": "varchar(64)"}, primary_key=["id"]
    )
    # The request holds the operations by table and columns read, each in its first place:
    # whole rows of orders, then people, then one column of orders.
    server.reply(
        '{"result": [{"code": 200, "body": {"data": {"id": 1, "total": 1.50}}},'
        ' {"code": 404, "body": {"data": {}}},'
        ' {"code": 200, "body": {"data": {"id": 9, "name": "ada"}}},'
        ' {"code": 200, "body": {"data": {"total": 2.00}}}]}'
    )
    rows = connection._batch_read(
        [
            (orders, {"id": 1}, None),
            (people, {"id": 9}, None),
            (orders, {"id": 2}, ["total"]),
            (orders, {"id": 3}, None),
        ]
    )
    assert rows == [
        {"id": 1, "total": Decimal("1.50")},
        {"id": 9, "name": "ada"},
        {"total": Decimal("2.00")},
        None,
    ]
    assert len(server.requests) == 1
    assert [
        (operation["relative-url"], operation["body"]["filters"][0]["value"])
        for operation in server.requests[0].operations
    ] == [
        ("shop/orders/pk-read", 1),
        ("shop/orders/pk-read", 3),
        ("crm/people/pk-read", 9),
        ("shop/orders/pk-read", 2),
    ]
    assert connection._batch_read([]) == []


def test_the_library_imports_without_the_compiled_extension():
    program = (
        "import sys\n"
        "sys.modules['hops._native'] = None\n"
        "import hops\n"
        "table = hops.Table.declare('shop', 'orders', {'id': 'int', 'n': 'int'}, ['id'])\n"
        "assert table.primary_key == ('id',)\n"
        "try:\n"
        "    hops.connect('db.example', 'app', 'secret')\n"
        "except ImportError:\n"
        "    print('no extension')\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", program], capture_output=True, text=True, check=False
    )
    assert (done.returncode, done.stdout.strip()) == (0, "no extension"), done.stderr


def test_float_with_a_precision_is_single_or_double_as_mysql_reads_it(server):
    types = ("float", "float(24)", "float(25)", "float(53)", "float(7,3)", "float unsigned")
    kinds = [ColumnType.parse(text).kind for text in types]
    assert kinds == ["float", "float", "double", "double", "float", "float"]
    with pytest.raises(ValueError, match="float\\(54\\)"):
        ColumnType.parse("float(54)")
    table = server.connection().table(
        "t", schema={"id": "int", "v": "float(53)"}, primary_key=["id"]
    )
    server.reply({"result": [{"code": 200}]})
    # 16777217 is not a value of a single precision float.
    table.insert({"id": 1, "v": 16777217})
    written = server.requests[0].operations[0]["body"]["writeColumns"]
    assert written == [{"column": "v", "value": 16777217.0}]


def test_a_table_that_a_server_without_logins_does_not_have_is_not_found(server):
    server.reply("Table does not exist. Database: shop Table: orders", 404)
    with pytest.raises(hops.NotFoundError, match="Table does not exist"):
        server.connection().table("orders")


def test_a_schema_read_from_a_server_is_of_one_table_at_one_version():
    stored = TableSchema.from_json(SCHEMA_REPLY)
    assert stored.check_declared(TableSchema.from_json(SCHEMA_REPLY)) == []
    altered = TableSchema.from_json(SCHEMA_REPLY | {"schemaVersion": 2})
    replaced = TableSchema.from_json(SCHEMA_REPLY | {"tableId": 13})
    assert not stored.is_before(stored)
    assert stored.is_before(altered) and stored.is_before(replaced)
    # The table with its columns as they were is no other table to what reads them.
    assert altered.check_declared(stored) == replaced.check_declared(stored) == []
    columns = [dict(column) for column in SCHEMA_REPLY["columns"]]
    last = columns.pop()
    fewer = TableSchema.from_json(SCHEMA_REPLY | {"schemaVersion": 2, "columns": columns})
    assert fewer.check_declared(stored) == []
    wider = dict(last, type=dict(last["type"], kind="string", length=99))
    retyped = TableSchema.from_json(
        SCHEMA_REPLY | {"schemaVersion": 2, "columns": [*columns, wider]}
    )
    [difference] = retyped.check_declared(stored)
    assert difference.startswith(f"column {last['name']!r} is ") and "saved as" in difference
    declared = TableSchema.declare(
        "shop", "orders", {"id": "bigint", "total": "decimal(10,2)"}, ["id"]
    )
    assert altered.check_declared(declared) == []
