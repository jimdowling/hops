# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""What the native core sends for each column type and what it makes of each reply.

The stand-in server runs in a thread of this process, so every call here also shows that the
GIL is released while a request is under way."""

import datetime as dt
import os
import signal
import threading
import time
from decimal import Decimal

import pyarrow as pa
import pytest

import hops
from hops import _native
from rest_standin import Standin, closed_port

UTC = dt.timezone.utc

# name, kind, bits, unsigned, precision, scale, character set
COLUMNS = [
    ("id", "integer", 64, True, 0, 0, ""),
    ("tiny", "integer", 8, False, 0, 0, ""),
    ("n", "integer", 32, False, 0, 0, ""),
    ("ratio", "float", 0, False, 0, 0, ""),
    ("score", "double", 0, False, 0, 0, ""),
    ("price", "decimal", 0, False, 10, 2, ""),
    ("name", "string", 0, False, 0, 0, ""),
    ("raw", "binary", 0, False, 0, 0, ""),
    ("day", "date", 0, False, 0, 0, ""),
    ("at", "datetime", 0, False, 0, 6, ""),
    ("seen", "timestamp", 0, False, 0, 6, ""),
    ("ok", "boolean", 0, False, 0, 0, ""),
    ("nap", "time", 0, False, 0, 0, ""),
    ("yr", "year", 0, False, 0, 0, ""),
    ("flags", "bit", 0, False, 0, 0, ""),
]
TABLE = _native.Table("shop", "all", COLUMNS, ["id"])

# A row as a key read prints it: a decimal and a whole-number double as bare numbers.
ROW = """{"id": 18446744073709551615, "tiny": -128, "n": 7, "ratio": 1.1, "score": 10,
 "price": 12.50, "name": "sn\\u00f6", "raw": "AP8Q", "day": "2026-01-02",
 "at": "2026-01-02 03:04:05.123456", "seen": "2026-01-02 03:04:05.5", "ok": 1,
 "nap": "01:02:03", "yr": 2026, "flags": "BQ==", "undeclared": 1.50, "gone": null}"""
READ = {
    "id": 2**64 - 1,
    "tiny": -128,
    "n": 7,
    "ratio": 1.1,
    "score": 10.0,
    "price": Decimal("12.50"),
    "name": "snö",
    "raw": b"\x00\xff\x10",
    "day": dt.date(2026, 1, 2),
    "at": dt.datetime(2026, 1, 2, 3, 4, 5, 123456),
    "seen": dt.datetime(2026, 1, 2, 3, 4, 5, 500000, tzinfo=UTC),
    "ok": True,
    "nap": "01:02:03",
    "yr": 2026,
    "flags": b"\x05",
}


@pytest.fixture
def server():
    standin = Standin()
    yield standin
    standin.close()


def batch(**columns):
    return pa.RecordBatch.from_pydict(columns)


def written(request):
    """The written columns of each row of a write request, as name to value."""
    return [
        {column["column"]: column["value"] for column in operation["body"]["writeColumns"]}
        for operation in request.operations
    ]


def test_every_type_is_written_as_the_server_reads_it(server):
    stockholm = dt.timezone(dt.timedelta(hours=2))
    rows = batch(
        id=pa.array([2**64 - 1], pa.uint64()),
        tiny=pa.array([-128], pa.int8()),
        n=[7],
        ratio=pa.array([1.1], pa.float32()),
        score=[0.1],
        price=[Decimal("12.50")],
        name=['snö "quoted"\n'],
        raw=[b"\x00\xff\x10"],
        day=[dt.date(2026, 1, 2)],
        at=[dt.datetime(2026, 1, 2, 3, 4, 5, 123456)],
        seen=[dt.datetime(2026, 1, 2, 3, 4, 5, 123456, tzinfo=stockholm)],
        ok=[True],
        nap=[dt.time(1, 2, 3, 4)],
        yr=[2026],
    )
    server.written(200)
    assert server.client().write(TABLE, "insert", rows) == 1
    request = server.requests[0]
    assert (request.method, request.path) == ("POST", "/0.1.0/batchwrite")
    operation = request.operations[0]
    assert operation["method"] == "POST"
    assert operation["relative-url"] == "shop/all/pk-insert"
    assert operation["body"]["filters"] == [{"column": "id", "value": 2**64 - 1}]
    assert written(request) == [
        {
            "tiny": -128,
            "n": 7,
            "ratio": 1.1,
            "score": 0.1,
            "price": "12.50",
            "name": 'snö "quoted"\n',
            "raw": "AP8Q",
            "day": "2026-01-02",
            "at": "2026-01-02 03:04:05.123456",
            "seen": "2026-01-02 01:04:05.123456",
            "ok": 1,
            "nap": "01:02:03.000004",
            "yr": 2026,
        }
    ]
    assert b'"value":18446744073709551615}' in request.body


def test_the_arrow_types_of_dataframes_go_into_the_columns_type(server):
    rows = batch(
        id=pa.array([1, 2], pa.int64()),
        # What pandas makes of an integer column with a missing value.
        n=pa.array([3.0, None], pa.float64()),
        name=pa.array(["a", "b"], pa.large_string()),
        at=pa.array([1_767_323_045_123_456_789, None], pa.timestamp("ns")),
        day=pa.array([dt.datetime(2026, 1, 2), None], pa.date64()),
        price=pa.array([12, 13], pa.int64()),
        score=pa.array([1, 2], pa.int32()),
        ok=pa.array([1, 0], pa.int8()),
        raw=pa.array([b"ab", b"cd"], pa.binary(2)),
    )
    server.written(200, 200)
    server.client().write(TABLE, "upsert", rows)
    assert written(server.requests[0]) == [
        {
            "n": 3,
            "name": "a",
            "at": "2026-01-02 03:04:05.123456",
            "day": "2026-01-02",
            "price": "12.00",
            "score": 1.0,
            "ok": 1,
            "raw": "YWI=",
        },
        {"name": "b", "price": "13.00", "score": 2.0, "ok": 0, "raw": "Y2Q="},
    ]


def test_a_null_is_left_out_of_its_row_or_refused(server):
    rows = batch(id=[1, 2], n=[5, None], name=[None, "b"])
    server.written(200, 200)
    server.client().write(TABLE, "insert", rows)
    assert written(server.requests[0]) == [{"n": 5}, {"name": "b"}]
    with pytest.raises(ValueError, match="row 0, column 'name': the REST server cannot write"):
        server.client().write(TABLE, "update", rows, null_is_error=True)
    assert len(server.requests) == 1


@pytest.mark.parametrize(
    "columns, message",
    [
        ({"id": [1, 2], "tiny": [1, 128]}, "row 1, column 'tiny': 128 is outside -128 to 127"),
        ({"id": [1], "n": [1.5]}, "row 0, column 'n': 1.5 is not a whole number"),
        ({"id": [1], "score": [float("nan")]}, "row 0, column 'score': NaN cannot be stored"),
        ({"id": [None], "n": [1]}, "row 0, column 'id': a key column holds no null"),
        ({"id": [-1], "n": [1]}, "column 'id': .*-1"),
        ({"id": [1]}, "row 0 holds only key columns"),
        ({"id": [1], "n": [None]}, "row 0 holds only key columns"),
        ({"id": [1], "name": [5]}, "column 'name' is a string: it cannot take Arrow Int64"),
        ({"id": [1], "day": [5]}, "column 'day' is a date: it cannot take Arrow Int64"),
        ({"id": [1], "flags": [b"x"]}, "column 'flags' is a bit value, which the REST server"),
        ({"id": [1], "colour": [5]}, "shop.all has no column 'colour'"),
        ({"n": [5]}, "key column 'id' is missing from the rows"),
    ],
)
def test_rows_that_cannot_be_sent_raise_before_anything_is_sent(server, columns, message):
    with pytest.raises(ValueError, match=message):
        server.client(batch_rows=1).write(TABLE, "insert", batch(**columns))
    assert server.requests == []


def test_a_key_read_gives_python_values_of_each_type(server):
    server.reply('{"code": 200, "operationId": "", "data": ' + ROW + "}")
    row = server.client().get(TABLE, batch(id=[1]))
    assert row == READ | {"undeclared": 1.5, "gone": None}
    assert list(row)[:3] == ["id", "tiny", "n"]
    assert str(row["price"]) == "12.50"
    assert type(row["score"]) is float
    assert type(row["ok"]) is bool
    assert row["at"].tzinfo is None
    request = server.requests[0]
    assert (request.method, request.path) == ("POST", "/0.1.0/shop/all/pk-read")
    assert request.json == {"filters": [{"column": "id", "value": 1}]}


def test_a_key_read_of_columns_names_them_and_a_missing_row_is_none(server):
    server.reply('{"code": 200, "operationId": "", "data": {"price": 0.05}}')
    server.reply("Not Found", 404)
    client = server.client()
    assert client.get(TABLE, batch(id=[1]), ["price"]) == {"price": Decimal("0.05")}
    assert client.get(TABLE, batch(id=[2])) is None
    assert server.requests[0].json["readColumns"] == [{"column": "price"}]
    with pytest.raises(ValueError, match="'id' is a key column"):
        client.get(TABLE, batch(id=[1]), ["id"])
    with pytest.raises(ValueError, match="one key, not 2"):
        client.get(TABLE, batch(id=[1, 2]))


def test_a_batch_read_gives_rows_or_none_in_the_order_of_the_keys(server):
    server.reply(
        '{"result": [{"code": 404, "body": {"operationId": "", "data": {}}},'
        ' {"code": 200, "body": {"operationId": "", "data": ' + ROW + "}}]}"
    )
    [rows] = server.client().read([(TABLE, batch(id=[1, 2]), None)])
    assert rows == [None, READ | {"undeclared": 1.5, "gone": None}]
    request = server.requests[0]
    assert (request.method, request.path) == ("POST", "/0.1.0/batch")
    assert [operation["relative-url"] for operation in request.operations] == [
        "shop/all/pk-read"
    ] * 2


def test_a_batch_read_gives_arrow_types_and_nulls_for_a_missing_row(server):
    server.reply(
        '{"result": [{"code": 200, "body": {"operationId": "", "data": ' + ROW + "}},"
        ' {"code": 404, "body": {"operationId": "", "data": {}}}]}'
    )
    [found] = server.client().read([(TABLE, batch(id=[1, 2]), None)], arrow=True)
    assert isinstance(found, pa.RecordBatch)
    assert dict(zip(found.schema.names, found.schema.types)) == {
        "id": pa.uint64(),
        "tiny": pa.int8(),
        "n": pa.int32(),
        "ratio": pa.float32(),
        "score": pa.float64(),
        "price": pa.decimal128(10, 2),
        "name": pa.string(),
        "raw": pa.binary(),
        "day": pa.date32(),
        "at": pa.timestamp("us"),
        "seen": pa.timestamp("us", tz="UTC"),
        "ok": pa.bool_(),
        "nap": pa.string(),
        "yr": pa.uint16(),
        "flags": pa.binary(),
    }
    first, second = found.to_pylist()
    assert first == READ | {"ratio": pa.scalar(1.1, pa.float32()).as_py()}
    assert second == dict.fromkeys(READ)


def test_a_batch_read_addresses_several_tables_in_one_request(server):
    other = _native.Table("crm", "people", [("id", "integer", 32, False, 0, 0, "")], ["id"])
    server.found({"n": 1}, {"id": 9}, None)
    parts = [(TABLE, batch(id=[1]), ["n"]), (other, batch(id=[9, 8]), None)]
    assert server.client().read(parts) == [[{"n": 1}], [{"id": 9}, None]]
    operations = server.requests[0].operations
    assert [operation["relative-url"] for operation in operations] == [
        "shop/all/pk-read",
        "crm/people/pk-read",
        "crm/people/pk-read",
    ]
    assert operations[0]["body"]["readColumns"] == [{"column": "n"}]
    assert "readColumns" not in operations[1]["body"]


def test_a_scan_reads_a_decimal_from_a_string_and_a_float_from_its_double(server):
    reply = '{"data": [{"id": 1, "price": "12.50", "ratio": 1.100000023841858}], "rows": 1}'
    server.reply(reply)
    server.reply(reply)
    client = server.client()
    [row] = client.scan(TABLE, '{"limit": 1}')
    assert row == {"id": 1, "price": Decimal("12.50"), "ratio": 1.1}
    assert str(row["price"]) == "12.50"
    found = client.scan(TABLE, '{"limit": 1}', ["ratio", "price"], arrow=True)
    assert found.schema.names == ["ratio", "price"]
    assert found.schema.types == [pa.float32(), pa.decimal128(10, 2)]
    assert found.column("price").to_pylist() == [Decimal("12.50")]
    request = server.requests[0]
    assert (request.method, request.path) == ("POST", "/0.1.0/shop/all/scan")
    assert request.body == b'{"limit": 1}'


def test_a_ronsql_result_is_read_by_its_shape_or_by_the_types_given(server):
    reply = (
        '{"data":\n[{"n":2,"s":21,"av":10.5000,"big":18446744073709551615,'
        '"day":"2026-01-02","name":"a","none":null}\n]\n}\n'
    )
    for _ in range(3):
        server.reply(reply)
    client = server.client()
    assert client.ronsql("shop", "select 1 \n") == [
        {
            "n": 2,
            "s": 21,
            "av": 10.5,
            "big": 2**64 - 1,
            "day": "2026-01-02",
            "name": "a",
            "none": None,
        }
    ]
    assert server.requests[0].path == "/0.1.0/ronsql"
    assert server.requests[0].json == {
        "query": "select 1;",
        "database": "shop",
        "outputFormat": "JSON",
    }
    types = [("av", "decimal", 0, False, 14, 4, ""), ("day", "date", 0, False, 0, 0, "")]
    [row] = client.ronsql("shop", "select 1;", types)
    assert str(row["av"]) == "10.5000"
    assert row["day"] == dt.date(2026, 1, 2)
    assert server.requests[1].json["query"] == "select 1;"
    found = client.ronsql("shop", "select 1", types, arrow=True)
    assert found.schema.types == [
        pa.int64(),
        pa.int64(),
        pa.decimal128(14, 4),
        pa.uint64(),
        pa.date32(),
        pa.string(),
        pa.null(),
    ]
    assert found.column("av").to_pylist() == [Decimal("10.5000")]


def test_an_empty_ronsql_result_has_the_columns_whose_types_were_given(server):
    server.reply('{"data":\n[]\n}\n')
    server.reply('{"data":\n[]\n}\n')
    client = server.client()
    assert client.ronsql("shop", "select 1") == []
    found = client.ronsql("shop", "select 1", [("n", "integer", 64, False, 0, 0, "")], arrow=True)
    assert (found.num_rows, found.schema.names) == (0, ["n"])


def test_rows_are_sent_in_requests_bounded_by_rows_and_by_bytes(server):
    rows = batch(id=list(range(5)), name=["n" * 300] * 5)
    server.written(200, 200)
    server.written(200, 200)
    server.written(200)
    assert server.client(batch_rows=2).write(TABLE, "upsert", rows) == 5
    assert [len(request.operations) for request in server.requests] == [2, 2, 1]
    del server.requests[:]
    for _ in range(5):
        server.written(200)
    assert server.client(batch_bytes=700).write(TABLE, "upsert", rows) == 5
    assert [len(request.operations) for request in server.requests] == [1] * 5
    assert all(len(request.body) <= 700 for request in server.requests)
    keys = [
        operation["body"]["filters"][0]["value"]
        for r in server.requests
        for operation in r.operations
    ]
    assert keys == [0, 1, 2, 3, 4]


def test_a_delete_sends_keys_only(server):
    server.written(200, 200)
    assert server.client().delete(TABLE, batch(id=[1, 2], n=[5, 6])) == 2
    request = server.requests[0]
    assert (request.method, request.path) == ("DELETE", "/0.1.0/batchdelete")
    assert request.operations[1] == {
        "method": "POST",
        "relative-url": "shop/all/pk-delete",
        "body": {"filters": [{"column": "id", "value": 2}]},
    }


def test_an_append_is_addressed_by_the_key_it_is_given(server):
    ring = _native.Table(
        "shop",
        "events",
        [
            ("user_id", "integer", 32, False, 0, 0, ""),
            ("slot", "integer", 32, False, 0, 0, ""),
            ("payload", "string", 0, False, 0, 0, ""),
        ],
        ["user_id", "slot"],
    )
    server.written(200)
    server.client().write(ring, "append", batch(user_id=[7], payload=["click"]), ["user_id"])
    assert server.requests[0].operations[0] == {
        "method": "POST",
        "relative-url": "shop/events/ring-append",
        "body": {
            "filters": [{"column": "user_id", "value": 7}],
            "writeColumns": [{"column": "payload", "value": "click"}],
        },
    }
    with pytest.raises(ValueError, match="no write operation 'replace'"):
        server.client().write(ring, "replace", batch(user_id=[7], payload=["click"]))


@pytest.mark.parametrize(
    "status, error",
    [
        (401, hops.AuthError),
        (404, hops.NotFoundError),
        (409, hops.ConflictError),
        (429, hops.UnavailableError),
        (503, hops.UnavailableError),
        (500, hops.RonDBError),
        (400, hops.RonDBError),
    ],
)
def test_statuses_map_to_errors(server, status, error):
    server.reply("why\n", status)
    with pytest.raises(hops.RonDBError) as raised:
        server.client().write(TABLE, "update", batch(id=[1], n=[1]))
    assert type(raised.value) is error
    assert (raised.value.status, raised.value.message) == (status, "why")
    assert raised.value.failed == []


@pytest.mark.parametrize("status", [502, 504])
def test_a_gateways_answer_to_a_write_is_an_unknown_outcome(server, status):
    server.reply("<html>gateway</html>", status)
    with pytest.raises(hops.UnknownOutcomeError, match="may or may not have been applied"):
        server.client().write(TABLE, "update", batch(id=[1], n=[1]))
    # The server itself answers 504 to a statement that ran too long: nothing to undo.
    server.reply("too slow", 504)
    with pytest.raises(hops.UnavailableError) as raised:
        server.client().ronsql("shop", "select 1")
    assert raised.value.status == 504


def test_a_json_error_body_gives_its_message(server):
    server.reply({"error": {"code": 400, "message": "identifier is empty"}}, 400)
    with pytest.raises(hops.RonDBError, match="400: identifier is empty"):
        server.client().ronsql("shop", "select 1")


def test_rows_that_failed_inside_an_accepted_request_are_reported(server):
    server.written(200, 200)
    server.written(404, 200)
    rows = batch(id=list(range(6)), n=list(range(6)))
    with pytest.raises(hops.NotFoundError) as raised:
        server.client(batch_rows=2).write(TABLE, "update", rows)
    assert raised.value.failed == [(2, 404)]
    assert "1 of 6 rows failed, the first at position 2" in raised.value.message
    assert len(server.requests) == 2


def test_a_write_without_an_answer_has_an_unknown_outcome_and_is_sent_once(server):
    server.hang_up()
    server.written(200)
    with pytest.raises(hops.UnknownOutcomeError) as raised:
        server.client().write(TABLE, "insert", batch(id=[1], n=[1]))
    assert raised.value.status == 0
    assert len(server.requests) == 1


def test_a_write_that_never_connected_was_not_applied():
    client = _native.Client(
        f"http://127.0.0.1:{closed_port()}/0.1.0", "app", "secret", None, True, 5.0, 256
    )
    with pytest.raises(hops.UnavailableError) as raised:
        client.write(TABLE, "insert", batch(id=[1], n=[1]))
    assert raised.value.status == 0
    assert not isinstance(raised.value, hops.UnknownOutcomeError)


def test_a_read_without_an_answer_is_unavailable_and_is_sent_once(server):
    server.hang_up()
    server.reply("Not Found", 404)
    with pytest.raises(hops.UnavailableError):
        server.client().get(TABLE, batch(id=[1]))
    assert len(server.requests) == 1


def test_the_login_goes_with_every_request_and_no_user_means_no_login(server):
    server.reply()
    server.reply()
    server.client().ping()
    url = f"http://127.0.0.1:{server.port}/0.1.0"
    _native.Client(url, None, None, None, True, 5.0, 256).ping()
    assert (server.requests[0].method, server.requests[0].path) == ("GET", "/0.1.0/ping")
    assert server.requests[0].headers["authorization"] == "Basic YXBwOnNlY3JldA=="
    assert "authorization" not in server.requests[1].headers
    with pytest.raises(ValueError, match="user name"):
        _native.Client(url, "a:b", "secret", None, True, 5.0, 256)


def test_a_timeout_bounds_a_request(server):
    server.reply(delay=3.0)
    started = time.monotonic()
    with pytest.raises(hops.UnavailableError, match="no answer"):
        server.client().ping(timeout=0.3)
    assert time.monotonic() - started < 2.0
    with pytest.raises(ValueError, match="not a duration"):
        server.client().ping(timeout=-1)


def test_ctrl_c_interrupts_a_call_that_waits_for_its_reply(server):
    server.reply(delay=5.0)
    interrupt = threading.Timer(0.3, os.kill, (os.getpid(), signal.SIGINT))
    interrupt.start()
    started = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        server.client().ping(timeout=10)
    assert time.monotonic() - started < 3.0
    interrupt.join()


def test_a_column_of_a_kind_without_a_conversion_is_refused():
    with pytest.raises(ValueError, match="column 'shape': no conversion"):
        _native.Table("shop", "t", [("shape", "geometry", 0, False, 0, 0, "")], ["shape"])


def test_a_login_is_not_sent_in_the_clear_to_another_machine():
    url = "http://db.example:4406/0.1.0"
    with pytest.raises(ValueError, match="TLS"):
        _native.Client(url, "app", "secret", None, True, 5.0, 256)
    _native.Client(url, None, None, None, True, 5.0, 256)
    for local in ("localhost", "127.0.0.1", "[::1]"):
        _native.Client(f"http://{local}:4406/0.1.0", "app", "secret", None, True, 5.0, 256)
