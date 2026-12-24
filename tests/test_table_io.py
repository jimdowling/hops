# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

import datetime as dt
from decimal import Decimal

import pandas as pd
import polars as pl
import pyarrow as pa
import pytest

import hops
from hops._table_io import _arrow, _each
from hops.schema import Ring, TableSchema
from rest_standin import Standin

COLUMNS = {
    "id": "int",
    "total": "int",
    "note": "varchar(100)",
    "price": "decimal(10,2)",
    "day": "date",
}
ROWS = [{"id": 1, "total": 12, "note": "x"}, {"id": 2, "total": 7, "note": "y"}]


@pytest.fixture
def server():
    standin = Standin()
    yield standin
    standin.close()


def orders(server, **options):
    return server.connection(**options).table("orders", schema=COLUMNS, primary_key=["id"])


def bodies(request):
    return [operation["body"] for operation in request.operations]


def test_insert_splits_key_and_written_columns(server):
    server.written(200)
    assert orders(server).insert({"id": 1, "total": 12, "note": "x"}) == 1
    request = server.requests[0]
    assert (request.method, request.path) == ("POST", "/0.1.0/batchwrite")
    assert request.json == {
        "operations": [
            {
                "method": "POST",
                "relative-url": "shop/orders/pk-insert",
                "body": {
                    "filters": [{"column": "id", "value": 1}],
                    "writeColumns": [
                        {"column": "total", "value": 12},
                        {"column": "note", "value": "x"},
                    ],
                },
            }
        ]
    }


@pytest.mark.parametrize(
    "rows",
    [
        ROWS,
        iter(ROWS),
        pd.DataFrame(ROWS),
        pd.DataFrame(ROWS, index=[10, 20]),
        pl.DataFrame(ROWS),
        pa.Table.from_pylist(ROWS),
        pa.RecordBatch.from_pylist(ROWS),
    ],
    ids=["dicts", "iterator", "pandas", "pandas-indexed", "polars", "arrow-table", "arrow-batch"],
)
def test_rows_are_taken_in_every_form(server, rows):
    server.written(200, 200)
    assert orders(server).insert(rows) == 2
    assert bodies(server.requests[0]) == [
        {
            "filters": [{"column": "id", "value": 1}],
            "writeColumns": [{"column": "total", "value": 12}, {"column": "note", "value": "x"}],
        },
        {
            "filters": [{"column": "id", "value": 2}],
            "writeColumns": [{"column": "total", "value": 7}, {"column": "note", "value": "y"}],
        },
    ]


def test_values_are_converted_by_the_column_type(server):
    server.written(200)
    orders(server).insert({"id": 1, "price": Decimal("12.50"), "day": dt.date(2026, 1, 2)})
    assert bodies(server.requests[0])[0]["writeColumns"] == [
        {"column": "price", "value": "12.50"},
        {"column": "day", "value": "2026-01-02"},
    ]
    server.reply('{"code": 200, "operationId": "", "data": {"price": 12.50, "day": "2026-01-02"}}')
    assert orders(server).get({"id": 1}, ["price", "day"]) == {
        "price": Decimal("12.50"),
        "day": dt.date(2026, 1, 2),
    }


TYPED = {
    "id": "bigint unsigned",
    "price": "decimal(10,2)",
    "day": "date",
    "at": "datetime(6)",
    "seen": "timestamp(6)",
    "n": "int",
    "raw": "varbinary(16)",
    "score": "double",
}


def typed(server):
    return server.connection().table("typed", schema=TYPED, primary_key=["id"])


def columns_written(body):
    return {column["column"]: column["value"] for column in body["writeColumns"]}


def test_python_values_get_the_arrow_type_of_their_column(server):
    naive = dt.datetime(2026, 1, 2, 3, 4, 5, 6)
    aware = naive.replace(tzinfo=dt.timezone(dt.timedelta(hours=2)))
    rows = [
        {"id": 2**64 - 1, "price": Decimal("12.5"), "day": dt.date(2026, 1, 2), "raw": b"ab"},
        {"id": 1, "price": 7, "at": naive, "seen": naive},
        {"id": 2, "at": aware, "seen": aware},
    ]
    [batch], from_dicts = _arrow(rows, typed(server).schema)
    assert from_dicts
    assert dict(zip(batch.schema.names, batch.schema.types)) == {
        "id": pa.uint64(),
        "price": pa.decimal128(10, 2),
        "day": pa.date32(),
        "raw": pa.binary(),
        "at": pa.timestamp("us"),
        "seen": pa.timestamp("us", tz="UTC"),
    }


def test_python_values_are_written_as_their_column_means_them(server):
    table = typed(server)
    naive = dt.datetime(2026, 1, 2, 3, 4, 5, 6)
    aware = naive.replace(tzinfo=dt.timezone(dt.timedelta(hours=2)))
    server.written(200, 200)
    table.insert(
        [
            {"id": 2**64 - 1, "price": Decimal("12.5"), "day": dt.date(2026, 1, 2), "at": naive},
            {"id": 1, "price": 7, "seen": naive},
        ]
    )
    server.written(200)
    table.insert({"id": 2, "at": aware, "seen": aware})
    first, second = bodies(server.requests[0])
    assert first["filters"] == [{"column": "id", "value": 2**64 - 1}]
    assert columns_written(first) == {
        "price": "12.50",
        "day": "2026-01-02",
        "at": "2026-01-02 03:04:05.000006",
    }
    # A datetime without a zone is taken as UTC by a TIMESTAMP column.
    assert columns_written(second) == {"price": "7.00", "seen": "2026-01-02 03:04:05.000006"}
    # One with a zone is written as its UTC time, to a DATETIME column too.
    assert columns_written(bodies(server.requests[1])[0]) == {
        "at": "2026-01-02 01:04:05.000006",
        "seen": "2026-01-02 01:04:05.000006",
    }


def test_the_largest_unsigned_key_addresses_a_row(server):
    connection = server.connection()
    table = connection.table("typed", schema=TYPED, primary_key=["id"])
    largest = {"id": 2**64 - 1}
    server.reply("Not Found", 404)
    assert table.get(largest) is None
    server.found(None, {"n": 1})
    assert table.get_many([largest, {"id": 0}], ["n"]) == [None, {"n": 1}]
    server.written(200)
    assert table.delete(largest) == 1
    server.found({"n": 2})
    assert connection._batch_read([(table, largest, ["n"])]) == [{"n": 2}]
    filters = [{"column": "id", "value": 2**64 - 1}]
    assert server.requests[0].json["filters"] == filters
    for request in server.requests[1:]:
        assert request.operations[0]["body"]["filters"] == filters
        assert b'"value":18446744073709551615}' in request.body


def test_values_of_another_python_type_are_left_to_the_native_core(server):
    table = typed(server)
    server.written(200)
    table.insert(
        {
            "id": 1,
            "price": 12.5,
            "day": "2026-01-02",
            "at": dt.date(2026, 1, 2),
            "n": 3.0,
            "score": 2,
        }
    )
    assert columns_written(bodies(server.requests[0])[0]) == {
        "price": "12.5",
        "day": "2026-01-02",
        "at": "2026-01-02 00:00:00.000000",
        "n": 3,
        "score": 2.0,
    }
    for row, message in [
        ({"id": 1, "n": 1.5}, "row 0, column 'n': 1.5 is not a whole number"),
        ({"id": 1, "day": dt.datetime(2026, 1, 2, 3)}, "column 'day' is a date: it cannot take"),
        ({"id": 1, "raw": "text"}, "column 'raw' is a binary: it cannot take Arrow Utf8"),
        ({"id": 2**64, "n": 1}, "column 'id': Python int too large"),
        ({"id": -1, "n": 1}, "column 'id': .*-1"),
        ({"id": 1, "price": Decimal("1.005")}, None),
    ]:
        if message is None:
            server.written(200)
            table.insert(row)
            continue
        with pytest.raises(ValueError, match=message):
            table.insert(row)
    # More decimals than the column has are for the server to refuse or to round.
    assert columns_written(bodies(server.requests[1])[0]) == {"price": "1.005"}
    assert len(server.requests) == 2


def test_upsert_update_and_delete_use_their_operations(server):
    for _ in range(3):
        server.written(200)
    table = server.connection().table("crm.orders", schema=COLUMNS, primary_key=["id"])
    assert table.upsert([{"id": 1, "total": 1}]) == 1
    assert table.update(pd.DataFrame([{"id": 1, "total": 2}])) == 1
    assert table.delete({"id": 1}) == 1
    urls = [request.operations[0]["relative-url"] for request in server.requests]
    assert urls == ["crm/orders/pk-write", "crm/orders/pk-update", "crm/orders/pk-delete"]
    assert (server.requests[2].method, server.requests[2].path) == (
        "DELETE",
        "/0.1.0/batchdelete",
    )


def test_delete_takes_keys_in_every_form_and_ignores_other_columns(server):
    table = orders(server)
    for keys in ({"id": 1}, [{"id": 1}, {"id": 2}], pd.DataFrame(ROWS), pl.DataFrame(ROWS)):
        server.written(200, 200)
        table.delete(keys)
    assert bodies(server.requests[1]) == [
        {"filters": [{"column": "id", "value": 1}]},
        {"filters": [{"column": "id", "value": 2}]},
    ]
    assert bodies(server.requests[2]) == bodies(server.requests[3]) == bodies(server.requests[1])


def test_an_insert_leaves_a_none_out_of_its_row(server):
    server.written(200, 200)
    table = orders(server)
    table.insert([{"id": 1, "total": 5, "note": None}, {"id": 2, "note": "b"}])
    server.written(200, 200)
    # pandas holds an integer column with a gap as floats, the gap as NaN.
    table.insert(pd.DataFrame({"id": [1, 2], "total": [5, None], "note": ["a", "b"]}))
    assert [body["writeColumns"] for body in bodies(server.requests[0])] == [
        [{"column": "total", "value": 5}],
        [{"column": "note", "value": "b"}],
    ]
    assert [body["writeColumns"] for body in bodies(server.requests[1])] == [
        [{"column": "total", "value": 5}, {"column": "note", "value": "a"}],
        [{"column": "note", "value": "b"}],
    ]


def test_an_update_writes_each_rows_own_columns_and_refuses_a_none(server):
    table = orders(server)
    server.written(200, 200)
    table.update([{"id": 1, "total": 5}, {"id": 2, "note": "b"}])
    assert [body["writeColumns"] for body in bodies(server.requests[0])] == [
        [{"column": "total", "value": 5}],
        [{"column": "note", "value": "b"}],
    ]
    for write in (table.update, table.upsert):
        with pytest.raises(ValueError, match="row 1, column 'note' is None"):
            write([{"id": 1, "total": 5}, {"id": 2, "note": None}])
        frame = pd.DataFrame({"id": [1, 2], "total": [5, 6], "note": ["a", None]})
        with pytest.raises(ValueError, match="row 1, column 'note': the REST server cannot"):
            write(frame)
    assert len(server.requests) == 1


def test_a_row_without_its_key_or_with_nothing_to_write_is_refused(server):
    table = orders(server)
    with pytest.raises(ValueError, match="key column 'id' is missing"):
        table.insert({"total": 1})
    with pytest.raises(ValueError, match="row 0 holds only key columns"):
        table.insert({"id": 1})
    with pytest.raises(ValueError, match="shop.orders has no column 'colour'"):
        table.insert({"id": 1, "colour": "red"})
    with pytest.raises(TypeError, match="rows are a dict"):
        table.insert([1, 2])
    with pytest.raises(TypeError, match="column 'total'"):
        table.insert([{"id": 1, "total": 1}, {"id": 2, "total": "many"}])
    assert table.insert([]) == 0
    assert server.requests == []


def test_append_is_a_write_to_the_ring_keyed_without_the_slot(server):
    columns = {
        "user_id": "int",
        "slot": "int",
        "meta": "varbinary(64)",
        "payload": "varchar(100)",
    }
    ring = TableSchema.declare(
        "shop", "events", columns, ["user_id", "slot"], ring=Ring(3, "slot", "meta")
    )
    events = server.connection().table("events", schema=ring)
    server.written(200)
    assert events.append({"user_id": 7, "payload": "click"}) == 1
    assert server.requests[0].operations[0] == {
        "method": "POST",
        "relative-url": "shop/events/ring-append",
        "body": {
            "filters": [{"column": "user_id", "value": 7}],
            "writeColumns": [{"column": "payload", "value": "click"}],
        },
    }
    for reserved in ("slot", "meta"):
        with pytest.raises(ValueError, match=f"column '{reserved}' is the ring's own"):
            events.append({"user_id": 7, "payload": "click", reserved: 1})
    with pytest.raises(ValueError, match="not known as a ring buffer table"):
        orders(server).append({"id": 1, "total": 1})
    assert len(server.requests) == 1


def test_get_returns_the_row_or_none(server):
    server.reply('{"code": 200, "operationId": "", "data": {"total": 12}}')
    server.reply("Not Found", 404)
    table = orders(server)
    assert table.get({"id": 1}, columns=["total"]) == {"total": 12}
    assert table.get({"id": 2}) is None
    first, second = server.requests
    assert first.path == "/0.1.0/shop/orders/pk-read"
    assert first.json == {
        "filters": [{"column": "id", "value": 1}],
        "readColumns": [{"column": "total"}],
    }
    assert "readColumns" not in second.json
    with pytest.raises(TypeError, match="a key is a dict"):
        table.get(1)
    with pytest.raises(TypeError, match="a list of column names"):
        table.get({"id": 1}, columns="total")


def test_get_many_keeps_the_order_of_the_keys(server):
    server.found({"id": 1, "total": 5}, None)
    rows = orders(server).get_many([{"id": 1}, {"id": 2}])
    assert rows == [{"id": 1, "total": 5}, None]
    assert server.requests[0].path == "/0.1.0/batch"
    assert orders(server).get_many([]) == []
    assert len(server.requests) == 1


def test_get_many_is_sent_in_batches(server):
    server.found({"total": 1}, {"total": 2})
    server.found({"total": 3})
    keys = pd.DataFrame({"id": [1, 2, 3]})
    rows = orders(server, batch_rows=2).get_many(keys, ["total"])
    assert rows == [{"total": 1}, {"total": 2}, {"total": 3}]
    assert [len(request.operations) for request in server.requests] == [2, 1]


def test_reads_return_frames_on_request(server):
    table = orders(server)
    reply = (
        '{"result": [{"code": 200, "body": {"data": {"id": 1, "total": 5, "note": "a",'
        ' "price": 1.50, "day": "2026-01-02"}}}, {"code": 404, "body": {"data": {}}}]}'
    )
    for _ in range(3):
        server.reply(reply)
    keys = [{"id": 1}, {"id": 2}]
    arrow = table.get_many(keys, return_type="arrow")
    assert isinstance(arrow, pa.Table)
    assert arrow.schema.names == list(COLUMNS)
    assert arrow.schema.types == [
        pa.int32(),
        pa.int32(),
        pa.string(),
        pa.decimal128(10, 2),
        pa.date32(),
    ]
    assert arrow.to_pylist() == [
        {"id": 1, "total": 5, "note": "a", "price": Decimal("1.50"), "day": dt.date(2026, 1, 2)},
        dict.fromkeys(COLUMNS),
    ]
    pandas = table.get_many(keys, return_type="pandas")
    assert isinstance(pandas, pd.DataFrame)
    assert pandas["note"].tolist()[0] == "a"
    assert len(pandas) == 2
    polars = table.get_many(keys, return_type="polars")
    assert isinstance(polars, pl.DataFrame)
    assert polars["price"].to_list() == [Decimal("1.50"), None]
    empty = table.get_many([], ["total"], return_type="arrow")
    assert (empty.num_rows, empty.schema.names) == (0, ["total"])
    with pytest.raises(ValueError, match="return_type is one of rows, arrow, pandas, polars"):
        table.get_many(keys, return_type="numpy")
    assert len(server.requests) == 3


def test_scan_passes_its_filters_and_index_on(server):
    reply = '{"data": [{"id": 1, "day": "2026-01-02"}, {"id": 2, "day": null}], "rows": 2}'
    for _ in range(4):
        server.reply(reply)
    table = orders(server)
    filters = {"op": "CMP", "column": "day", "cond": "GE", "value": dt.date(2026, 1, 1)}
    index = {
        "name": "PRIMARY",
        "key_columns": ["id"],
        "ranges": [{"lower": {"values": [1], "inclusive": True}}],
    }
    rows = table.scan(["id", "day"], limit=10, filters=filters, index=index)
    assert rows == [{"id": 1, "day": dt.date(2026, 1, 2)}, {"id": 2, "day": None}]
    request = server.requests[0]
    assert (request.method, request.path) == ("POST", "/0.1.0/shop/orders/scan")
    assert request.json == {
        "limit": 10,
        "readColumns": [{"column": "id"}, {"column": "day"}],
        "filters": {"op": "CMP", "column": "day", "cond": "GE", "value": "2026-01-01"},
        "index": index,
    }
    assert table.scan()[0]["id"] == 1
    assert server.requests[1].json == {"limit": 1000}
    arrow = table.scan(["day", "id"], return_type="arrow")
    assert arrow.schema.names == ["day", "id"]
    assert arrow.schema.types == [pa.date32(), pa.int32()]
    assert table.scan(["id"], return_type="polars")["id"].to_list() == [1, 2]


def test_scan_values_are_written_as_the_server_reads_them(server):
    for _ in range(5):
        server.reply('{"data": [], "rows": 0}')
    table = orders(server)
    stockholm = dt.timezone(dt.timedelta(hours=2))
    values = [
        dt.datetime(2026, 1, 2, 3, 4, 5, 6),
        dt.datetime(2026, 1, 2, 3, 4, 5, tzinfo=stockholm),
        Decimal("12.50"),
        b"\x00\xff\x10",
        7,
    ]
    for value in values:
        table.scan(filters={"op": "CMP", "column": "note", "cond": "EQ", "value": value})
    assert [request.json["filters"]["value"] for request in server.requests] == [
        "2026-01-02 03:04:05.000006",
        "2026-01-02 01:04:05.000000",
        "12.50",
        "AP8Q",
        7,
    ]
    with pytest.raises(TypeError, match="a scan cannot compare with a set"):
        table.scan(filters={"op": "CMP", "column": "note", "cond": "EQ", "value": {1}})


def test_a_row_that_failed_inside_an_accepted_request_is_reported(server):
    server.written(200, 200)
    server.written(200, 404)
    table = orders(server, batch_rows=2)
    rows = [{"id": i, "total": i} for i in range(5)]
    with pytest.raises(hops.NotFoundError) as raised:
        table.update(rows)
    assert raised.value.failed == [(3, 404)]
    assert len(server.requests) == 2


def test_failed_positions_count_from_the_first_row_of_the_first_batch():
    # An Arrow table too large for one record batch is sent batch by batch.
    batches = pa.table({"id": [1, 2, 3]}).to_batches(max_chunksize=2)

    def send(batch):
        if batch.num_rows == 1:
            error = hops.ConflictError(409, "exists")
            error.failed = [(0, 409)]
            raise error
        return batch.num_rows

    with pytest.raises(hops.ConflictError) as raised:
        _each(batches, send)
    assert raised.value.failed == [(2, 409)]


def test_a_write_without_an_answer_has_an_unknown_outcome(server):
    server.hang_up()
    with pytest.raises(hops.UnknownOutcomeError):
        orders(server).insert({"id": 1, "total": 1})
    assert len(server.requests) == 1


def test_a_table_declared_without_a_connection_cannot_read_or_write():
    table = hops.Table.declare("shop", "orders", COLUMNS, ["id"])
    for call in (
        lambda: table.insert({"id": 1, "total": 1}),
        lambda: table.get({"id": 1}),
        lambda: table.scan(),
        lambda: table.delete({"id": 1}),
    ):
        with pytest.raises(RuntimeError, match="shop.orders was declared without a connection"):
            call()
