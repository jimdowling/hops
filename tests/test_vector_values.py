# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""Vectors of a view over one table, which the native core gives as lists of values: they have
to be the vectors that the read of any other view would give."""

import datetime as dt
import threading
from decimal import Decimal

import numpy
import pytest

import hops
from hops import errors
from rest_standin import Standin

COLUMNS = {
    "id": "bigint",
    "zone": "varchar(8)",
    "n": "int",
    "big": "bigint unsigned",
    "x": "double",
    "f": "float",
    "price": "decimal(10,2)",
    "name": "varchar(32)",
    "raw": "varbinary(8)",
    "day": "date",
    "at": "datetime(3)",
    "seen": "timestamp(6)",
    "live": "boolean",
}
ROW = {
    "n": -7,
    "big": 2**64 - 1,
    "x": 0.30000000000000004,
    "f": 1.1,
    "price": "12.50",
    "name": 'å "quoted"',
    "raw": "AAE=",
    "day": "2026-12-26",
    "at": "2026-12-26 01:02:03.500",
    "seen": "2026-12-26 01:02:03.123456",
    "live": 1,
}
VALUES = {
    "n": -7,
    "big": 2**64 - 1,
    "x": 0.30000000000000004,
    "f": 1.1,
    "price": Decimal("12.50"),
    "name": 'å "quoted"',
    "raw": b"\x00\x01",
    "day": dt.date(2026, 12, 26),
    "at": dt.datetime(2026, 12, 26, 1, 2, 3, 500000),
    "seen": dt.datetime(2026, 12, 26, 1, 2, 3, 123456, tzinfo=dt.timezone.utc),
    "live": True,
}


@pytest.fixture
def server():
    standin = Standin()
    yield standin
    standin.close()


def view(server, columns=COLUMNS, key=("id", "zone"), select=None, **options):
    connection = server.connection(**options)
    table = connection.table("items", schema=columns, primary_key=list(key))
    return connection.create_feature_view("items", table.select(select or list(columns)), 1)


@pytest.fixture(params=["values", "dicts"])
def path(request, monkeypatch):
    if request.param == "dicts":
        monkeypatch.setattr(hops.FeatureView, "_read_values", lambda *args: None)
    return request.param


def test_every_type_and_the_key_columns_in_their_places(server, path):
    fv = view(server, select=["n", "zone", *list(ROW)[1:], "id"])
    server.found(ROW, dict.fromkeys(ROW))
    vectors = fv.get_feature_vectors([{"id": 1, "zone": "a"}, {"id": "2", "zone": "b"}])
    values = list(VALUES.values())
    assert vectors == [[-7, "a", *values[1:], 1], [None, "b", *[None] * (len(ROW) - 1), 2]]
    assert [type(value) for value in vectors[0][:4]] == [int, str, int, float]
    assert vectors[0][-3].tzinfo is dt.timezone.utc
    [first, second] = server.requests[0].operations
    assert first["body"]["filters"] == [
        {"column": "id", "value": 1},
        {"column": "zone", "value": "a"},
    ]
    assert second["body"]["filters"][0]["value"] == 2


def test_rows_that_name_their_columns_in_another_order_or_leave_one_out(server, path):
    fv = view(server, {"id": "bigint", "a": "int", "b": "int"}, ["id"], ["a", "b"])
    server.found({"b": 2, "a": 1}, {"a": 3})
    assert fv.get_feature_vectors([{"id": 1}, {"id": 2}]) == [[1, 2], [3, None]]


def test_entries_with_one_key_are_read_once_and_share_no_list(server, path):
    fv = view(server, {"id": "bigint", "a": "int"}, ["id"], ["a"])
    server.found({"a": 1}, {"a": 2})
    vectors = fv.get_feature_vectors([{"id": 1}, {"id": 2}, {"id": "1"}])
    assert vectors == [[1], [2], [1]]
    vectors[0].append(9)
    assert vectors[2] == [1]
    assert len(server.requests[0].operations) == 2


def test_a_missing_row(server, path):
    fv = view(server, {"id": "bigint", "a": "int", "b": "int"}, ["id"], ["a", "id", "b"])
    entries = [{"id": 1}, {"id": 2}]
    server.found({"a": 1, "b": 1}, None)
    with pytest.raises(errors.MissingFeaturesError, match=r"\['a', 'b'\] of the entry at 1;"):
        fv.get_feature_vectors(entries)
    server.found(None)
    with pytest.raises(errors.MissingFeaturesError, match=r"features \['a', 'b'\]; read with"):
        fv.get_feature_vector({"id": 1})
    server.found({"a": 1, "b": 1}, None)
    assert fv.get_feature_vectors(entries, allow_missing=True) == [[1, 1, 1], [None, 2, None]]


def test_an_entry_without_its_key_sends_nothing(server, path):
    fv = view(server, {"id": "bigint", "a": "int"}, ["id"], ["a"])
    with pytest.raises(errors.EntryError):
        fv.get_feature_vectors([{"id": 1}, {"id": None}])
    with pytest.raises(errors.EntryError):
        fv.get_feature_vector({"id": 2**63})
    assert server.requests == []
    server.found({"a": 1})
    vectors = fv.get_feature_vectors([{"id": 1}, {"id": None}], allow_missing=True)
    assert vectors == [[1], [None]]


def test_keys_that_are_neither_integers_nor_text(server, path):
    fv = view(server, {"day": "date", "p": "decimal(6,2)", "a": "int"}, ["day", "p"], ["a"])
    server.found({"a": 1})
    assert fv.get_feature_vector({"day": dt.date(2026, 1, 2), "p": Decimal("1.5")}) == [1]
    [operation] = server.requests[0].operations
    assert [f["value"] for f in operation["body"]["filters"]] == ["2026-01-02", "1.50"]


def test_an_array_and_the_errors_of_the_server(server, path):
    fv = view(server, {"id": "bigint", "a": "int", "b": "double"}, ["id"], ["a", "b"])
    server.found({"a": 1, "b": 0.5})
    vector = fv.get_feature_vector({"id": 1}, return_type="numpy")
    assert vector.dtype == numpy.float64 and vector.tolist() == [1.0, 0.5]
    assert fv.get_feature_vectors([], return_type="numpy").shape == (0, 2)
    server.reply({"result": [{"code": 500, "message": "broken", "body": {"data": {}}}]})
    with pytest.raises(errors.RonDBError, match="broken"):
        fv.get_feature_vector({"id": 1})
    server.found({"a": "text", "b": 1})
    with pytest.raises(ValueError, match="column 'a'"):
        fv.get_feature_vector({"id": 1})


def test_a_large_batch_is_sent_as_requests_at_once_and_keeps_its_order(monkeypatch):
    """Each request waits for the other one: they are under way at the same time."""
    connection = hops.connect("db.example", "app", "secret", database="shop", batch_size=2)
    both = threading.Barrier(2, timeout=5)
    asked = []

    def read_values(table, keys, columns, *, timeout=None):
        asked.append(len(keys))
        both.wait()
        return [[key[0] * 10] for key in keys]

    monkeypatch.setattr(connection, "_read_values", read_values)
    table = connection.table("items", schema={"id": "bigint", "a": "int"}, primary_key=["id"])
    fv = connection.create_feature_view("items", table.select(["a"]), 1)
    assert fv.get_feature_vectors([{"id": n} for n in (3, 1, 2)]) == [[30], [10], [20]]
    assert sorted(asked) == [1, 2]
