# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""Runs every operation of the library against a REST server in MySQL authentication mode.

Not part of the unit tests: it needs a running server, and a database with these tables,

    CREATE TABLE t (id INT NOT NULL PRIMARY KEY, a INT, b INT, secret INT) ENGINE=NDB;
    INSERT INTO t VALUES (1, 10, 20, 99), (2, 11, 21, 98);
    CREATE TABLE ring (
        user_id INT NOT NULL, ring_idx INT NOT NULL DEFAULT 0, ring_meta VARBINARY(64),
        payload VARCHAR(100), n INT, PRIMARY KEY (user_id, ring_idx)
    ) ENGINE=NDB COMMENT='NDB_TABLE=MAX_ROWS_PER_PK=3@ring_idx@ring_meta';
    CREATE TABLE ring_ttl (
        user_id INT NOT NULL, ring_idx INT NOT NULL DEFAULT 0, ring_meta VARBINARY(64),
        ts TIMESTAMP(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6), payload VARCHAR(100),
        PRIMARY KEY (user_id, ring_idx), KEY ttl_index (ts)
    ) ENGINE=NDB COMMENT='NDB_TABLE=TTL=3600@ts,MAX_ROWS_PER_PK=3@ring_idx@ring_meta';

and three MySQL users with one password:

    the user:         SELECT, INSERT, UPDATE, DELETE on t; SELECT, INSERT on ring and ring_ttl
    the column user:  SELECT (id, a), INSERT (id, a), UPDATE (a) on t
    the reader:       SELECT on t and ring

It is told where they are by the environment:

    HOPS_CHECK_HOST, HOPS_CHECK_PORT (4406 if unset), HOPS_CHECK_DATABASE
    HOPS_CHECK_CA_FILE       the certificate authority of the server, if it is a private one
    HOPS_CHECK_VERIFY        0 for a server whose certificate cannot be verified, such as a
                             self-signed one that is marked as a CA
    HOPS_CHECK_PASSWORD_FILE a file that holds the password
    HOPS_CHECK_USER, HOPS_CHECK_COLUMN_USER, HOPS_CHECK_READER_USER
    HOPS_CHECK_TYPES_TABLE   optional: a table to write and read every column type in, on
                             which the user has SELECT, INSERT and DELETE:

    CREATE TABLE types (
        id BIGINT UNSIGNED NOT NULL PRIMARY KEY, tiny TINYINT, small SMALLINT UNSIGNED,
        medium MEDIUMINT, big BIGINT, ratio FLOAT, score DOUBLE, price DECIMAL(10,2),
        name VARCHAR(100), raw VARBINARY(64), day DATE, at DATETIME(6), plain DATETIME,
        seen TIMESTAMP(6) NULL, yr YEAR
    ) ENGINE=NDB;

    python tests/integration/check.py
"""

from __future__ import annotations

import datetime as dt
import os
import pathlib
import selectors
import socket
import sys
import threading
import time
import warnings
from decimal import Decimal

import pandas as pd
import polars as pl
import pyarrow as pa

import hops
from hops.schema import Ring, TableSchema

HOST = os.environ["HOPS_CHECK_HOST"]
PORT = int(os.environ.get("HOPS_CHECK_PORT", "4406"))
DATABASE = os.environ["HOPS_CHECK_DATABASE"]
CA_FILE = os.environ.get("HOPS_CHECK_CA_FILE")
VERIFY = os.environ.get("HOPS_CHECK_VERIFY", "1") != "0"
PASSWORD = pathlib.Path(os.environ["HOPS_CHECK_PASSWORD_FILE"]).read_text()
USER = os.environ["HOPS_CHECK_USER"]
COLUMN_USER = os.environ["HOPS_CHECK_COLUMN_USER"]
READER_USER = os.environ["HOPS_CHECK_READER_USER"]
TYPES_TABLE = os.environ.get("HOPS_CHECK_TYPES_TABLE")

UTC = dt.timezone.utc
T_COLUMNS = {"id": "int", "a": "int", "b": "int", "secret": "int"}


def connect(user=USER, password=PASSWORD, **options):
    options.setdefault("ca_file", CA_FILE)
    options.setdefault("verify", VERIFY)
    with warnings.catch_warnings():
        if not VERIFY:
            warnings.simplefilter("ignore")
        return hops.connect(HOST, user, password, DATABASE, port=PORT, **options)


def raised(error, call):
    """The exception `call` raises, which must be exactly an `error`."""
    try:
        call()
    except error as caught:
        assert type(caught) is error, f"{type(caught).__name__} instead of {error.__name__}"
        return caught
    raise AssertionError(f"no {error.__name__} was raised")


def clear(table, first, last):
    keys = [{"id": key} for key in range(first, last + 1)]
    stored = [key for key, row in zip(keys, table.get_many(keys, ["a"])) if row is not None]
    if stored:
        table.delete(stored)


def schema(db):
    db.ping()
    t = db.table("t")
    assert t.schema.column_names == ("id", "a", "b", "secret")
    assert t.primary_key == ("id",)
    kinds = {(column.type.kind, column.type.bits) for column in t.schema.columns}
    assert kinds == {("integer", 32)}
    assert t.schema.ordered_index_on(["id"]).name == "PRIMARY"
    assert t.schema.table_id is not None

    declared = TableSchema.declare(DATABASE, "t", {"id": "int", "a": "int"}, ["id"])
    assert t.schema.check_declared(declared) == []
    wrong = TableSchema.declare(DATABASE, "t", {"id": "int", "a": "varchar(10)", "c": "int"}, ["a"])
    differences = t.schema.check_declared(wrong)
    assert len(differences) == 3, differences

    ring = db.table("ring")
    assert ring.schema.ring == Ring(3, "ring_idx", "ring_meta")
    assert ring.schema.column("ring_meta").type.kind == "binary"
    assert ring.schema.column("payload").type.kind == "string"
    ring_ttl = db.table("ring_ttl", event_time="ts")
    assert (ring_ttl.schema.ttl_seconds, ring_ttl.schema.ttl_column) == (3600, "ts")
    moment = ring_ttl.schema.column("ts").type
    assert (moment.kind, moment.scale) == ("timestamp", 6)

    # A table that does not exist and one the user may not read answer alike.
    for name in ("no_such_table", "other"):
        refused = raised(hops.AuthError, lambda name=name: db.table(name))
        assert "declare the table's columns" in refused.message, refused.message
    return t


def rows(db, t):
    clear(t, 1000, 1010)
    assert t.insert([{"id": 1000 + i, "a": i, "secret": 7} for i in range(10)]) == 10
    assert t.get({"id": 1003}) == {"id": 1003, "a": 3, "b": None, "secret": 7}
    assert t.get({"id": 1003}, columns=["a"]) == {"a": 3}
    assert t.get({"id": 999999}) is None

    raised(hops.ConflictError, lambda: t.insert({"id": 1003, "a": 1}))
    assert t.update({"id": 1003, "a": 30}) == 1
    assert t.upsert([{"id": 1003, "b": 5}, {"id": 1010, "a": 10}]) == 2
    found = t.get_many([{"id": 1003}, {"id": 999999}, {"id": 1010}], columns=["a", "b"])
    assert found == [{"a": 30, "b": 5}, None, {"a": 10, "b": None}], found
    raised(hops.NotFoundError, lambda: t.update({"id": 999999, "a": 1}))

    # An insert leaves a None out, so the column gets its default; an update refuses it.
    assert t.insert({"id": 1109, "a": 1, "b": None}) == 1
    assert t.get({"id": 1109}, ["b"]) == {"b": None}
    raised(ValueError, lambda: t.update({"id": 1109, "b": None}))
    t.delete({"id": 1109})

    at_least_ten = {"op": "CMP", "column": "a", "cond": "GE", "value": 10}
    scanned = t.scan(["id", "a"], filters=at_least_ten)
    assert {"id": 1003, "a": 30} in scanned and {"id": 1010, "a": 10} in scanned, scanned
    span = {
        "name": "PRIMARY",
        "key_columns": ["id"],
        "order": "desc",
        "ranges": [
            {
                "lower": {"values": [1001], "inclusive": True},
                "upper": {"values": [1004], "inclusive": False},
            }
        ],
    }
    assert [row["id"] for row in t.scan(["id"], index=span)] == [1003, 1002, 1001]
    assert len(t.scan(["id"], limit=2)) == 2

    assert t.delete([{"id": key} for key in range(1000, 1011)]) == 11
    assert t.get({"id": 1003}) is None
    raised(hops.NotFoundError, lambda: t.delete({"id": 1003}))


def frames(db, t):
    clear(t, 1200, 1205)
    frame = pd.DataFrame({"id": [1200, 1201, 1202], "a": [1, None, 3], "secret": [7, 8, 9]})
    assert t.insert(frame) == 3
    assert t.upsert(pl.DataFrame({"id": [1203, 1204], "a": [4, 5]})) == 2
    assert t.update(pa.table({"id": pa.array([1200], pa.int64()), "b": [20]})) == 1
    keys = pd.DataFrame({"id": [1200, 1201, 1299, 1204]})

    listed = t.get_many(keys, ["a", "b"])
    assert listed == [{"a": 1, "b": 20}, {"a": None, "b": None}, None, {"a": 5, "b": None}]
    arrow = t.get_many(keys, ["a", "b"], return_type="arrow")
    assert arrow.schema.types == [pa.int32(), pa.int32()]
    assert arrow.to_pylist() == [
        {"a": 1, "b": 20},
        {"a": None, "b": None},
        {"a": None, "b": None},
        {"a": 5, "b": None},
    ]
    whole = t.get_many(pl.DataFrame({"id": [1202]}), return_type="polars")
    assert whole.to_dicts() == [{"id": 1202, "a": 3, "b": None, "secret": 9}]
    pandas = t.get_many(keys, ["a"], return_type="pandas")
    assert pandas["a"].iloc[0] == 1 and len(pandas) == 4

    in_range = {
        "op": "AND",
        "args": [
            {"op": "CMP", "column": "id", "cond": "GE", "value": 1200},
            {"op": "CMP", "column": "id", "cond": "LE", "value": 1204},
        ],
    }
    scanned = t.scan(["id", "a"], filters=in_range, return_type="pandas")
    assert sorted(scanned["id"].tolist()) == [1200, 1201, 1202, 1203, 1204]

    # A null in a frame cannot be told from an absent value, so an update refuses it.
    raised(ValueError, lambda: t.update(pd.DataFrame({"id": [1200, 1201], "a": [1, None]})))
    assert t.delete(pl.DataFrame({"id": [1200, 1201, 1202, 1203, 1204]})) == 5


def batches(t):
    small = connect(batch_size=4).table("t", schema=T_COLUMNS, primary_key=["id"])
    clear(t, 1300, 1312)
    assert small.insert([{"id": 1300 + i, "a": i} for i in range(10)]) == 10
    assert [row["a"] for row in small.get_many([{"id": 1300 + i} for i in range(10)])] == list(
        range(10)
    )
    # Rows 5 and 9 do not exist. The request that holds row 5 fails, and the one after it,
    # with row 9, is not sent.
    changes = [{"id": (1900 if i in (5, 9) else 1300) + i, "a": 50 + i} for i in range(10)]
    missing = raised(hops.NotFoundError, lambda: small.update(changes))
    assert missing.failed == [(5, 404)], missing.failed
    after = [row["a"] for row in t.get_many([{"id": 1300 + i} for i in range(10)], ["a"])]
    assert after == [50, 51, 52, 53, 54, 5, 56, 57, 8, 9], after
    # A row that exists fails an insert request as a whole; its other rows are written all the
    # same, since the server runs each row as a transaction of its own unless set up otherwise.
    again = [{"id": 1311, "a": 1}, {"id": 1300, "a": 1}, {"id": 1312, "a": 1}]
    duplicate = raised(hops.ConflictError, lambda: small.insert(again))
    assert duplicate.failed == [], duplicate.failed
    assert t.get_many([{"id": 1311}, {"id": 1312}], ["a"]) == [{"a": 1}, {"a": 1}]
    clear(t, 1300, 1312)


def aggregates(db, t):
    clear(t, 1400, 1404)
    t.insert([{"id": 1400 + i, "a": i + 1, "b": 1 if i < 2 else 2} for i in range(5)])
    where = "where id >= 1400 and id <= 1404"
    sql = (
        "select count(*) as n, sum(a) as s, avg(a) as av, min(a) as lo, max(a) as hi "
        f"from t {where}"
    )
    assert db.query(sql) == [{"n": 5, "s": 15, "av": 3.0, "lo": 1, "hi": 5}]
    [exact] = db.query(sql, types={"av": "decimal(14,4)"})
    assert str(exact["av"]) == "3.0000", exact
    table = db.query(sql, arrow=True, types={"av": "decimal(14,4)"})
    assert table.schema.types == [
        pa.int64(),
        pa.int64(),
        pa.decimal128(14, 4),
        pa.int64(),
        pa.int64(),
    ]
    assert table.to_pylist() == [{"n": 5, "s": 15, "av": Decimal("3.0000"), "lo": 1, "hi": 5}]
    grouped = db.query(f"select b, count(*) as n from t {where} group by b")
    assert sorted((row["b"], row["n"]) for row in grouped) == [(1, 2), (2, 3)], grouped
    assert db.query("select count(*) as n from t where id = 987654321") == [{"n": 0}]
    refused = raised(hops.RonDBError, lambda: db.query("select no_such_column from t"))
    assert refused.status in (400, 401), refused.status
    t.delete([{"id": 1400 + i} for i in range(5)])


def ring(db):
    events = db.table("ring")
    # A ring of three slots per user keeps the newest three appends.
    assert events.append([{"user_id": 42, "payload": f"e{i}", "n": i} for i in range(5)]) == 5
    assert events.append(pd.DataFrame({"user_id": [43], "payload": ["other"], "n": [0]})) == 1
    slots = [{"user_id": 42, "ring_idx": slot} for slot in (1, 2, 3)]
    kept = events.get_many(slots, columns=["n", "payload"])
    assert sorted(row["n"] for row in kept) == [2, 3, 4], kept
    assert {row["payload"] for row in kept} == {"e2", "e3", "e4"}
    assert events.get({"user_id": 43, "ring_idx": 1}, columns=["payload"]) == {"payload": "other"}
    # A column that an append leaves out gets its default in a slot that held a value.
    assert events.append([{"user_id": 44, "payload": f"e{i}", "n": i} for i in range(3)]) == 3
    assert events.append([{"user_id": 44, "payload": f"new{i}"} for i in range(3)]) == 3
    refilled = events.get_many([{"user_id": 44, "ring_idx": slot} for slot in (1, 2, 3)])
    assert [row["n"] for row in refilled] == [None] * 3, refilled
    whole = events.get({"user_id": 42, "ring_idx": 1})
    assert set(whole) == {"user_id", "ring_idx", "ring_meta", "payload", "n"}
    assert whole["ring_meta"] is None or isinstance(whole["ring_meta"], bytes)
    raised(ValueError, lambda: events.append({"user_id": 42, "ring_idx": 1, "n": 1}))
    reader = connect(READER_USER).table("ring")
    assert reader.get({"user_id": 43, "ring_idx": 1}, columns=["n"]) == {"n": 0}
    raised(hops.AuthError, lambda: reader.append({"user_id": 42, "n": 1}))


def timestamps(db):
    events = db.table("ring_ttl", event_time="ts")
    # Rows expire an hour after their time, so the time written is now.
    now = dt.datetime.now(UTC).replace(microsecond=123456)
    east = now.astimezone(dt.timezone(dt.timedelta(hours=5, minutes=30)))
    text = 'snö "quoted" \\ back\nline\ttab ✓'
    assert events.append({"user_id": 71, "ts": east, "payload": text}) == 1
    frame = pd.DataFrame({"user_id": [72], "ts": [pd.Timestamp(now)], "payload": ["frame"]})
    assert events.append(frame) == 1

    slots = [{"user_id": user, "ring_idx": slot} for user in (71, 72) for slot in (1, 2, 3)]
    stored = [row for row in events.get_many(slots, ["ts", "payload"]) if row is not None]
    assert {"ts": now, "payload": text} in stored, stored
    assert {"ts": now, "payload": "frame"} in stored, stored
    assert all(row["ts"].utcoffset() == dt.timedelta(0) for row in stored)

    newest = {"op": "CMP", "column": "ts", "cond": "GE", "value": now}
    scanned = events.scan(["user_id", "ts", "payload"], filters=newest, return_type="arrow")
    assert scanned.schema.field("ts").type == pa.timestamp("us", tz="UTC")
    assert {"user_id": 71, "ts": now, "payload": text} in scanned.to_pylist()
    # A ring with a TTL takes every column: the payload is missing here.
    raised(hops.RonDBError, lambda: events.append({"user_id": 71, "ts": now}))


def grants():
    limited = connect(COLUMN_USER)
    # Reading the schema needs SELECT on every column, which this user does not have.
    refused = raised(hops.AuthError, lambda: limited.table("t"))
    assert "declare the table's columns" in refused.message
    t = limited.table("t", schema=T_COLUMNS, primary_key=["id"])
    assert t.get({"id": 1}, columns=["a"]) == {"a": 10}
    assert t.get_many([{"id": 1}, {"id": 2}], columns=["a"]) == [{"a": 10}, {"a": 11}]
    for refused_call in (
        lambda: t.get({"id": 1}),
        lambda: t.get({"id": 1}, columns=["secret"]),
        lambda: t.scan(["id", "secret"]),
        lambda: t.update({"id": 1, "b": 1}),
        lambda: t.delete({"id": 1}),
        lambda: limited.query("select sum(secret) as s from t"),
    ):
        raised(hops.AuthError, refused_call)
    assert t.scan(["id", "a"], limit=1000)
    assert limited.query("select count(*) as n from t where a >= 0")[0]["n"] >= 2

    stranger = connect(USER, "not-the-password").table("t", schema=T_COLUMNS, primary_key=["id"])
    raised(hops.AuthError, lambda: stranger.get({"id": 1}))
    raised(hops.AuthError, lambda: connect(USER, "not-the-password").table("t"))


def tls():
    if not VERIFY:
        # The certificate that cannot be verified is refused before anything is sent.
        # It is no UnavailableError: another attempt meets the same certificate.
        refused = raised(hops.RonDBError, lambda: connect(verify=True, timeout=10).ping())
        assert refused.status == 0 and "was not accepted" in refused.message
        print(f"    a verified connection: {refused.message.partition(': ')[2]}")
    elif CA_FILE is not None:
        # The certificate is from a private authority: the built-in ones do not know it.
        unknown = raised(hops.RonDBError, lambda: connect(ca_file=None, timeout=10).ping())
        assert unknown.status == 0 and "was not accepted" in unknown.message
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        hops.connect(HOST, USER, PASSWORD, DATABASE, port=PORT, verify=False).ping()
    assert any("not verified" in str(warning.message) for warning in caught)


class LosingProxy:
    """Relays connections to the server and loses the reply to a large request: once more than
    `threshold` bytes have gone to the server on a connection, nothing comes back on it, and
    it is closed after `hold` seconds."""

    def __init__(self, threshold=8192, hold=2.0):
        self.threshold = threshold
        self.hold = hold
        self.connections = 0
        self.listener = socket.create_server(("127.0.0.1", 0))
        self.port = self.listener.getsockname()[1]
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self):
        while True:
            client, _ = self.listener.accept()
            self.connections += 1
            threading.Thread(target=self._relay, args=(client,), daemon=True).start()

    def _relay(self, client):
        with client, socket.create_connection((HOST, PORT)) as server:
            selector = selectors.DefaultSelector()
            selector.register(client, selectors.EVENT_READ)
            selector.register(server, selectors.EVENT_READ)
            sent = 0
            cut_at = None
            while cut_at is None or time.monotonic() < cut_at:
                for key, _ in selector.select(0.05):
                    data = key.fileobj.recv(65536)
                    if not data:
                        return
                    if key.fileobj is client:
                        server.sendall(data)
                        sent += len(data)
                        if sent > self.threshold and cut_at is None:
                            cut_at = time.monotonic() + self.hold
                    elif cut_at is None:
                        client.sendall(data)


def lost_reply(t):
    clear(t, 2000, 2199)
    proxy = LosingProxy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # The proxy is not the host the certificate names.
        through = hops.connect("127.0.0.1", USER, PASSWORD, DATABASE, port=proxy.port, verify=False)
    lossy = through.table("t", schema=T_COLUMNS, primary_key=["id"])
    written = [{"id": 2000 + i, "a": i, "b": i, "secret": i} for i in range(200)]
    unknown = raised(hops.UnknownOutcomeError, lambda: lossy.upsert(written))
    assert unknown.status == 0
    # The write was not sent a second time, and it was applied.
    assert proxy.connections == 1, proxy.connections
    stored = t.get_many([{"id": row["id"]} for row in written], ["a"])
    assert [row and row["a"] for row in stored] == list(range(200))
    clear(t, 2000, 2199)


def types(db):
    table = db.table(TYPES_TABLE)
    key = {"id": 2**64 - 1}
    if table.get(key, ["tiny"]) is not None:
        table.delete(key)
    moment = dt.datetime(2026, 1, 2, 3, 4, 5, 123456)
    row = {
        "id": 2**64 - 1,
        "tiny": -128,
        "small": 65535,
        "medium": -8388608,
        "big": -(2**63),
        "ratio": 1.1,
        "score": 0.1,
        "price": Decimal("12.50"),
        "name": 'snö "quoted" \\ back\nline',
        "raw": b"\x00\xff\x10",
        "day": dt.date(2026, 1, 2),
        "at": moment,
        "plain": moment,
        "seen": moment.replace(tzinfo=UTC),
        "yr": 2026,
    }
    assert table.insert(row) == 1
    # A DATETIME without fractional digits drops them.
    stored = row | {"plain": moment.replace(microsecond=0)}
    read = table.get(key)
    assert read == stored, read
    assert str(read["price"]) == "12.50"
    [scanned] = table.scan(filters={"op": "CMP", "column": "tiny", "cond": "EQ", "value": -128})
    assert scanned == stored, scanned
    arrow = table.get_many([key], return_type="arrow")
    assert arrow.to_pylist() == [stored | {"ratio": pa.scalar(1.1, pa.float32()).as_py()}]
    raised(ValueError, lambda: table.insert({"id": 1, "tiny": 128}))
    table.delete(key)

    # The other ends of the ranges, and empty values, from a frame with pandas' own types.
    edge = {
        "id": 2**63,
        "tiny": 127,
        "small": 0,
        "medium": 8388607,
        "big": 2**63 - 1,
        "ratio": -2.5,
        "score": 1e300,
        "price": Decimal("-99999999.99"),
        "name": "",
        "raw": b"",
        "day": dt.date(1970, 1, 1),
        "at": moment,
        "plain": moment,
        "seen": moment.replace(tzinfo=UTC),
        "yr": 1901,
    }
    frame = pd.DataFrame({name: [value] for name, value in edge.items()})
    frame["id"] = frame["id"].astype("uint64")
    keys = frame[["id"]]
    if table.get_many(keys, ["tiny"]) != [None]:
        table.delete(keys)
    assert table.insert(frame) == 1
    stored = edge | {"plain": moment.replace(microsecond=0)}
    assert table.get_many(keys) == [stored], table.get_many(keys)
    back = table.get_many(keys, return_type="pandas")
    assert back["id"].iloc[0] == 2**63 and back["price"].iloc[0] == Decimal("-99999999.99")
    assert table.get_many(keys, return_type="polars")["seen"].to_list() == [stored["seen"]]
    assert table.delete(keys) == 1

    # Values given as text or as numbers of another type are sent as the column means them.
    # The server on its own takes what follows a decimal for nothing, and a time with an
    # offset as if the offset were not there.
    key = {"id": 7}
    if table.get(key, ["tiny"]) is not None:
        table.delete(key)
    given = {
        "id": 7,
        "price": "12.5000",
        "at": "2026-01-02 12:00:00+02:00",
        "seen": "2026-01-02T12:00:00.5+02:00",
        "plain": "2026-01-02 12:00:00.999999",
        "day": "2026-01-02",
        "ratio": 1.23486328125,
    }
    assert table.insert(given) == 1
    columns = ["price", "at", "seen", "plain", "day"]
    stored = {
        "price": Decimal("12.50"),
        "at": dt.datetime(2026, 1, 2, 10, 0),
        "seen": dt.datetime(2026, 1, 2, 10, 0, 0, 500000, tzinfo=UTC),
        # The digits a column does not keep are cut off, not rounded as MySQL rounds them.
        "plain": dt.datetime(2026, 1, 2, 12, 0),
        "day": dt.date(2026, 1, 2),
    }
    read = table.get(key, columns)
    assert read == stored, read
    assert str(read["price"]) == "12.50"
    only_this = {"op": "CMP", "column": "id", "cond": "EQ", "value": 7}
    # A scan gives a FLOAT as it is stored. A read by key gives it as MySQL prints one, with
    # six significant digits, until the server prints more.
    assert table.scan(["ratio"], filters=only_this) == [{"ratio": 1.2348633}]
    assert table.get(key, ["ratio"])["ratio"] in (1.23486, 1.2348633)
    table.delete(key)
    for column, value in [
        ("price", "12.505"),
        ("price", 0.1 + 0.2),
        ("price", "12.50xyz"),
        ("price", "123456789"),
        ("at", "2026-01-02 12:00:00 UTC"),
        ("seen", "yesterday"),
        ("day", "2026-01-02 12:00:00"),
        ("big", float(2**63)),
        ("id", float(2**64)),
    ]:
        refused = {"id": 7, "tiny": 1} | {column: value}
        raised(ValueError, lambda refused=refused: table.insert(refused))
    assert table.get(key, ["tiny"]) is None


def main():
    db = connect()
    t = schema(db)
    sections = [
        ("rows", lambda: rows(db, t)),
        ("frames", lambda: frames(db, t)),
        ("batches", lambda: batches(t)),
        ("aggregates", lambda: aggregates(db, t)),
        ("ring", lambda: ring(db)),
        ("timestamps", lambda: timestamps(db)),
        ("grants", grants),
        ("tls", tls),
        ("lost reply", lambda: lost_reply(t)),
    ]
    if TYPES_TABLE:
        sections.append(("types", lambda: types(db)))
    print("ok  schema")
    for name, section in sections:
        section()
        print(f"ok  {name}")
    db.close()
    skipped = "" if TYPES_TABLE else ", without the types table"
    print(f"every operation behaved as expected ({len(sections) + 1} sections{skipped})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
