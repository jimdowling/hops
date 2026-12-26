# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""Writes rows through a REST server, reads them as feature vectors, waits until lakeSync
has copied them into Iceberg tables and reads the same feature views from there. Every value
read is compared with one computed here from the rows written. A view with transformation
functions has to give the same values online and offline, also after it is saved and loaded.

Not part of the unit tests: it needs a running REST server in MySQL authentication mode, at
least RonDB 26.10.2, and a database with these tables,

    CREATE TABLE customers (user_id BIGINT NOT NULL PRIMARY KEY, updated DATETIME(6) NOT NULL,
        country VARCHAR(2), tier INT) ENGINE=NDB;
    CREATE TABLE profiles (user_id BIGINT NOT NULL, updated DATETIME(6) NOT NULL, tier INT,
        score DOUBLE, PRIMARY KEY (user_id, updated)) ENGINE=NDB;
    CREATE TABLE transactions (user_id BIGINT NOT NULL, ts DATETIME(6) NOT NULL,
        amount DECIMAL(10,2) NOT NULL, category VARCHAR(20),
        PRIMARY KEY (user_id, ts)) ENGINE=NDB;
    CREATE TABLE chargebacks (user_id BIGINT NOT NULL, ts DATETIME(6) NOT NULL,
        is_fraud INT NOT NULL, PRIMARY KEY (user_id, ts)) ENGINE=NDB;

a MySQL user with SELECT, INSERT, UPDATE and DELETE on them, and a lakeSync that copies the
four tables into an Iceberg REST catalog: `customers` in mirror mode, the others in append
mode, each under its database and name.

An append-mode table keeps every change, so each run writes users of its own, a thousand
ids from the second it starts in, and every view is filtered to them. The run deletes its
rows from RonDB when it ends. It is told where the server and the catalog are by the
environment:

    HOPS_CHECK_HOST, HOPS_CHECK_PORT (4406 if unset), HOPS_CHECK_DATABASE
    HOPS_CHECK_CA_FILE       the certificate authority of the server, if it is a private one
    HOPS_CHECK_VERIFY        0 for a server whose certificate cannot be verified
    HOPS_CHECK_USER, HOPS_CHECK_PASSWORD_FILE
    HOPS_CHECK_CATALOG_URI, HOPS_CHECK_WAREHOUSE
    HOPS_CHECK_CLIENT_ID_FILE, HOPS_CHECK_CLIENT_SECRET_FILE
                             files that hold the catalog's OAuth2 client credentials
    HOPS_CHECK_OAUTH2_SCOPE  optional
    HOPS_CHECK_ACCESS_DELEGATION
                             optional, `none` for a catalog that hands out no credentials
    HOPS_CHECK_S3_ENDPOINT   optional, with its scheme
    HOPS_CHECK_S3_ACCESS_KEY_FILE, HOPS_CHECK_S3_SECRET_KEY_FILE
    HOPS_CHECK_S3_REGION, HOPS_CHECK_S3_URL_STYLE
                             optional
    HOPS_CHECK_WAIT          seconds to wait for lakeSync, 120 if unset

    python tests/integration/e2e_check.py
"""

from __future__ import annotations

import datetime as dt
import math
import os
import pathlib
import statistics
import sys
import tempfile
import time
import warnings
from decimal import Decimal

import pandas
import pyarrow as pa
import pyarrow.compute as pc

import hops
from hops import errors
from hops.resolve import resolve
from hops.sql.source import CHECKPOINT, DELETE, OPERATION, SEQUENCE
from hops.transformation import TransformationError, TransformationStatistics

HOST = os.environ["HOPS_CHECK_HOST"]
PORT = int(os.environ.get("HOPS_CHECK_PORT", "4406"))
DATABASE = os.environ["HOPS_CHECK_DATABASE"]
CA_FILE = os.environ.get("HOPS_CHECK_CA_FILE")
VERIFY = os.environ.get("HOPS_CHECK_VERIFY", "1") != "0"
USER = os.environ["HOPS_CHECK_USER"]
WAIT = float(os.environ.get("HOPS_CHECK_WAIT", "120"))

STARTED = dt.datetime.now(dt.timezone.utc)
NOW = STARTED.replace(tzinfo=None)
SPAN = 1000
FIRST = int(STARTED.timestamp()) * SPAN
U1, U2, U3, U4, U5, U6, U7, NOBODY = (FIRST + n for n in range(1, 9))
BULK = range(FIRST + 100, FIRST + 140)
WINDOW = dt.timedelta(days=30)
TICK = dt.timedelta(microseconds=1)


def ago(**duration):
    return NOW - dt.timedelta(**duration)


def customer(user_id, updated, country, tier):
    return {"user_id": user_id, "updated": updated, "country": country, "tier": tier}


def profile(user_id, updated, tier, score):
    return {"user_id": user_id, "updated": updated, "tier": tier, "score": score}


def spent(user_id, ts, amount, category):
    return {"user_id": user_id, "ts": ts, "amount": Decimal(amount), "category": category}


def label(user_id, ts, is_fraud):
    return {"user_id": user_id, "ts": ts, "is_fraud": is_fraud}


# U1 has more transactions than a collect keeps, one of them older than the window.
# U2's customer row is updated after its first label, its newest profile is deleted, and
# its average spend has no end of decimals. U3 has no transactions, a label older than its
# only profile and a label that is deleted. U4 has a profile, a customer row and a
# transaction at the very time of a label, a profile a microsecond after it, a label a
# microsecond before it, and transactions at and around the start of the windows of the
# two labels. U5 loses its customer row. U6 has one transaction, older than the window,
# and U7 one that is deleted. NOBODY has no rows.
MOMENT = ago(days=1)
CORRECTED = ago(days=1, hours=1)
DELETED = ago(hours=3)
REWRITTEN = ago(days=1, hours=3)
MISTAKEN = ago(hours=7)
CUSTOMERS = [
    customer(U1, ago(days=4), "SE", 2),
    customer(U2, ago(days=5), "NO", 1),
    customer(U3, ago(days=2), None, 3),
    customer(U4, MOMENT, "FI", 0),
    customer(U6, ago(days=1), "DK", 2),
    customer(U7, ago(days=1), "NO", 4),
    customer(U5, ago(days=3), "SE", 1),
]
TX = [
    spent(U1, ago(days=45), "999.99", "food"),
    spent(U1, ago(days=3, hours=2), "12.50", "food"),
    spent(U1, ago(days=2, hours=5), "40.00", "fuel"),
    spent(U1, CORRECTED, "19.00", "food"),
    spent(U1, ago(hours=6), "7.25", None),
    spent(U1, DELETED, "250.00", "food"),
    spent(U2, ago(days=2), "5.00", "misc"),
    spent(U2, ago(days=1), "59.50", "food"),
    spent(U2, ago(hours=9), "0.50", "tips"),
    spent(U4, MOMENT - WINDOW - 2 * TICK, "1.00", "food"),
    spent(U4, MOMENT - WINDOW - TICK, "2.00", "food"),
    spent(U4, MOMENT - WINDOW, "4.00", "food"),
    spent(U4, REWRITTEN, "100.00", "food"),
    spent(U4, MOMENT, "8.00", "fuel"),
    spent(U4, ago(minutes=30), "0.01", "tips"),
    spent(U5, ago(days=1), "15.00", "food"),
    spent(U6, ago(days=40), "33.00", "food"),
    spent(U7, ago(hours=8), "21.00", "food"),
]
PROFILES = [
    profile(U1, ago(days=4), 1, 0.25),
    profile(U1, ago(days=2), 2, 0.5),
    profile(U1, ago(hours=12), 3, 0.9),
    profile(U2, ago(days=3), 1, 1.5),
    profile(U2, ago(days=1), None, 2.5),
    profile(U2, MISTAKEN, 9, 9.5),
    profile(U3, ago(days=1), 2, -0.5),
    profile(U4, MOMENT, 5, 3.25),
    profile(U4, MOMENT + TICK, 6, 9.75),
]
LABELS = [
    label(U1, ago(days=3), 0),
    label(U1, ago(hours=2), 1),
    label(U2, ago(days=2), 0),
    label(U2, ago(hours=1), 1),
    label(U3, ago(days=1, hours=6), 0),
    label(U3, MISTAKEN, 1),
    label(U4, MOMENT, 1),
    label(U4, MOMENT - TICK, 0),
    label(U5, ago(hours=5), 1),
]
BULK_CUSTOMERS = [
    customer(user, ago(days=3), ("SE", "NO", "FI", "DK")[user % 4], user % 5) for user in BULK
]
BULK_TX = [
    spent(
        user,
        ago(hours=5 * n + 1, minutes=user % 60),
        f"{(user * 7 + n * 13) % 90}.{user % 100:02d}",
        ("food", "fuel", "rent", "misc")[(user + n) % 4],
    )
    for user in BULK
    for n in range(4)
]
BULK_PROFILES = [
    profile(user, updated, (user + n) % 3, (user % 40) / 8 + 0.1 * n)
    for user in BULK
    for n, updated in enumerate((ago(days=2, minutes=user % 60), ago(hours=4)))
]
# Between the two profiles of an even user, after both of an odd one.
BULK_LABELS = [
    label(user, ago(hours=1) if user % 2 else ago(days=1), int(user % 3 == 0)) for user in BULK
]

WITHIN = {
    "op": "AND",
    "args": [
        {"op": "CMP", "column": "user_id", "cond": "GE", "value": FIRST},
        {"op": "CMP", "column": "user_id", "cond": "LE", "value": FIRST + SPAN - 1},
    ],
}
VECTOR = [
    "user_id",
    "updated",
    "country",
    "tier",
    "d30_amount_count",
    "d30_amount_sum",
    "d30_amount_avg",
    "d30_amount_min",
    "d30_amount_max",
    "last_transactions_collect",
]
TRAINING = [
    "user_id",
    "ts",
    "p_updated",
    "p_tier",
    "p_score",
    "c_updated",
    "c_country",
    "c_tier",
]
PLAIN = [*TRAINING, "amount_per_tier"]
MODEL = [
    "user_id",
    "ts",
    "p_updated",
    "p_tier",
    "p_score",
    "c_updated",
    "c_tier",
    "amount_per_tier",
    "c_country_code",
    "p_age_hours",
    "p_stale",
    "p_score_scaled",
]


def secret(name):
    path = os.environ.get(name)
    return None if path is None else pathlib.Path(path).read_text().strip()


def connect():
    with warnings.catch_warnings():
        if not VERIFY:
            warnings.simplefilter("ignore")
        return hops.connect(
            HOST,
            USER,
            pathlib.Path(os.environ["HOPS_CHECK_PASSWORD_FILE"]).read_text(),
            DATABASE,
            port=PORT,
            ca_file=CA_FILE,
            verify=VERIFY,
        )


def lake_of():
    return hops.offline(
        os.environ["HOPS_CHECK_CATALOG_URI"],
        os.environ["HOPS_CHECK_WAREHOUSE"],
        client_id=secret("HOPS_CHECK_CLIENT_ID_FILE"),
        client_secret=secret("HOPS_CHECK_CLIENT_SECRET_FILE"),
        oauth2_scope=os.environ.get("HOPS_CHECK_OAUTH2_SCOPE"),
        access_delegation_mode=os.environ.get("HOPS_CHECK_ACCESS_DELEGATION"),
        s3_endpoint=os.environ.get("HOPS_CHECK_S3_ENDPOINT"),
        s3_access_key=secret("HOPS_CHECK_S3_ACCESS_KEY_FILE"),
        s3_secret_key=secret("HOPS_CHECK_S3_SECRET_KEY_FILE"),
        s3_region=os.environ.get("HOPS_CHECK_S3_REGION"),
        s3_url_style=os.environ.get("HOPS_CHECK_S3_URL_STYLE"),
    )


def raised(error, call):
    try:
        call()
    except error as caught:
        return caught
    raise AssertionError(f"no {error.__name__} was raised")


class Stored:
    """A table and the rows it holds after the writes made through this object, by primary
    key: what every read is compared with."""

    def __init__(self, table):
        self.table = table
        self.rows = {}

    def key(self, row):
        return tuple(row[name] for name in self.table.primary_key)

    def insert(self, rows, frame=None):
        """`rows` is a dict or a list of dicts; `frame` makes of them what is written."""
        given = [rows] if isinstance(rows, dict) else rows
        sent = self.table.insert(rows if frame is None else frame(rows))
        assert sent == len(given), f"{self.table.name}: {sent} of {len(given)} rows were sent"
        for row in given:
            self.rows[self.key(row)] = {
                name: row.get(name) for name in self.table.schema.column_names
            }

    def update(self, row):
        self.table.update(row)
        self.rows[self.key(row)].update(row)

    def upsert(self, row):
        self.table.upsert(row)
        self.rows[self.key(row)].update(row)

    def delete(self, key):
        self.table.delete(key)
        del self.rows[self.key(key)]

    def differs(self, read, wanted=None):
        """The first difference between the rows `read` and the rows `wanted`, by default
        those the table holds, in any order; None when they are the same rows with values
        of the same types."""
        name = self.table.name
        found = {self.key(row): row for row in read}
        wanted = self.rows if wanted is None else {self.key(row): row for row in wanted}
        if len(found) != len(read):
            return f"{name}: {len(read)} rows were read of {len(found)} keys"
        if set(found) != set(wanted):
            unlike = sorted(set(found) ^ set(wanted))
            return f"{name}: {len(unlike)} keys are read or written and not both, as {unlike[0]}"
        for key, row in wanted.items():
            got = found[key]
            if got != row or any(type(got[column]) is not type(row[column]) for column in row):
                return f"{name}: {got!r} was read, not {row!r}"
        return None


class Tables:
    def __init__(self, db):
        # Without an event time: the first view joins a customer with its transactions as
        # they are now, not as they were when the customer row was written.
        self.customers = Stored(db.table("customers"))
        self.customers_then = db.table("customers", event_time="updated")
        self.profiles = Stored(db.table("profiles", event_time="updated"))
        self.tx = Stored(db.table("transactions", event_time="ts"))
        self.labels = Stored(db.table("chargebacks", event_time="ts"))
        self.all = (self.customers, self.profiles, self.tx, self.labels)
        self.written = 0.0

    def clear(self):
        """Deletes the rows of this run's users, whatever the tables hold of them."""
        for stored in self.all:
            table = stored.table
            while held := table.scan(list(table.primary_key), filters=WITHIN, limit=1000):
                table.delete(held)


def own(table):
    """The filter that keeps a query to the users of this run."""
    return (table.user_id >= FIRST) & (table.user_id < FIRST + SPAN)


def tx_frame(rows):
    schema = pa.schema(
        [
            ("user_id", pa.int64()),
            ("ts", pa.timestamp("us")),
            ("amount", pa.decimal128(10, 2)),
            ("category", pa.string()),
        ]
    )
    return pa.Table.from_pylist(rows, schema=schema)


def write(t):
    t.customers.insert(CUSTOMERS[:-1] + BULK_CUSTOMERS)
    t.customers.insert(CUSTOMERS[-1])
    t.tx.insert(TX)
    t.tx.insert(BULK_TX, frame=tx_frame)
    t.profiles.insert(PROFILES)
    t.profiles.insert(BULK_PROFILES, frame=pandas.DataFrame)
    t.labels.insert(LABELS + BULK_LABELS)

    # What the offline tables record as further changes of rows written above.
    t.customers.update({"user_id": U2, "updated": ago(hours=3), "country": "DK", "tier": 4})
    t.customers.delete({"user_id": U5})
    t.tx.update({"user_id": U1, "ts": CORRECTED, "amount": Decimal("25.75")})
    t.tx.delete({"user_id": U1, "ts": DELETED})
    t.tx.delete({"user_id": U7, "ts": ago(hours=8)})
    t.tx.delete({"user_id": U4, "ts": REWRITTEN})
    t.tx.insert(spent(U4, REWRITTEN, "110.00", "rent"))
    t.profiles.upsert(profile(U1, ago(days=2), 2, 0.7341))
    t.profiles.delete({"user_id": U2, "updated": MISTAKEN})
    t.labels.update({"user_id": U2, "ts": ago(days=2), "is_fraud": 1})
    t.labels.delete({"user_id": U3, "ts": MISTAKEN})
    t.written = time.monotonic()

    for stored in t.all:
        held = stored.table.scan(filters=WITHIN, limit=len(stored.rows) + 1)
        assert not (why := stored.differs(held)), why
    assert t.tx.table.get({"user_id": U1, "ts": DELETED}) is None
    corrected = t.tx.table.get({"user_id": U1, "ts": CORRECTED}, ["amount", "category"])
    assert corrected == {"amount": Decimal("25.75"), "category": "food"}, corrected
    keys = [{"user_id": U2, "updated": ago(days=1)}, {"user_id": NOBODY, "updated": NOW}]
    frame = t.profiles.table.get_many(keys, ["tier", "score"], return_type="pandas")
    assert len(frame) == 2 and frame["score"].iloc[0] == 2.5, frame
    assert frame[["tier", "score"]].iloc[1].isna().all(), frame
    assert pandas.isna(frame["tier"].iloc[0]), frame


def spend_view(db, t):
    """The customer row, the spend of the last 30 days and the three newest transactions."""
    tx = t.tx.table
    spend = tx.select([]).aggregate({"amount": ["count", "sum", "avg", "min", "max"]}, WINDOW)
    newest = tx.select(["amount", "category"]).collect(3)
    customers = t.customers.table
    query = (
        customers.select(["user_id", "updated", "country", "tier"])
        .join(spend, on=["user_id"], prefix="d30_")
        .join(newest, on=["user_id"], prefix="last_")
        .filter(own(customers))
    )
    return db.create_feature_view("customer_spend", query, 1)


def fraud_query(t):
    """Each label with the profile and the customer row as of the label's time."""
    labels = t.labels.table
    return (
        labels.select(["user_id", "ts", "is_fraud"])
        .join(t.profiles.table.select(["updated", "tier", "score"]), on=["user_id"], prefix="p_")
        .join(t.customers_then.select(["updated", "country", "tier"]), on=["user_id"], prefix="c_")
        .filter(own(labels))
    )


def fraud_view(db, t):
    return db.create_feature_view("fraud", fraud_query(t), 1, labels=["is_fraud"])


def history_view(db, t, windowed):
    """The fraud view with what the user's transactions fold into at the label's time:
    count and sum of all up to it, the three newest and, with `windowed`, count and sum of
    those in the window up to it."""
    tx = t.tx.table
    spent = {"amount": ["count", "sum"]}
    query = (
        fraud_query(t)
        .join(tx.select([]).aggregate(spent), on=["user_id"], prefix="ever_")
        .join(tx.select(["amount", "category"]).collect(3), on=["user_id"], prefix="last_")
    )
    if windowed:
        query.join(tx.select([]).aggregate(spent, WINDOW), on=["user_id"], prefix="d30_")
    return db.create_feature_view("fraud_history", query, 1, labels=["is_fraud"])


OF_X = TransformationStatistics("x")
OF_COUNTRY = TransformationStatistics("c_country")


@hops.udf(float, mode="python")
def amount_per_tier(tx_amount, c_tier):
    if tx_amount is None or c_tier is None:
        return None
    return float(tx_amount) / (c_tier + 1)


@hops.udf(float, mode="pandas")
def scaled(x, statistics=OF_X):
    return (x - statistics.x.mean) / statistics.x.std_dev


@hops.udf([float, bool], mode="arrow")
def profile_age(ts, p_updated):
    age = pc.microseconds_between(p_updated, ts)
    return pc.divide(pc.cast(age, pa.float64()), 3.6e9), pc.greater(age, 86_400_000_000)


@hops.udf(int, drop=["c_country"], mode="python")
def country_code(c_country, statistics=OF_COUNTRY):
    known = statistics.c_country.unique_values
    if c_country is None:
        return None
    return known.index(c_country) if c_country in known else -1


def model_view(db, t):
    """The fraud view as a model is given it. The amount of the payment in question comes
    with a request; for a label it is that of the user's newest transaction at the label's
    time, which only training data reads."""
    payment = t.tx.table.select(["amount"])
    return db.create_feature_view(
        "fraud_model",
        fraud_query(t).join(payment, on=["user_id"], prefix="tx_"),
        1,
        labels=["is_fraud"],
        training_helper_columns=["tx_amount"],
        on_demand_functions=[amount_per_tier],
        transformation_functions=[
            scaled("p_score").alias("p_score_scaled"),
            profile_age.alias("p_age_hours", "p_stale"),
            country_code.alias("c_country_code"),
        ],
    )


def folded(t, user_id, at, window):
    """What the transactions of a user fold into at the time `at`, from the rows written:
    the aggregates of those in `window` up to it, both ends included, or of all up to it
    for None, and the three newest."""
    history = sorted(
        (row for row in t.tx.rows.values() if row["user_id"] == user_id and row["ts"] <= at),
        key=lambda row: row["ts"],
        reverse=True,
    )
    amounts = [row["amount"] for row in history if window is None or row["ts"] >= at - window]
    return {
        "amount_count": len(amounts),
        "amount_sum": sum(amounts) if amounts else None,
        "amount_avg": sum(amounts) / len(amounts) if amounts else None,
        "amount_min": min(amounts, default=None),
        "amount_max": max(amounts, default=None),
        "transactions_collect": [
            {"ts": row["ts"], "amount": row["amount"], "category": row["category"]}
            for row in history[:3]
        ],
    }


def vector(t, user_id):
    """The feature vector of the spend view for a user, from the rows written."""
    held = t.customers.rows.get((user_id,), {})
    spend = folded(t, user_id, NOW, WINDOW)
    return {
        "user_id": user_id,
        "updated": held.get("updated"),
        "country": held.get("country"),
        "tier": held.get("tier"),
        **{f"d30_{name}": value for name, value in spend.items() if name != "transactions_collect"},
        "last_transactions_collect": spend["transactions_collect"],
    }


def training_rows(t, start=None, end=None):
    """The rows of the fraud view by label key, from the rows written: of each joined table
    the row that was newest at the label's time. The customer table holds one row per user,
    which a label sees only if it was written by then."""
    rows = {}
    for key, row in t.labels.rows.items():
        user_id, at = key
        if (start is not None and at < start) or (end is not None and at >= end):
            continue
        versions = [
            version
            for version in t.profiles.rows.values()
            if version["user_id"] == user_id and version["updated"] <= at
        ]
        seen = max(versions, key=lambda version: version["updated"], default={})
        held = t.customers.rows.get((user_id,), {})
        if held and held["updated"] > at:
            held = {}
        rows[key] = {
            "user_id": user_id,
            "ts": at,
            "p_updated": seen.get("updated"),
            "p_tier": seen.get("tier"),
            "p_score": seen.get("score"),
            "c_updated": held.get("updated"),
            "c_country": held.get("country"),
            "c_tier": held.get("tier"),
            "is_fraud": row["is_fraud"],
        }
    return rows


def reloaded(db, fv):
    """The view saved to a file and loaded, as a serving program gets it."""
    with tempfile.TemporaryDirectory() as directory:
        path = pathlib.Path(directory) / "view.json"
        fv.save(path)
        with warnings.catch_warnings():
            # Every table is compared with the server's: a warning says one was not.
            warnings.simplefilter("error")
            loaded = db.load_feature_view(path)
    assert loaded.to_dict() == fv.to_dict()
    return loaded


def history_rows(t, windowed, start=None, end=None):
    """The rows of the history view by label key, from the rows written."""
    rows = {}
    for key, row in training_rows(t, start, end).items():
        ever, recent = folded(t, *key, None), folded(t, *key, WINDOW)
        rows[key] = {name: row[name] for name in TRAINING}
        rows[key]["ever_amount_count"] = ever["amount_count"]
        rows[key]["ever_amount_sum"] = ever["amount_sum"]
        rows[key]["last_transactions_collect"] = ever["transactions_collect"]
        if windowed:
            rows[key]["d30_amount_count"] = recent["amount_count"]
            rows[key]["d30_amount_sum"] = recent["amount_sum"]
        rows[key]["is_fraud"] = row["is_fraud"]
    return rows


def paid(t, user_id, at):
    """The amount of the user's newest transaction at the time `at`, None without one."""
    newest = folded(t, user_id, at, None)["transactions_collect"][:1]
    return newest[0]["amount"] if newest else None


def model_rows(t):
    """The rows of the model view by label key, from the rows written, as they are before
    its model-dependent functions."""
    rows = {}
    for key, row in training_rows(t).items():
        amount, tier = paid(t, *key), row["c_tier"]
        rows[key] = {name: row[name] for name in TRAINING}
        rows[key]["amount_per_tier"] = (
            None if amount is None or tier is None else float(amount) / (tier + 1)
        )
        rows[key]["is_fraud"] = row["is_fraud"]
    return rows


def summary(values):
    """The statistics of a feature with the values `values`, as a view holds them."""
    held = [value for value in values if value is not None]
    found = {
        "count": len(held),
        "num_null_values": len(values) - len(held),
        "num_non_null_values": len(held),
        "completeness": len(held) / len(values),
    }
    if all(isinstance(value, float) for value in held):
        found["min"], found["max"], found["sum"] = min(held), max(held), math.fsum(held)
        found["mean"], found["std_dev"] = statistics.fmean(held), statistics.stdev(held)
        found["percentiles"] = statistics.quantiles(held, n=100, method="inclusive")
    else:
        found["exact_num_distinct_values"] = len(set(held))
        found["unique_values"] = sorted(set(held))
        found["histogram"] = [
            {"value": value, "count": held.count(value), "ratio": held.count(value) / len(values)}
            for value in sorted(set(held), key=lambda value: (-held.count(value), value))
        ]
    return found


def modelled(row, fitted):
    """A row of `model_rows` after the model-dependent functions, computed here with the
    statistics `fitted`."""
    score, countries = fitted["p_score"], fitted["c_country"]["unique_values"]
    country = row["c_country"]
    age = None if row["p_updated"] is None else row["ts"] - row["p_updated"]
    code = None
    if country is not None:
        code = countries.index(country) if country in countries else -1
    return {
        **{name: row[name] for name in MODEL if name in row},
        "c_country_code": code,
        "p_age_hours": None if age is None else age / dt.timedelta(hours=1),
        "p_stale": None if age is None else age > dt.timedelta(days=1),
        "p_score_scaled": None
        if row["p_score"] is None
        else (row["p_score"] - score["mean"]) / score["std_dev"],
        "is_fraud": row["is_fraud"],
    }


def same(read, wanted, what):
    assert list(read) == list(wanted), f"{what}: the features are {list(read)}"
    for name, value in wanted.items():
        got = read[name]
        if name.endswith("_avg") and value is not None and got is not None:
            # RonSQL prints an average with four decimals more than its column has.
            assert abs(Decimal(str(got)) - Decimal(str(value))) < Decimal("0.0001"), (
                f"{what}: {name} is {got!r}, not {value!r}"
            )
        else:
            assert got == value and type(got) is type(value), (
                f"{what}: {name} is {got!r}, not {value!r}"
            )


def online(db, fv, t):
    names = [feature.name for feature in fv.vector_features]
    assert names == VECTOR, names
    for user in (U1, U2, U3, U4, U6, U7):
        read = dict(zip(names, fv.get_feature_vector({"user_id": user})))
        same(read, vector(t, user), f"user {user - FIRST}")
    # The window leaves out a row that the collect keeps.
    old = vector(t, U6)
    assert old["d30_amount_count"] == 0 and len(old["last_transactions_collect"]) == 1, old
    raised(errors.MissingFeaturesError, lambda: fv.get_feature_vector({"user_id": U5}))
    newest = vector(t, U1)["last_transactions_collect"]
    scanned = fv.scan_vectors({"user_id": U1}, return_type="list")
    assert scanned == [{"user_id": U1, **row} for row in newest], scanned
    ever = [row["amount"] for row in t.tx.rows.values() if row["user_id"] == U1]
    [direct] = db.query(
        f"SELECT COUNT(*) AS n, SUM(amount) AS total FROM transactions WHERE user_id = {U1};",
        types={"total": "decimal(20,2)"},
    )
    assert direct == {"n": len(ever), "total": sum(ever)}, direct

    users = [U3, U1, NOBODY, *BULK, U5, U2, U6, U7, U4, U1]
    entries = [{"user_id": user} for user in users]
    vectors = fv.get_feature_vectors(entries, allow_missing=True)
    assert len(vectors) == len(users)
    for user, read in zip(users, vectors):
        same(dict(zip(names, read)), vector(t, user), f"user {user - FIRST} of a batch")

    wanted = [vector(t, user) for user in users]
    frame = fv.get_feature_vectors(entries, return_type="pandas", allow_missing=True)
    assert list(frame.columns) == names and frame["user_id"].tolist() == users, frame
    for name in ("country", "d30_amount_count", "d30_amount_sum", "d30_amount_max"):
        read = [None if pandas.isna(value) else value for value in frame[name]]
        assert read == [row[name] for row in wanted], f"{name} of the frame is {read}"
    collected = frame["last_transactions_collect"].tolist()
    assert collected == [row["last_transactions_collect"] for row in wanted], collected

    loaded = reloaded(db, fv)
    for user in (U1, U3):
        read = dict(zip(names, loaded.get_feature_vector({"user_id": user})))
        same(read, vector(t, user), f"user {user - FIRST} of the loaded view")
    return loaded


def behind(lake, stored):
    """How the offline copy of a table differs from the rows written, None when it does not."""
    table = stored.table
    read = lake.read(resolve(table.select_all().filter(own(table))))
    return stored.differs(read.to_pylist())


def wait(lake, t):
    """Polls until each offline table gives this run's rows: the mirror its rows, an append
    table the newest row of each key without the deleted keys."""
    end = time.monotonic() + WAIT
    while late := [why for stored in t.all if (why := behind(lake, stored))]:
        assert time.monotonic() < end, f"{WAIT:g} seconds after the writes, offline {late[0]}"
        time.sleep(2)
    print(f"    the offline tables caught up {time.monotonic() - t.written:.0f} s after the writes")

    # The newest row is picked among several only if the changes are all there.
    name = ".".join(f'"{part}"' for part in lake.relation(t.tx.table).parts)
    changes = lake.execute(
        f'SELECT "user_id", "ts", "{OPERATION}" FROM {name} '
        f'WHERE "user_id" IN ({U1}, {U4}) ORDER BY "{CHECKPOINT}", "{SEQUENCE}"'
    ).to_pylist()

    def operations(*key):
        return [row[OPERATION] for row in changes if (row["user_id"], row["ts"]) == key]

    assert operations(U1, DELETED)[-1:] == [DELETE] and len(operations(U1, CORRECTED)) > 1, changes
    rewritten = operations(U4, REWRITTEN)
    assert DELETE in rewritten and rewritten[-1] != DELETE, changes


def batch(fv, loaded, lake, t):
    """The offline read of the spend view gives every customer the vector the online read
    gives."""
    table = fv.get_batch_data(offline=lake, dataframe_type="arrow")
    assert table.column_names == VECTOR, table.column_names
    rows = {row["user_id"]: row for row in table.to_pylist()}
    users = sorted(user for (user,) in t.customers.rows)
    assert sorted(rows) == users and table.num_rows == len(users), sorted(rows)
    served = fv.get_feature_vectors([{"user_id": user} for user in users])
    for user, read in zip(users, served):
        same(rows[user], dict(zip(VECTOR, read)), f"user {user - FIRST} offline and online")
        same(rows[user], vector(t, user), f"user {user - FIRST} offline")

    frame = loaded.get_batch_data(offline=lake)
    assert list(frame.columns) == VECTOR and sorted(frame["user_id"]) == users, frame
    counts = dict(zip(frame["user_id"], frame["d30_amount_count"]))
    assert counts == {user: vector(t, user)["d30_amount_count"] for user in users}, counts


def by_label(features, labels):
    """Features and labels of a training read as one row per label key."""
    merged = [{**x, **y} for x, y in zip(features.to_pylist(), labels.to_pylist())]
    rows = {(row["user_id"], row["ts"]): row for row in merged}
    assert len(rows) == features.num_rows == labels.num_rows, "a label key is read twice"
    return rows


def training(db, fv, lake, t):
    # Both joins are as of the label's time, which is what `training_rows` computes.
    statement = fv.get_batch_query(offline=lake)
    assert statement.count("ASOF LEFT JOIN") == 2, statement

    wanted = training_rows(t)
    assert len(wanted) % 4 == 0
    features, labels = fv.training_data(offline=lake, dataframe_type="arrow")
    assert features.column_names == TRAINING and labels.column_names == ["is_fraud"]
    read = by_label(features, labels)
    assert sorted(read) == sorted(wanted), sorted(read)
    for key, row in wanted.items():
        same(read[key], row, f"label of user {key[0] - FIRST} at {key[1]}")
    tables = {(DATABASE, name) for name in ("chargebacks", "profiles", "customers")}
    snapshots = fv.training_snapshots
    assert set(snapshots) == tables and None not in snapshots.values(), snapshots

    frame, target = fv.training_data(offline=lake)
    assert list(frame.columns) == TRAINING and len(frame) == len(target) == len(wanted)
    loaded = reloaded(db, fv)
    assert by_label(*loaded.training_data(offline=lake, dataframe_type="arrow")) == read

    # Online the view is read by the keys of its rows: the label's, and the profile's time.
    served = fv.get_feature_vector({"user_id": U4, "ts": MOMENT, "p_updated": MOMENT})
    trained = {name: wanted[(U4, MOMENT)][name] for name in TRAINING}
    same(dict(zip(TRAINING, served)), trained, "the served row of a label")

    # From the start on, before the end: each bound is the time of a label.
    start, end = ago(days=2), ago(hours=2)
    bounded = by_label(*fv.training_data(start, end, offline=lake, dataframe_type="arrow"))
    within = training_rows(t, start, end)
    assert (U2, start) in within and (U1, end) not in within and len(within) < len(wanted)
    assert bounded == within, sorted(bounded)

    parts = fv.train_test_split(0.25, offline=lake, seed=1, dataframe_type="arrow")
    x_train, x_test, y_train, y_test = parts
    train, test = by_label(x_train, y_train), by_label(x_test, y_test)
    assert len(test) == len(wanted) // 4 and len(train) == len(wanted) - len(test)
    assert not set(train) & set(test) and {**train, **test} == wanted
    again = fv.train_test_split(0.25, offline=lake, seed=1, dataframe_type="arrow")
    assert [part.to_pylist() for part in again] == [part.to_pylist() for part in parts]


def history(db, lake, t):
    """Collect and aggregate as of each label's time, in both forms of the statement: an
    aggregate with a window is computed per label, which no ASOF join does, and the others
    are then read per label too."""
    start, end = ago(days=2), ago(hours=2)
    for windowed in (True, False):
        fv = history_view(db, t, windowed)
        statement = fv.get_batch_query(offline=lake)
        assert ("ASOF" in statement) != windowed, statement
        form = "per label" if windowed else "by ASOF joins"

        wanted = history_rows(t, windowed)
        # The two labels of U4 differ in the rows at their own time and at the start of
        # their windows.
        first, second = wanted[U4, MOMENT], wanted[U4, MOMENT - TICK]
        assert (first["ever_amount_sum"], second["ever_amount_sum"]) == (125, 117), first
        if windowed:
            assert (first["d30_amount_sum"], second["d30_amount_sum"]) == (122, 116), first
        read = by_label(*fv.training_data(offline=lake, dataframe_type="arrow"))
        assert sorted(read) == sorted(wanted), sorted(read)
        for key, row in wanted.items():
            same(read[key], row, f"label of user {key[0] - FIRST} at {key[1]}, {form}")

        # The rows before the start still count for the labels after it.
        bounded = by_label(*fv.training_data(start, end, offline=lake, dataframe_type="arrow"))
        within = history_rows(t, windowed, start, end)
        assert sorted(bounded) == sorted(within), sorted(bounded)
        for key, row in within.items():
            same(bounded[key], row, f"bounded label of user {key[0] - FIRST} at {key[1]}, {form}")


def transformed(db, lake, t):
    """Training data of the model view: the statistics are those of the training part of a
    split, and both parts and batch data are transformed with them."""
    fv = model_view(db, t)
    assert fv.request_parameters == ["tx_amount"], fv.request_parameters
    assert [feature.name for feature in fv.transformed_features] == MODEL

    plain = model_rows(t)
    features, labels = fv.training_data(offline=lake, dataframe_type="arrow", transformed=False)
    assert features.column_names == PLAIN and labels.column_names == ["is_fraud"]
    read = by_label(features, labels)
    assert sorted(read) == sorted(plain), sorted(read)
    for key, row in plain.items():
        same(read[key], row, f"untransformed label of user {key[0] - FIRST} at {key[1]}")
    parts = fv.train_test_split(0.25, offline=lake, seed=1, dataframe_type="arrow")
    x_train, x_test, y_train, y_test = parts
    assert x_train.column_names == x_test.column_names == MODEL, x_train.column_names
    assert y_train.column_names == y_test.column_names == ["is_fraud"]
    train, test = by_label(x_train, y_train), by_label(x_test, y_test)
    assert len(test) == len(plain) // 4 and not set(train) & set(test)
    assert sorted({**train, **test}) == sorted(plain)

    split = fv.get_last_accessed_training_dataset()
    fv.init_serving(split)
    fitted = fv.statistics
    assert sorted(fitted) == ["c_country", "p_score"], sorted(fitted)
    for name, held in fitted.items():
        wanted = summary([plain[key][name] for key in train])
        assert sorted(held) == sorted(wanted), f"the statistics of {name} are {sorted(held)}"
        for statistic, value in wanted.items():
            got = held[statistic]
            # A sum of floats depends on the order they are added in.
            near = isinstance(value, float) and math.isclose(got, value, rel_tol=1e-12)
            if statistic == "percentiles":
                near = len(got) == len(value) and all(
                    math.isclose(one, other, rel_tol=1e-9) for one, other in zip(got, value)
                )
            assert near or (got == value and type(got) is type(value)), (
                f"the {statistic} of {name} in the training part is {got!r}, not {value!r}"
            )
    scores = [row["p_score"] for row in plain.values() if row["p_score"] is not None]
    assert fitted["p_score"]["count"] < len(scores), fitted["p_score"]

    for part, rows in (("training", train), ("test", test)):
        for key, row in rows.items():
            wanted = modelled(plain[key], fitted)
            same(row, wanted, f"{part} label of user {key[0] - FIRST} at {key[1]}")
    again = fv.train_test_split(0.25, offline=lake, seed=1, dataframe_type="arrow")
    assert [part.to_pylist() for part in again] == [part.to_pylist() for part in parts]
    assert fv.statistics == fitted
    versions = fv.get_training_datasets()
    assert versions[-1].version == split + 1 and versions[-1].statistics == fitted

    # The version read again, from its snapshots, and from files.
    again = fv.get_train_test_split(split, offline=lake, dataframe_type="arrow")
    assert [part.to_pylist() for part in again] == [part.to_pylist() for part in parts]
    with tempfile.TemporaryDirectory() as directory:
        written, _ = fv.create_train_test_split(0.25, location=directory, offline=lake, seed=1)
        filed = fv.get_train_test_split(written, dataframe_type="arrow")
        assert [part.to_pylist() for part in filed] == [part.to_pylist() for part in parts]
        fv.delete_training_dataset(written)
        assert os.listdir(directory) == []
    # Parts at a time.
    middle = ago(days=1)
    early, late, *_ = fv.train_test_split(
        test_start=middle, offline=lake, dataframe_type="arrow", event_time=True
    )
    assert early.num_rows + late.num_rows == len(plain) and early.num_rows and late.num_rows
    assert max(early["ts"].to_pylist()) < middle <= min(late["ts"].to_pylist())

    # Batch data is read without the labels and transformed like the rows of a split.
    trained = {**train, **test}
    batch = fv.get_batch_data(offline=lake, dataframe_type="arrow")
    assert batch.column_names == MODEL, batch.column_names
    for row in batch.to_pylist():
        key = (row["user_id"], row["ts"])
        wanted = {name: trained[key][name] for name in MODEL}
        same(row, wanted, f"batch row of user {key[0] - FIRST} at {key[1]}")
    assert batch.num_rows == len(trained)
    return fv, plain, trained


def served(db, fv, plain, trained, lake, t):
    """The model view online gives a label the values it was trained with, and so does the
    view loaded from a file."""
    # A profile is read by its key, and the customer row as it is now: left out are the
    # labels that saw no profile, or not the customer row of now.
    keys = [key for key, row in plain.items() if None not in (row["p_updated"], row["c_updated"])]
    assert len(keys) > len(BULK) and (U4, MOMENT) in keys and (U2, ago(days=2)) not in keys
    entries = [
        {"user_id": user, "ts": at, "p_updated": plain[user, at]["p_updated"]} for user, at in keys
    ]
    payments = [{"tx_amount": paid(t, *key)} for key in keys]
    assert None in [given["tx_amount"] for given in payments] and paid(t, U4, MOMENT) == 8

    vectors = fv.get_feature_vectors(entries, request_parameters=payments)
    for key, read in zip(keys, vectors, strict=True):
        wanted = {name: trained[key][name] for name in MODEL}
        what = f"served label of user {key[0] - FIRST} at {key[1]}"
        same(dict(zip(MODEL, read, strict=True)), wanted, what)
    untransformed = fv.get_feature_vectors(entries, request_parameters=payments, transform=False)
    for key, read in zip(keys, untransformed, strict=True):
        wanted = {name: plain[key][name] for name in PLAIN}
        what = f"untransformed served label of user {key[0] - FIRST} at {key[1]}"
        same(dict(zip(PLAIN, read, strict=True)), wanted, what)

    assert fv.get_feature_vector(entries[0], request_parameters=payments[0]) == vectors[0]
    frame = fv.get_feature_vectors(entries, request_parameters=payments, return_type="pandas")
    assert list(frame.columns) == MODEL and frame["p_stale"].tolist() == [
        vector[MODEL.index("p_stale")] for vector in vectors
    ], frame
    # The stages apart give what the read gives, and a passed value replaces the row's.
    raw = fv.get_feature_vectors(entries, transform=False, on_demand_features=False)
    assert fv.compute_on_demand_features(raw, payments) == untransformed
    assert fv.transform(untransformed) == vectors
    passed = fv.get_feature_vector(
        entries[0], {"p_tier": 77, "c_tier": 1}, request_parameters={"tx_amount": 8}
    )
    assert passed[MODEL.index("p_tier")] == 77 and passed[MODEL.index("amount_per_tier")] == 4.0
    # The transactions are not read for a vector.
    raised(TransformationError, lambda: fv.get_feature_vector(entries[0]))

    loaded = reloaded(db, fv)
    assert loaded.statistics == fv.statistics
    names = [function.name for function in loaded.transformation_functions]
    copied = loaded.transformation_functions[names.index("scaled")].udf
    assert copied.function is not scaled.function
    assert loaded.get_feature_vectors(entries, request_parameters=payments) == vectors
    # The loaded view reads the version it is served with again.
    parts = loaded.get_train_test_split(
        fv.get_training_datasets()[1].version, offline=lake, dataframe_type="arrow"
    )
    read = {**by_label(parts[0], parts[2]), **by_label(parts[1], parts[3])}
    assert read == trained, sorted(read)


def pushed(db, lake, t):
    """A filter and a limit are part of the offline statement."""
    tx = t.tx.table

    def food(limit=None):
        costly = (tx.category == "food") & (tx.amount >= Decimal("20.00"))
        query = tx.select(["user_id", "ts", "amount", "category"]).filter(own(tx) & costly)
        if limit is not None:
            query.limit(limit)
        return db.create_feature_view("food", query, 1)

    wanted = [
        row for row in t.tx.rows.values() if row["category"] == "food" and row["amount"] >= 20
    ]
    assert len(wanted) > 5 and t.tx.rows[(U1, CORRECTED)] in wanted
    read = food().get_batch_data(offline=lake, dataframe_type="arrow").to_pylist()
    assert not (why := t.tx.differs(read, wanted)), why

    some = food(limit=5)
    statement = some.get_batch_query(offline=lake)
    assert "WHERE" in statement and statement.endswith("LIMIT 5"), statement
    read = some.get_batch_data(offline=lake, dataframe_type="arrow").to_pylist()
    assert len(read) == len(set(map(t.tx.key, read))) == 5, read
    assert all(row in wanted for row in read), read


def filtered(db, lake, t):
    """A filter on the rows an aggregate folds is applied by both stores."""
    tx, customers = t.tx.table, t.customers.table
    recent = (
        tx.select([])
        .filter((tx.amount >= Decimal("20.00")) & (tx.ts >= CORRECTED))
        .aggregate({"*": ["count"], "amount": ["sum"], "ts": ["max"]})
    )
    query = customers.select(["user_id"]).join(recent, on=["user_id"]).filter(own(customers))
    fv = db.create_feature_view("recent_spend", query, 1)

    def wanted(user_id):
        rows = [
            row
            for row in t.tx.rows.values()
            if row["user_id"] == user_id and row["amount"] >= 20 and row["ts"] >= CORRECTED
        ]
        return {
            "user_id": user_id,
            "count": len(rows),
            "amount_sum": sum(row["amount"] for row in rows) if rows else None,
            "ts_max": max((row["ts"] for row in rows), default=None),
        }

    # The one row of U1 that passes is the row at the bound itself.
    assert wanted(U1)["ts_max"] == CORRECTED and wanted(U1)["count"] == 1
    users = sorted(user for (user,) in t.customers.rows)
    served = fv.get_feature_vectors([{"user_id": user} for user in users])
    table = fv.get_batch_data(offline=lake, dataframe_type="arrow")
    rows = {row["user_id"]: row for row in table.to_pylist()}
    assert sorted(rows) == users, sorted(rows)
    for user, read in zip(users, served):
        same(dict(zip(wanted(user), read)), wanted(user), f"user {user - FIRST} under a filter")
        same(rows[user], wanted(user), f"user {user - FIRST} offline under a filter")


def timing(db, spend, fraud, lake, t):
    def median_ms(call, times):
        taken = []
        for _ in range(times):
            start = time.perf_counter()
            call()
            taken.append((time.perf_counter() - start) * 1000)
        return statistics.median(taken)

    one = median_ms(lambda: spend.get_feature_vector({"user_id": U1}), 50)
    entries = [{"user_id": user} for (user,) in t.customers.rows]
    many = median_ms(lambda: spend.get_feature_vectors(entries), 10)
    print(f"    online: one vector {one:.1f} ms; {len(entries)} vectors {many:.0f} ms", end="")
    print(f", {many / len(entries):.2f} ms a vector")
    reads = {
        f"batch data of {len(t.customers.rows)} customers": lambda: spend.get_batch_data(
            offline=lake, dataframe_type="arrow"
        ),
        f"training data of {len(t.labels.rows)} labels": lambda: fraud.training_data(
            offline=lake, dataframe_type="arrow"
        ),
        "the same with history per label": lambda: history_view(db, t, True).training_data(
            offline=lake, dataframe_type="arrow"
        ),
    }
    for what, call in reads.items():
        print(f"    offline: {what} {median_ms(call, 3) / 1000:.2f} s")


def main():
    sys.stdout.reconfigure(line_buffering=True)
    db = connect()
    db.ping()
    lake = lake_of()
    t = Tables(db)
    spend = spend_view(db, t)
    fraud = fraud_view(db, t)
    loaded = []
    model = []
    sections = [
        ("writes", lambda: write(t)),
        ("online reads", lambda: loaded.append(online(db, spend, t))),
        ("lakeSync", lambda: wait(lake, t)),
        ("offline batch", lambda: batch(spend, loaded[0], lake, t)),
        ("training data", lambda: training(db, fraud, lake, t)),
        ("training data with history", lambda: history(db, lake, t)),
        ("transformed training data", lambda: model.append(transformed(db, lake, t))),
        ("transformed vectors", lambda: served(db, *model[0], lake, t)),
        ("filter and limit", lambda: pushed(db, lake, t)),
        ("filtered aggregate", lambda: filtered(db, lake, t)),
        ("timing", lambda: timing(db, spend, fraud, lake, t)),
    ]
    try:
        for name, section in sections:
            section()
            print(f"ok  {name}")
    finally:
        t.clear()
    lake.close()
    db.close()
    print(f"online and offline reads gave what was written ({len(sections)} sections)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
