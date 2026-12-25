# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""Reads feature vectors through a REST server and compares them with values computed here
from the rows it wrote.

Not part of the unit tests: it needs a running server in MySQL authentication mode, at
least RonDB 26.10.2, and a database with these tables,

    CREATE TABLE accounts (account_id BIGINT NOT NULL PRIMARY KEY, owner_id INT,
        plan VARCHAR(16), balance DECIMAL(12,2), opened DATE) ENGINE=NDB;
    CREATE TABLE limits (account_id BIGINT NOT NULL PRIMARY KEY, daily_limit INT) ENGINE=NDB;
    CREATE TABLE owners (owner_id INT NOT NULL PRIMARY KEY, country VARCHAR(2),
        region_id INT, tier INT, score DOUBLE) ENGINE=NDB;
    CREATE TABLE regions (region_id INT NOT NULL PRIMARY KEY, region_name VARCHAR(32),
        country_id INT) ENGINE=NDB;
    CREATE TABLE countries (country_id INT NOT NULL PRIMARY KEY,
        country_name VARCHAR(32)) ENGINE=NDB;
    CREATE TABLE tx (account_id BIGINT NOT NULL, ts DATETIME(6) NOT NULL,
        amount DECIMAL(10,2), fee INT, tip INT, category VARCHAR(16),
        PRIMARY KEY (account_id, ts)) ENGINE=NDB;
    CREATE TABLE visits (
        visitor VARCHAR(32) CHARACTER SET utf8mb4 COLLATE utf8mb4_bin NOT NULL,
        ts DATETIME(6) NOT NULL, pages INT, PRIMARY KEY (visitor, ts)) ENGINE=NDB;
    CREATE TABLE visits_ci (
        visitor VARCHAR(32) CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_ai_ci NOT NULL,
        ts DATETIME(6) NOT NULL, pages INT, PRIMARY KEY (visitor, ts)) ENGINE=NDB;
    CREATE TABLE visits_exact (
        visitor VARCHAR(32) CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_bin NOT NULL,
        ts DATETIME(6) NOT NULL, pages INT, PRIMARY KEY (visitor, ts)) ENGINE=NDB;

and a MySQL user with SELECT, INSERT and DELETE on them. It writes rows with keys from
910000 on and the visitor `ann` in three spellings, and deletes them when it ends. It is
told where the server is by the environment:

    HOPS_CHECK_HOST, HOPS_CHECK_PORT (4406 if unset), HOPS_CHECK_DATABASE
    HOPS_CHECK_CA_FILE       the certificate authority of the server, if it is a private one
    HOPS_CHECK_VERIFY        0 for a server whose certificate cannot be verified
    HOPS_CHECK_USER, HOPS_CHECK_PASSWORD_FILE
    HOPS_CHECK_BATCH         entities of the timed batch read, 200 if unset

    python tests/integration/serving_check.py
"""

from __future__ import annotations

import datetime as dt
import json
import os
import pathlib
import statistics
import sys
import tempfile
import time
import warnings
from decimal import Decimal

import hops
from hops import errors
from hops.serving import AggregateRead, ChainRead, CollectRead, PointRead

HOST = os.environ["HOPS_CHECK_HOST"]
PORT = int(os.environ.get("HOPS_CHECK_PORT", "4406"))
DATABASE = os.environ["HOPS_CHECK_DATABASE"]
CA_FILE = os.environ.get("HOPS_CHECK_CA_FILE")
VERIFY = os.environ.get("HOPS_CHECK_VERIFY", "1") != "0"
USER = os.environ["HOPS_CHECK_USER"]
PASSWORD = pathlib.Path(os.environ["HOPS_CHECK_PASSWORD_FILE"]).read_text()
BATCH = int(os.environ.get("HOPS_CHECK_BATCH", "200"))

NOW = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
HOUR = dt.timedelta(hours=1)
FIRST = 910000
A1, A2, A3, A4, A5, NOBODY = (FIRST + n for n in range(1, 7))
O1, O2, O3 = FIRST + 11, FIRST + 12, FIRST + 13
R1, R2, R_GONE = FIRST + 21, FIRST + 22, FIRST + 29
C1, C_GONE = FIRST + 31, FIRST + 39
BULK = range(FIRST + 1000, FIRST + 1000 + BATCH)


def ago(**duration):
    return NOW - dt.timedelta(**duration)


ACCOUNTS = [
    {"account_id": A1, "owner_id": O1, "plan": "gold", "balance": Decimal("1250.75")},
    {"account_id": A2, "owner_id": O2, "plan": "free", "balance": Decimal("0.00")},
    {"account_id": A3, "owner_id": O3, "plan": "free", "balance": Decimal("-7.20")},
    {"account_id": A4, "owner_id": None, "plan": "lost", "balance": Decimal("1.00")},
    {"account_id": A5, "owner_id": O1, "plan": "gold", "balance": Decimal("99999.99")},
]
for position, account in enumerate(ACCOUNTS):
    account["opened"] = dt.date(2024, 2, 29) + dt.timedelta(days=400 * position)
LIMITS = [{"account_id": A1, "daily_limit": 500}, {"account_id": A2, "daily_limit": 50}]
OWNERS = [
    {"owner_id": O1, "country": "SE", "region_id": R1, "tier": 3, "score": 0.5},
    {"owner_id": O2, "country": "NO", "region_id": R2, "tier": 1, "score": 2.0},
    {"owner_id": O3, "country": "FI", "region_id": R_GONE, "tier": 2, "score": -1.25},
]
REGIONS = [
    {"region_id": R1, "region_name": "Svealand", "country_id": C1},
    {"region_id": R2, "region_name": "Vestlandet", "country_id": C_GONE},
]
COUNTRIES = [{"country_id": C1, "country_name": "Sweden"}]


def spent(account_id, minutes, amount, fee, tip, category):
    return {
        "account_id": account_id,
        "ts": ago(minutes=minutes),
        "amount": Decimal(amount),
        "fee": fee,
        "tip": tip,
        "category": category,
    }


TX = [
    spent(A1, 5, "30.10", 1, 4, "food"),
    spent(A1, 20, "50.00", 2, 0, "fuel"),
    spent(A1, 40, "-5.25", 9, None, "food"),
    spent(A1, 45, "0.01", 3, None, "tips"),
    spent(A1, 180, "700.00", 3, 2, "rent"),
    spent(A2, 300, "9.99", 1, 1, "food"),
    spent(A3, 1, "4.00", 1, 1, "misc"),
    *(spent(A5, 2 * n + 1, f"{n}.50", n, 10 - n, "many") for n in range(8)),
]
BULK_ACCOUNTS = [
    {"account_id": key, "owner_id": (O1, O2, O3)[key % 3], "plan": "bulk", "balance": Decimal(key)}
    for key in BULK
]
BULK_TX = [spent(key, 3 * n + 2, f"{key % 97}.25", n, 1, "bulk") for key in BULK for n in range(3)]
VISITS = [
    {"visitor": "ann", "ts": ago(minutes=1), "pages": 3},
    {"visitor": "Ann", "ts": ago(minutes=2), "pages": 40},
    {"visitor": "ann", "ts": ago(minutes=3), "pages": 5},
    {"visitor": "ann ", "ts": ago(minutes=4), "pages": 100},
]


def connect():
    with warnings.catch_warnings():
        if not VERIFY:
            warnings.simplefilter("ignore")
        return hops.connect(
            HOST, USER, PASSWORD, DATABASE, port=PORT, ca_file=CA_FILE, verify=VERIFY
        )


def raised(error, call):
    try:
        call()
    except error as caught:
        return caught
    raise AssertionError(f"no {error.__name__} was raised")


def clear(table, column, low, high):
    """Deletes the rows this check wrote before: those whose `column` is in the range."""
    within = {
        "op": "AND",
        "args": [
            {"op": "CMP", "column": column, "cond": "GE", "value": low},
            {"op": "CMP", "column": column, "cond": "LE", "value": high},
        ],
    }
    while stored := table.scan(list(table.primary_key), filters=within, limit=1000):
        table.delete(stored)


def clear_visitors(table):
    """Deletes the rows of the visitor this check writes, however it is spelled."""
    stored = table.scan(list(table.primary_key), limit=1000)
    written = [row for row in stored if row["visitor"].strip().lower() == "ann"]
    if written:
        table.delete(written)


class Tables:
    def __init__(self, db):
        self.accounts = db.table("accounts")
        self.limits = db.table("limits")
        self.owners = db.table("owners")
        self.regions = db.table("regions")
        self.countries = db.table("countries")
        self.tx = db.table("tx", event_time="ts")
        self.visits = db.table("visits", event_time="ts")
        self.visits_ci = db.table("visits_ci", event_time="ts")
        self.visits_exact = db.table("visits_exact", event_time="ts")

    def clear(self):
        last = FIRST + 99999
        clear(self.accounts, "account_id", FIRST, last)
        clear(self.limits, "account_id", FIRST, last)
        clear(self.owners, "owner_id", FIRST, last)
        clear(self.regions, "region_id", FIRST, last)
        clear(self.countries, "country_id", FIRST, last)
        clear(self.tx, "account_id", FIRST, last)
        for visits in (self.visits, self.visits_ci, self.visits_exact):
            clear_visitors(visits)

    def write(self):
        self.accounts.insert(ACCOUNTS + BULK_ACCOUNTS)
        self.limits.insert(LIMITS)
        self.owners.insert(OWNERS)
        self.regions.insert(REGIONS)
        self.countries.insert(COUNTRIES)
        self.tx.insert(TX + BULK_TX)
        for visits in (self.visits, self.visits_ci, self.visits_exact):
            visits.insert(VISITS)


AGGREGATES = {
    "*": ["count"],
    "amount": ["sum", "avg", "min", "max"],
    "fee": ["sum", "avg"],
    "fee,tip": ["greatest", "least"],
    "ts": ["max"],
}


def view_of(db, t):
    """A root table, a table joined on the root's key, a table joined on another column of
    the root with two tables under it, an aggregate with a filter and a window, and a
    collect."""
    under_owners = t.regions.select(["region_name"]).join(
        t.countries.select(["country_name"]), on=["country_id"]
    )
    query = (
        t.accounts.select(["account_id", "plan", "balance", "opened"])
        .join(t.limits.select(["daily_limit"]), on=["account_id"])
        .join(
            t.owners.select(["country", "tier", "score"]).join(under_owners, on=["region_id"]),
            on=["owner_id"],
            prefix="o_",
        )
        .join(
            t.tx.select([]).filter(t.tx.amount > 0).aggregate(AGGREGATES, window=HOUR),
            on=["account_id"],
            prefix="h_",
        )
        .join(t.tx.select(["amount", "category"]).collect(3), on=["account_id"], prefix="last_")
    )
    return db.create_feature_view("accounts", 1, query, inference_helper_columns=["opened"])


def expected(account_id, accounts=ACCOUNTS, transactions=TX):
    """The feature vector of an account, from the rows written."""
    account = next((row for row in accounts if row["account_id"] == account_id), None)
    limit = next((row for row in LIMITS if row["account_id"] == account_id), {})
    owner = next((row for row in OWNERS if account and row["owner_id"] == account["owner_id"]), {})
    region = next((row for row in REGIONS if row["region_id"] == owner.get("region_id")), {})
    country = next((r for r in COUNTRIES if r["country_id"] == region.get("country_id")), {})
    history = sorted(
        (row for row in transactions if row["account_id"] == account_id),
        key=lambda row: row["ts"],
        reverse=True,
    )
    recent = [row for row in history if row["amount"] > 0 and row["ts"] >= NOW - HOUR]
    amounts = [row["amount"] for row in recent]
    fees = [row["fee"] for row in recent]
    pairs = [(row["fee"], row["tip"]) for row in recent if row["tip"] is not None]
    return {
        "account_id": account_id,
        "plan": account and account["plan"],
        "balance": account and account["balance"],
        "daily_limit": limit.get("daily_limit"),
        "o_country": owner.get("country"),
        "o_tier": owner.get("tier"),
        "o_score": owner.get("score"),
        "region_name": region.get("region_name"),
        "country_name": country.get("country_name"),
        "h_count": len(recent),
        "h_amount_sum": sum(amounts) if recent else None,
        "h_amount_avg": sum(amounts) / len(amounts) if recent else None,
        "h_amount_min": min(amounts, default=None),
        "h_amount_max": max(amounts, default=None),
        "h_fee_sum": sum(fees) if recent else None,
        "h_fee_avg": sum(fees) / len(fees) if recent else None,
        "h_fee_tip_greatest": max((max(pair) for pair in pairs), default=None),
        "h_fee_tip_least": max((min(pair) for pair in pairs), default=None),
        "h_ts_max": max((row["ts"] for row in recent), default=None),
        "last_tx_collect": [
            {"ts": row["ts"], "amount": row["amount"], "category": row["category"]}
            for row in history[:3]
        ],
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


def plan(fv):
    reads = fv._vector_plan().reads
    kinds = [type(read) for read in reads]
    assert kinds == [PointRead, PointRead, PointRead, ChainRead, AggregateRead, CollectRead], kinds
    root, _, owners, chain, aggregate, _ = reads
    assert root.follow == ("owner_id",) and owners.keys[0].follow == "owner_id"
    assert len(chain.single) == 2 and len(chain.grouped) == 2
    assert aggregate.grouped is not None
    names = [feature.name for feature in fv.vector_features]
    assert names == [name for name in expected(A1) if name != "opened"], names


def single(fv):
    for account_id in (A1, A2, A3, A4, A5):
        wanted = expected(account_id)
        read = dict(
            zip(wanted, fv.get_feature_vector({"account_id": account_id}, allow_missing=True))
        )
        same(read, wanted, f"account {account_id - FIRST}")
    # The whole vector exists only where every table has a row.
    complete = fv.get_feature_vector({"account_id": A1})
    same(dict(zip(expected(A1), complete)), expected(A1), "the complete vector")
    for incomplete in (A2, A3, A4):
        raised(
            errors.MissingFeaturesError,
            lambda key=incomplete: fv.get_feature_vector({"account_id": key}),
        )
    # The key of the joined table can be given: another owner's row is then read.
    other = dict(
        zip(
            expected(A1),
            fv.get_feature_vector({"account_id": A1, "o_owner_id": O2}, allow_missing=True),
        )
    )
    assert (other["o_country"], other["region_name"], other["country_name"]) == (
        "NO",
        "Vestlandet",
        None,
    )
    assert other["plan"] == "gold" and other["h_count"] == 3
    as_text = fv.get_feature_vector({"account_id": str(A1)})
    assert as_text == complete


def batch(fv):
    keys = [A3, A1, NOBODY, A5, A2, A1, A4]
    entries = [{"account_id": key} for key in keys]
    vectors = fv.get_feature_vectors(entries, allow_missing=True)
    assert len(vectors) == len(keys)
    for key, vector in zip(keys, vectors):
        same(dict(zip(expected(key), vector)), expected(key), f"account {key - FIRST} of a batch")
    missing = raised(errors.MissingFeaturesError, lambda: fv.get_feature_vectors(entries))
    assert "entry at 0" in str(missing), missing

    frame = fv.get_feature_vectors(entries, return_type="pandas", allow_missing=True)
    assert frame["h_count"].tolist() == [expected(key)["h_count"] for key in keys]
    assert frame["h_amount_sum"].iloc[1] == expected(A1)["h_amount_sum"]
    polars = fv.get_feature_vectors(entries, return_type="polars", allow_missing=True)
    assert polars["o_country"].to_list() == [expected(key)["o_country"] for key in keys]
    assert polars["last_tx_collect"].to_list()[1] == expected(A1)["last_tx_collect"]
    array = fv.get_feature_vectors(entries, return_type="numpy", allow_missing=True)
    assert array.shape == (len(keys), len(expected(A1)))


def helpers(fv):
    assert fv.get_inference_helper({"account_id": A1}, return_type="dict") == {
        "opened": ACCOUNTS[0]["opened"]
    }
    found = fv.get_inference_helpers(
        [{"account_id": A2}, {"account_id": NOBODY}], return_type="dict"
    )
    assert found == [{"opened": ACCOUNTS[1]["opened"]}, {"opened": None}], found


def scans(db, t, fv):
    newest = expected(A5)["last_tx_collect"]
    rows = fv.scan_vectors({"account_id": A5}, return_type="list")
    assert rows == [{"account_id": A5, **row} for row in newest], rows
    assert fv.scan_vectors({"account_id": A5}, limit=1, return_type="list") == rows[:1]
    assert fv.scan_vectors({"account_id": A5})["amount"].tolist() == [
        row["amount"] for row in newest
    ]
    assert fv.scan_vectors({"account_id": NOBODY}, return_type="list") == []

    history = hops.FeatureView("history", 1, t.tx.select(["ts", "amount", "fee"]), connection=db)
    stored = sorted((row for row in TX if row["account_id"] == A5), key=lambda row: row["ts"])
    wanted = [{name: row[name] for name in ("ts", "amount", "fee")} for row in stored[::-1]]
    assert history.scan_vectors({"account_id": A5}, limit=5, return_type="list") == wanted[:5]
    assert len(history.scan_vectors({"account_id": A5}, limit=100)) == len(wanted)
    raised(ValueError, lambda: history.scan_vectors({"account_id": A5}))
    one = history.get_feature_vector({"account_id": A5, "ts": stored[0]["ts"]})
    assert one == [stored[0]["ts"], stored[0]["amount"], stored[0]["fee"]], one


def string_keys(db, t):
    """A string key is grouped in one statement only under a collation that tells every
    key apart: `utf8mb4_0900_bin`. Under `utf8mb4_bin` the server takes `ann` and `ann `
    for one visitor, under `utf8mb4_0900_ai_ci` `ann` and `Ann`; such keys are read
    entity by entity, and each gets what the server counts for it."""
    entries = [{"visitor": name} for name in ("ann", "Ann", "ann ", "bob")]
    wanted = {
        "visits": (False, [[3, 108], [1, 40], [3, 108], [0, None]]),
        "visits_ci": (False, [[3, 48], [3, 48], [1, 100], [0, None]]),
        "visits_exact": (True, [[2, 8], [1, 40], [1, 100], [0, None]]),
    }
    for table in (t.visits, t.visits_ci, t.visits_exact):
        query = table.select([]).aggregate({"*": ["count"], "pages": ["sum"]})
        fv = db.create_feature_view(table.name, 1, query)
        [aggregate] = fv._vector_plan().reads
        found = (aggregate.grouped is not None, fv.get_feature_vectors(entries))
        assert found == wanted[table.name], (table.name, found)
        alone = [fv.get_feature_vector(entry) for entry in entries]
        assert alone == wanted[table.name][1], (table.name, alone)


def filters(db, t):
    recent = (
        t.tx.select([])
        .filter(t.tx["ts"] >= ago(minutes=30))
        .filter(t.tx.fee <= 2)
        .aggregate({"*": ["count"], "amount": ["max"]})
    )
    fv = hops.FeatureView("recent", 1, recent, connection=db)
    assert fv.get_feature_vector({"account_id": A1}) == [2, Decimal("50.00")]
    assert fv.get_feature_vectors([{"account_id": A1}, {"account_id": A2}]) == [
        [2, Decimal("50.00")],
        [0, None],
    ]

    # What no statement can apply is refused when the view is made, unless it is made for
    # offline reads.
    by_text = t.tx.select([]).filter(t.tx.category == "food").aggregate({"*": ["count"]})
    raised(errors.StringFilterOnlineError, lambda: db.create_feature_view("food", 1, by_text))
    offline_only = db.create_feature_view("food", 1, by_text, online=False)
    raised(
        errors.StringFilterOnlineError,
        lambda: offline_only.get_feature_vector({"account_id": A1}),
    )
    either = t.tx.select([]).filter((t.tx.fee > 1) | (t.tx.tip > 1)).aggregate({"*": ["count"]})
    refused = raised(errors.UnservableError, lambda: db.create_feature_view("or", 1, either))
    assert refused.code == "COLLECT_UNSUPPORTED_ONLINE_FILTER"


def saved_view(db, fv):
    """The view saved to a file and loaded, as a serving program gets it."""
    wanted = expected(A1)
    with tempfile.TemporaryDirectory() as directory:
        path = pathlib.Path(directory) / "accounts.json"
        fv.save(path)
        with warnings.catch_warnings():
            # Every table is compared with the server's: a warning says one was not.
            warnings.simplefilter("error")
            loaded = db.load_feature_view(path)
        assert loaded.to_dict() == fv.to_dict()
        assert loaded.connection is db
        same(
            dict(zip(wanted, loaded.get_feature_vector({"account_id": A1}))),
            wanted,
            "the loaded view",
        )
        assert loaded.get_inference_helper({"account_id": A1}, return_type="dict") == {
            "opened": ACCOUNTS[0]["opened"]
        }

        # A file that says another type of a column than the server is refused.
        document = fv.to_dict()
        columns = document["query"]["table"]["schema"]["columns"]
        next(c for c in columns if c["name"] == "plan")["type"] = {"kind": "integer", "bits": 32}
        path.write_text(json.dumps(document))
        refused = raised(errors.FeatureViewError, lambda: db.load_feature_view(path))
        assert "accounts" in str(refused) and "column 'plan'" in str(refused), refused


def timeouts(fv):
    wanted = expected(A1)
    in_time = fv.get_feature_vector({"account_id": A1}, timeout=1.0)
    same(dict(zip(wanted, in_time)), wanted, "a read with a timeout")
    entries = [{"account_id": key} for key in (A1, A2, A5)]
    assert len(fv.get_feature_vectors(entries, allow_missing=True, timeout=1.0)) == 3
    assert fv.get_inference_helper({"account_id": A1}, return_type="dict", timeout=1.0)
    assert len(fv.scan_vectors({"account_id": A5}, limit=2, timeout=1.0)) == 2
    # No request is answered in a fifth of a millisecond.
    late = raised(
        hops.UnavailableError, lambda: fv.get_feature_vector({"account_id": A1}, timeout=0.0002)
    )
    assert "did not finish within its timeout" in late.message, late
    assert fv.get_feature_vector({"account_id": A1}, timeout=1.0) == in_time


def timing(fv):
    """How long reads take. One vector of this view is six requests in two rounds; a batch
    reads the collect entity by entity."""

    def median_ms(call, times):
        taken = []
        for _ in range(times):
            start = time.perf_counter()
            call()
            taken.append((time.perf_counter() - start) * 1000)
        return statistics.median(taken)

    one = median_ms(lambda: fv.get_feature_vector({"account_id": A1}), 50)
    entries = [{"account_id": key} for key in BULK]
    vectors = fv.get_feature_vectors(entries, allow_missing=True)
    for key in (BULK[0], BULK[-1]):
        wanted = expected(key, BULK_ACCOUNTS, BULK_TX)
        same(
            dict(zip(wanted, vectors[key - BULK[0]])), wanted, f"account {key - FIRST} of the bulk"
        )
    many = median_ms(lambda: fv.get_feature_vectors(entries, allow_missing=True), 5)
    print(f"    one vector: {one:.1f} ms; {len(entries)} vectors: {many:.0f} ms", end="")
    print(f", {many / len(entries):.2f} ms a vector")


def main():
    db = connect()
    db.ping()
    t = Tables(db)
    t.clear()
    t.write()
    fv = view_of(db, t)
    sections = [
        ("plan", lambda: plan(fv)),
        ("single reads", lambda: single(fv)),
        ("batch reads", lambda: batch(fv)),
        ("inference helpers", lambda: helpers(fv)),
        ("scans", lambda: scans(db, t, fv)),
        ("string keys", lambda: string_keys(db, t)),
        ("filters", lambda: filters(db, t)),
        ("saved view", lambda: saved_view(db, fv)),
        ("timeouts", lambda: timeouts(fv)),
        ("timing", lambda: timing(fv)),
    ]
    try:
        for name, section in sections:
            section()
            print(f"ok  {name}")
    finally:
        t.clear()
    db.close()
    print(f"every read gave what was written ({len(sections)} sections)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
