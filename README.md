# hops

`hops` is a Python library that reads and writes the tables of a RonDB cluster through RonDB's REST server, with a core written in Rust.
On top of the tables it has the feature view of Hopsworks: a view over several tables that is read online from RonDB and offline from the Iceberg copies of the tables, with joins as of an event time, aggregations computed by the store, and transformation functions written in Python.

It needs:

- **RonDB 26.10.2 or later**, with its REST server reachable over TLS and a MySQL user of the cluster to log in as. Table definitions are read with the server's schema call; against a server without it, declare them in code.
- **For offline reads**, the Iceberg tables that lakeSync writes from the RonDB tables, the Iceberg REST catalog that holds them, and the `duckdb` extra.
- **Python 3.10 or later.**

No Hopsworks installation takes part: the library generates the statements itself, RonSQL for RonDB and SQL for DuckDB and Spark.

## Upgrading from hops 4 and earlier

`hops` 5.5.0 is a different library under the same name.
The `hops` of every version before it is hops-util-py, an earlier client library for Hopsworks with the modules `hops.hdfs`, `hops.experiment`, `hops.kafka` and others. None of it is part of 5.5.0.

A program that needs the old library pins it. Its last release on PyPI is 3.8.0.0.

```bash
pip install "hops<5"
```

`hops` installs no command line program.
The `hops` command belongs to the `hopsworks` package and is untouched when both are installed.

## Install

```bash
pip install hops
```

The only required dependency is `pyarrow`. The extras add what the optional return types and the offline reads use:

| Extra | Installs | For |
|---|---|---|
| `pandas` | pandas | `return_type="pandas"`, transformation functions in pandas mode |
| `polars` | polars | `return_type="polars"`, `dataframe_type="polars"` |
| `duckdb` | duckdb | offline reads: `get_batch_data`, `training_data`, the splits |

```bash
pip install "hops[pandas,duckdb]"
```

There is a wheel for CPython 3.10 and later on Linux x86_64 with glibc 2.28 or later.
On any other platform pip builds from the source distribution, which needs a Rust toolchain (1.88 or later), a C compiler and cmake.

## Connecting

```python
import os

import hops

conn = hops.connect(
    "rdrs.example.com",
    user="app",
    password=os.environ["RONDB_PASSWORD"],
    database="shop",
)
```

`hops.connect(host, user=None, password=None, database=None, *, port=4406, ca_file=None, verify=True, timeout=30.0, batch_size=256, pool_size=32, max_request_bytes=1048576, registry=None, offline=None)` returns a `Connection`: a pool of connections to one REST server under one login, safe to share between threads.
Nothing is sent until the first operation: `conn.ping()` checks the address, and any table operation checks the login.
`conn.close()` closes it, as does leaving a `with` block.
A process started with `fork` gets connections of its own: those of its parent are not used in the child.

- `database` is where a table given by name alone is looked for.
- `timeout`, in seconds, bounds each request from connecting to the last byte of its reply.
- `batch_size` is the most rows one request carries. A call with more rows is sent as several requests.
- `pool_size` is how many idle connections are kept open, 8 at least. A connection is opened when a request needs one, so the default costs nothing in a program with one thread. Give the number of threads that share the connection plus 7 if that is more: a request beyond the pool opens a connection of its own, with its TLS handshake, and closes it again. 16 threads with a pool of 8 and replies that take 2 ms opened 80 connections per second; with a pool of 32 they opened 16 in all.
- `max_request_bytes` is the largest request the server takes, its `REST.MaxHttpReqSize`. A row that needs more raises `ValueError` before it is sent.
- `host` is a name or an address. The port goes in `port`.
- `registry` is a directory that keeps feature views: see [Keeping views](#keeping-views).
- `offline` says where the offline copies of the tables are: see [Offline](#offline).

**TLS.** The connection is always TLS, and the login travels with every request as HTTP Basic.
The server's certificate is verified against the Mozilla root certificates built into the library, or against the certificate authorities in `ca_file`, a PEM file, for a private authority:

```python server
conn = hops.connect(
    "rdrs.example.com", "app", password, "shop", ca_file="/etc/rondb/ca.pem"
)
conn.ping()
```

A self-signed certificate can be its own authority in `ca_file`, but only if it is not marked as a CA.
`openssl req -x509` marks its certificates as a CA by default, and such a certificate is refused when a server presents it as its own.
Make it with `basicConstraints` set to `CA:FALSE`:

```bash
openssl req -x509 -newkey rsa:2048 -nodes -days 365 -subj /CN=rdrs.example.com \
    -addext subjectAltName=DNS:rdrs.example.com -addext basicConstraints=critical,CA:FALSE \
    -keyout server.key -out server.crt
```

`verify=False` turns the verification off, with a warning: the login can then go to another server.
The library follows no redirect and uses no proxy from the environment.

**The MySQL user.** `user` and `password` are those of a MySQL user of the cluster, and what the connection may read and write is what that user's grants allow, per column:

| Operation | Needs |
|---|---|
| `get`, `get_many` | SELECT on the key columns and the columns read, which is every column when whole rows are read |
| `scan` | SELECT on the columns returned and on the filter and index columns |
| `conn.table(name)` without a schema | SELECT on every column of the table |
| `insert`, `append` | INSERT on the key columns and the columns written |
| `upsert` | INSERT on the key columns and the columns written, UPDATE on the columns written |
| `update` | UPDATE on the columns written, SELECT on the key columns |
| `delete` | DELETE on the table, SELECT on the key columns |
| `conn.query`, and the statements of an online read | SELECT on the columns the statement names |

A request without the privilege raises `hops.AuthError`, as does a wrong password.
The server does not say which, and does not say whether a table exists.
Without `user` and `password` no login is sent, which only a server without authentication accepts.

## Tables

### Getting a table

`conn.table(name)` reads the table's definition from the server: columns, types, the primary key in order, the indexes, and the time-to-live and ring buffer properties.

```python server
transactions = conn.table("transactions", event_time="ts")
transactions.primary_key          # ('customer_id', 'ts')
transactions.schema.column_names  # ('customer_id', 'ts', 'amount', 'category')
```

With `schema`, nothing is asked of the server. The schema is given as a mapping of column names to MySQL types, in table order, with `primary_key`.
A declaration may name only the columns that are used, and a user without SELECT on every column has to declare.

```python
CUSTOMERS = {
    "customer_id": "bigint",
    "country": "varchar(2)",
    "tier": "int",
    "updated": "datetime(6)",
}
customers = conn.table("customers", schema=CUSTOMERS, primary_key=["customer_id"])
transactions = conn.table(
    "transactions",
    schema={
        "customer_id": "bigint",
        "ts": "datetime(6)",
        "amount": "decimal(10,2)",
        "category": "varchar(20)",
    },
    primary_key=["customer_id", "ts"],
    event_time="ts",
)
chargebacks = conn.table(
    "chargebacks",
    schema={
        "customer_id": "bigint",
        "ts": "datetime(6)",
        "amount": "decimal(10,2)",
        "is_fraud": "boolean",
    },
    primary_key=["customer_id", "ts"],
    event_time="ts",
)
```

`name` is `table`, looked for in `database=` or else in the connection's database, or `database.table`.
`hops.Table.declare(database, name, columns, primary_key, ...)` makes the same object without a connection, for building queries and reading offline, and also takes `not_null`, `indexes`, `ttl_seconds`, `ttl_column` and `ring`.

**Event time.** `event_time` names the column that says when a row's values became true.
RonDB does not record it, so it is given whenever the table object is made.
It decides which joins are point-in-time (see [Queries](#queries)), and it is the order of `collect` and the window of `aggregate`.
An event time column is a DATETIME, TIMESTAMP or DATE, or else a number of milliseconds since the epoch, as in Hopsworks: `start_time`, `end_time` and the time splits of training data compare a number column with milliseconds, so a column of seconds is bounded wrongly.
The same table can be used with and without one:

```python
customers_then = conn.table(
    "customers", schema=CUSTOMERS, primary_key=["customer_id"], event_time="updated"
)
```

### Rows

Rows are given as a dict, a list of dicts, a pandas or polars DataFrame, or a pyarrow Table or RecordBatch.
Each write returns the number of rows sent.

```python server
from datetime import datetime
from decimal import Decimal

import pandas as pd

row = {"customer_id": 7, "ts": datetime(2026, 3, 1, 12), "amount": Decimal("12.50")}
transactions.insert(row)                               # ConflictError if the row exists
transactions.upsert([{**row, "category": "food"}])     # insert, or overwrite the given columns
transactions.update({**row, "amount": Decimal("13.00")})  # NotFoundError if it does not exist

key = {"customer_id": 7, "ts": datetime(2026, 3, 1, 12)}
transactions.get(key)                  # the row as a dict, or None
transactions.get(key, ["amount"])      # {'amount': Decimal('13.00')}
transactions.get_many([key, {**key, "customer_id": 8}], ["amount"])   # [{...}, None]
transactions.get_many(pd.DataFrame([key]), return_type="pandas")      # a key without a row is a row of nulls
transactions.delete(key)               # NotFoundError if it does not exist
```

| Method | Does |
|---|---|
| `insert(rows)` | Inserts rows. A row holds every primary key column and at least one other. |
| `upsert(rows)` | Inserts rows, overwriting the given columns of rows that exist. |
| `update(rows)` | Sets the given columns of existing rows. |
| `delete(keys)` | Deletes the rows with the given primary keys. Other columns in `keys` are ignored. |
| `get(key, columns=None)` | Reads one row by its primary key. |
| `get_many(keys, columns=None, *, return_type="rows")` | Reads rows by their primary keys, one entry per key in order, in one request per `batch_size` keys. |
| `scan(columns=None, *, limit=1000, filters=None, index=None, return_type="rows", timeout=None)` | Reads up to `limit` rows. |
| `append(rows)` | Appends to a ring buffer table. |

`columns` limits what is read and names no key column.
`return_type` is `"rows"` for dicts, or `"arrow"`, `"pandas"` or `"polars"`.

`scan` returns at most `limit` rows and does not say whether there are more.
`filters` and `index` are the scan filter and index range objects of the REST server, passed on as they are:

```python server
since = {"op": "CMP", "column": "ts", "cond": "GE", "value": datetime(2026, 3, 1)}
transactions.scan(["customer_id", "ts", "amount"], filters=since, limit=100)

newest_first = {
    "name": "PRIMARY",
    "key_columns": ["customer_id", "ts"],
    "order": "desc",
    "ranges": [
        {"lower": {"values": [7], "inclusive": True}, "upper": {"values": [7], "inclusive": True}}
    ],
}
transactions.scan(index=newest_first, limit=10, return_type="pandas")
```

**Many rows.** A call with more than `batch_size` rows is sent as several requests, each also closed at about 512 KiB.
Every row is converted before the first request, so a row that cannot be sent raises `ValueError` while nothing has been written.
A request is one transaction only if the server is set up that way (`REST.UseSingleTransaction`).
Otherwise each row is written on its own: when one fails, the other rows of its request are written, and the later requests are not sent.

### Ring buffer tables

A ring buffer table keeps at most a fixed number of rows per key and overwrites the oldest.
`append` writes each row into the next slot of its ring.
A row holds the ring's key, which is the primary key without the slot column, and the columns to store.

```python
views = hops.Table.declare(
    "shop",
    "recent_views",
    {"customer_id": "bigint", "slot": "int", "meta": "varbinary(64)", "product": "varchar(40)"},
    ["customer_id", "slot"],
    ring=hops.Ring(max_rows=20, slot_column="slot", meta_column="meta"),
    connection=conn,
)
```

```python server
views.append([{"customer_id": 7, "product": "kettle"}, {"customer_id": 7, "product": "mug"}])
views.get({"customer_id": 7, "slot": 1}, ["product"])
```

A table from `conn.table(name)` knows its ring from the server.
Each appended row is its own transaction, in the order given, and an append is not idempotent.
On a ring with a time-to-live a row holds every other column.

### RonSQL

`conn.query(sql, database=None, *, arrow=False, types=None, timeout=None)` runs a RonSQL statement, a SELECT with aggregates, and returns its rows as a list of dicts, or with `arrow=True` as a pyarrow Table.

```python server
conn.query(
    "SELECT category, COUNT(*) AS n, SUM(amount) AS total FROM transactions "
    "WHERE customer_id = 7 GROUP BY category",
    types={"total": "decimal(20,2)"},
)
```

A RonSQL result names no types.
A column is read by its JSON: an integer as `int`, a number with a fraction as `float`, text as `str`.
`types` maps result columns to MySQL types for the values that need one to be read exactly: a decimal as `Decimal`, a date as `date`, a binary as `bytes`.

### Types

What a column of each RonDB type is read as, and what a write to it takes:

| RonDB type | Python value in a row | Arrow type | A write takes |
|---|---|---|---|
| TINYINT, SMALLINT, MEDIUMINT, INT, BIGINT | `int` | `int8`, `int16`, `int32`, `int32`, `int64`; `uint8` to `uint64` when unsigned | `int`; a float that is a whole number; a bool |
| YEAR | `int` | `uint16` | `int` |
| FLOAT | `float` | `float32` | any number |
| DOUBLE | `float` | `float64` | any number |
| DECIMAL(p,s) | `decimal.Decimal`, with every digit of its scale | `decimal128(p, s)`, `decimal256(p, s)` above 38 digits | `Decimal`, `int`, `float`, or text |
| CHAR, VARCHAR, TEXT | `str` | `string` | `str` |
| BINARY, VARBINARY, BLOB | `bytes` | `binary` | `bytes`, `bytearray` |
| DATE | `datetime.date` | `date32` | `date`, or text as `YYYY-MM-DD` |
| DATETIME | `datetime` without a zone | `timestamp[us]` | `datetime`, `date`, or text |
| TIMESTAMP | `datetime` in UTC | `timestamp[us, tz=UTC]` | `datetime`, `date`, or text |
| TIME | `str`, as `HH:MM:SS[.ffffff]` | `string` | `datetime.time`, or text |
| BIT | `bytes` | `binary` | nothing: the REST server has no write for it |
| `boolean` in a declared schema | `bool` | `bool` | `bool`, or an integer |

- A value outside its column's range raises `ValueError` before anything is sent: an integer too large, a float with a fraction for an integer column, NaN or infinity.
- A `datetime` with a zone is written as its UTC time, to a DATETIME column too. One without a zone is taken as UTC by a TIMESTAMP column. Nanoseconds are cut to microseconds, and RonDB keeps the fractional digits the column declares: the server cuts the rest off, where MySQL rounds.
- A date and time given as text is `YYYY-MM-DD`, optionally followed by a space or `T` and `HH:MM[:SS[.ffffff]]`, optionally followed by `Z` or an offset such as `+02:00`. It is stored as the UTC time it names. Other spellings raise `ValueError`.
- A DECIMAL is sent with exactly the digits of its column. A value with more decimals than the column's scale, unless they are zeros, or with more digits before the point than the column has room for, raises `ValueError`.
- A FLOAT read by key comes back with six significant digits, as MySQL prints it; a scan returns the stored value. Use DOUBLE where the digits matter.
- MySQL stores a boolean as TINYINT(1), which the server reports as an integer. Declaring the column as `boolean` in `schema` reads it as `bool`. The offline copy of the table holds the integer, and an offline read of a feature view gives `bool` for the declared column as well.
- Dates and times are those of the years 1 to 9999. A TIMESTAMP column holds those from 1970-01-01 00:00:01 to 2038-01-19 03:14:07 UTC, a YEAR column 1901 to 2155, and a TIME column -838:59:59 to 838:59:59, given as text as `[-]HH:MM[:SS[.ffffff]]`. Other values raise `ValueError`.
- The values of dict rows are converted by the type of their column. A DataFrame or an Arrow table keeps its own types, and a column that cannot take them raises `ValueError`: an integer column takes the whole-number floats that pandas makes of integers with gaps, a string column takes no numbers.
- Text is sent as UTF-8. A string column in another character set takes ASCII text only, and one in `ucs2`, `utf16`, `utf16le` or `utf32` cannot be written. Reads convert from every character set.
- A pandas DataFrame that a read returns has its integer columns in pandas' nullable types, such as `Int64`, so that a key without a row does not turn integers into floats.
- A column of any other type is read as text when the server sends text, and cannot be written.

### None and NULL

The REST server cannot write NULL.
A column that a row does not hold is not written: a new row gets the column's default, a stored row keeps its value. A row appended to a ring is a new row, also in a slot that held another.

- `insert` and `append` leave a `None` or a null out of its row, so the column gets its default.
- `update` and `upsert` raise `ValueError` for a `None` or a null, because the stored row would keep a value where NULL was asked for. To keep what is stored, leave the column out of the row.
- A key column holds no null.

No call of the library sets a stored column to NULL.

### Errors

Requests raise the classes below, all subclasses of `hops.RonDBError`, which carries the HTTP `status` (0 when there was none) and the `message`.

| Class | Raised when |
|---|---|
| `hops.AuthError` | The login was refused, or the user lacks a privilege the request needs (401). |
| `hops.ConflictError` | A row to insert exists already (409). |
| `hops.NotFoundError` | A row to update or delete does not exist, or a table or a column does not (404). |
| `hops.UnavailableError` | The server cannot be reached or cannot serve the request now, a read got no answer in time, or too many logins failed (429, 503, 504). Trying again later is safe. |
| `hops.UnknownOutcomeError` | A write was sent and no answer came back, its answer cannot be read, or the answer is a 502 or 504 of a gateway in front of the server. |
| `hops.RonDBError` | Any other failure the server reports, and a server certificate that is not accepted. |

For rows that were missing in an `update` or a `delete` of several rows, the error's `failed` lists `(position, status)` of each such row, counted from the first row of the call.
A row that exists fails its `insert` request as a whole, with an empty `failed`.
A read that cannot connect is tried three times, a write once. A certificate that is not accepted is not tried again.

**`UnknownOutcomeError`** means the write may or may not have been applied.
The library never sends it again.
Of a call with many rows, the requests before the one that failed were applied and those after it were not sent.
A call that met a 429, 503 or 504 after rows of it were written, or may have been, raises a plain `RonDBError` with that status in place of an `UnavailableError`, since trying the whole call again is not safe. That is so when a later request of the call is turned away or cannot be sent, when some rows of a request are written and others are not (`failed` lists those), and when the server turns away a request of several rows as a whole, which it may do at any of its rows.
What to do depends on the write:

- An `upsert` or an `update` can be sent again as it is: it writes the same values.
- An `insert` sent again raises `ConflictError` if the first one was applied, and a `delete` raises `NotFoundError`. Read the rows to find out which.
- An `append` sent again adds the rows a second time. Read the ring before appending again.

Anything given wrongly, before a request is made, raises `ValueError` or `TypeError`.
So does a row whose request would be larger than 1 MiB, the server's default `MaxHttpReqSize`.

A call interrupted by a signal raises what the handler raised, so Ctrl-C stays `KeyboardInterrupt`. A write under way at that moment may or may not have been applied.

## Queries

A query is a description of features selected from tables. Nothing is sent or read until a feature view made from it is read.
The methods change the query and return it, so calls chain.

### Select, filter, limit

```python
big = (
    transactions.select(["customer_id", "ts", "amount"])
    .filter((transactions.amount > 100) & transactions.category.isin(["food", "fuel"]))
    .limit(10)
)
print(hops.FeatureView("big_spends", big).get_batch_query())
```

```text output
SELECT "fg0"."customer_id" AS "customer_id", "fg0"."ts" AS "ts", "fg0"."amount" AS "amount"
FROM "shop"."transactions" AS "fg0"
WHERE "fg0"."amount" > 100 AND "fg0"."category" IN ('food', 'fuel')
LIMIT 10
```

- `table.select(features)` selects columns by name. `select_all()`, `select_except(features)` and `select_features()` (every column that is neither a key nor the event time) select by rule.
- A column is `table.amount`, `table["amount"]` or `table.get_feature("amount")`. The attribute form works for a name that is not an attribute of the table: a column called `name` is `table["name"]`.
- Comparing a feature gives a filter: `==`, `!=`, `<`, `<=`, `>`, `>=`, `isin(values)` and `like(pattern)`. `feature == None` is IS NULL. Filters combine with `&` and `|`, in parentheses (Python's `and`, `or`, `not` and a chained comparison such as `1 < f < 3` raise `TypeError`), and a second `filter` call adds to the first.
- A filter value is checked against the type of its column when the query is resolved, and printed from the checked value.
- `limit(n)` belongs to the outermost query and is part of the offline statement.

A query that cannot be turned into statements raises a subclass of `hops.errors.QueryError`, a `ValueError`: some when the query is built, the rest when a feature view is made from it and it is resolved against the schemas.

### Join

```python
with_customer = transactions.select(["customer_id", "ts", "amount"]).join(
    customers.select(["country", "tier"]), on=["customer_id"], join_type="inner", prefix="c_"
)
view = hops.FeatureView("transactions_with_customer", with_customer)
print([feature.name for feature in view.features])
```

```text output
['customer_id', 'ts', 'amount', 'c_country', 'c_tier']
```

`query.join(sub_query, on=None, left_on=None, right_on=None, join_type="left", prefix=None)`:

- **Keys.** `on` names columns both tables have. `left_on` and `right_on` pair columns of this table with columns of the joined one. Give one form or the other. Without keys, the join is on the primary key columns the two tables share. The keys on the joined side have to be its primary key, so that a row finds at most one row.
- **Prefix.** `prefix` starts the output names of the joined features. Without one, a joined table whose names are taken gets the prefix `<table>_`. Two outputs with one name are refused.
- **Type.** `"left"` or `"inner"`. Right and full joins are refused.
- A joined query can have joins of its own.

**Point-in-time.** When the outermost table and every table joined directly to it declare an event time, the query is point-in-time: each row gets, of each joined table, the row that was newest at its own event time.
The event time of the joined table is then left out of the join keys, since the row is picked by it.
A table that keeps a history has the event time in its primary key, as `transactions` has. A table with one row per key, as `customers_then`, is joined to a row only if its own row was written by that row's time.
If one of the tables declares no event time, as `customers`, no join of the query is point-in-time and every table is joined as it is now.
Online reads are never point-in-time: they read the rows as they are now.

### Aggregate and collect

`aggregate` and `collect` fold the rows of an entity into features. Both are computed by the store, online by RonDB and offline by the SQL engine.

```python
from datetime import timedelta


def spend():
    return transactions.select([]).aggregate(
        {"amount": ["sum"], "*": ["count"]}, window=timedelta(days=30)
    )


newest = transactions.select(["amount", "category"]).collect(2)

per_customer = (
    customers.select(["customer_id", "country", "tier"])
    .join(spend(), on=["customer_id"], prefix="d30_")
    .join(newest, on=["customer_id"], prefix="last_")
)
```

`query.aggregate(aggregations, window=None)` gives one feature per function:

| Key | Functions | Output name |
|---|---|---|
| a feature, `"amount"` | `count`, `sum`, `min`, `max`, `avg` | `amount_sum` |
| `"*"` | `count`, the number of rows | `count` |
| two or more integer features, `"fee,tip"` | `greatest`, `least`: the largest or smallest value in a row, and of those the largest over the rows | `fee_tip_greatest` |

`window`, a `timedelta` or whole seconds, bounds the rows to those whose event time is at most that old.
A count is a `bigint`. A sum is a `bigint` for integers, a `double` for floats and a `decimal(p+10,s)` for a `decimal(p,s)`. An average is a `double`, and a `decimal(p+4,s+4)` for a decimal. The other functions keep the type of their column.

`query.collect(n, order_by=None, ascending=False)` folds the most recent `n` rows of each entity into one feature `<table>_collect`: an array of rows, newest first, each with the order column and the selected features that are not key columns.
`order_by` defaults to the event time. `n` is at most 1,000, and `n` times the selected features at most 20,000.

**The layout a table needs.** The primary key of a table that is aggregated or collected is the entity key followed by the event time: `PRIMARY KEY (customer_id, ts)`.
The entity is the primary key without that last column, and the table then keeps the history of each entity.
Online, a collect also needs an ordered index on those columns in that order, which the primary key has unless it was created `USING HASH`.
A table with another layout is refused when the feature view is made.

More rules:

- A query has `aggregate` or `collect`, not both. On an aggregate, a selected feature that is neither a key column nor aggregated is refused.
- A filter on the query of an aggregated or collected table applies to its rows before they are folded.
- An aggregated or collected table that is joined is joined directly to the outermost table, on its entity key, and has no joins of its own.
- A window needs an event time of type DATETIME or TIMESTAMP, and is no longer than the table's time-to-live.

## Feature views

### Creating one

```python
fv = conn.create_feature_view("customer_spend", per_customer, version=1)
print([feature.name for feature in fv.features])
print([key.required_serving_key for key in fv.serving_keys if key.required])
```

```text output
['customer_id', 'country', 'tier', 'd30_amount_sum', 'd30_count', 'last_transactions_collect']
['customer_id']
```

`conn.create_feature_view(name, query, version=None, description="", labels=None, inference_helper_columns=None, training_helper_columns=None, transformation_functions=None, *, on_demand_functions=None, online=True)` resolves the query against the schemas and compiles the view for online reads. It sends nothing.
The view keeps the query as it was then: what is done to the query afterwards does not reach the view.
Without a `version` it is the next one in the registry, or 1 for a connection without one, and a `hops.errors.VersionWarning` says which.

The methods of a view are those of a Hopsworks feature view, with the same arguments in the same order. The names that need a service of Hopsworks exist and raise `hops.errors.NotSupportedError` with the reason; [Differences from Hopsworks](#differences-from-hopsworks) lists them.

The features of the view are the outputs of the query, in its order, under their output names. Three roles take features out of the feature vector:

- **`labels`** are read for training and never served.
- **`inference_helper_columns`** are served on request, by `get_inference_helper` and `get_inference_helpers`, and read as inputs of transformation functions.
- **`training_helper_columns`** are read offline as inputs of transformation functions only. No read returns them.

`fv.vector_features` are the features left, and `fv.transformed_features` what a vector holds after the transformation functions.

**`online=False`** makes the view for offline reads only.
By default a view that cannot be read online is refused when it is made, with a `hops.errors.UnservableError` that says why: a filter on an aggregated or collected table that a RonSQL statement cannot hold (a comparison of a string column, an OR), a collect without its ordered index, nested joins that mix inner and left.
With `online=False` such a view is made, and its first online read raises that error.

### Keeping views

A connection with a `registry`, a directory, keeps its views there, and programs that share the directory share the views:

```python
shared = hops.connect(
    "rdrs.example.com",
    "feature_reader",
    password=os.environ["RONDB_PASSWORD"],
    database="shop",
    registry="feature_registry",
)
shared.create_feature_view("customer_spend", per_customer, version=1)
```

```python server
fv = shared.get_feature_view("customer_spend", version=1)
```

| Method of the connection | What it does |
|---|---|
| `create_feature_view(name, query, version=None, ...)` | Makes a view and keeps it. A version that exists is refused. |
| `get_feature_view(name, version=None)` | The view, or `None` when there is none. Without a version it is version 1, with a `VersionWarning`. The tables of the view are compared with those on the server, as in [Saving and loading a view](#saving-and-loading-a-view). |
| `get_or_create_feature_view(name, query, version, ...)` | The view of that name and version, or else a new one. Programs that call it at the same time all get the one view. |
| `get_feature_views(name)` | Every version. |

`fv.update()` writes a changed `fv.description` and nothing else, and `fv.delete()` deletes the view with its training dataset versions and their files. When another program has deleted the view, or made another one of its name and version, these methods and those of its training datasets raise `hops.errors.FeatureViewError`. Changes to a view are made under a file lock beside its directory; on a file system without locks, two programs must not replace a view and change it at the same time.
`hops.FeatureView.clean(conn, name, version)` deletes a view in the same way without reading it, which also removes one that `get_feature_view` refuses to load. The connection stands where Hopsworks takes the id of a feature store.
A view is published with a hard link, so that a version is one program's. On a file system without links, two programs that create the same version at the same time can both succeed, and the registry keeps the view of one of them.
The registry also keeps the training dataset versions of its views and [transformation functions](#keeping-functions).

**Reading a view from a registry executes the code of its transformation functions.** Only those who may run code in the programs that read from the directory should be able to write to it.

Without a registry a view exists in the program that made it, and [Saving and loading a view](#saving-and-loading-a-view) takes it to another.

### Serving keys

An online read takes `serving_keys`, an entry: a dict that gives each required serving key a value. `fv.primary_keys` is the set of their names.

- The outermost table and each table joined directly to it give their primary key columns, without the event time of an aggregated or collected table.
- A key of a joined table that is joined on a primary key column of the outermost table takes its value from that column, and the entry does not name it.
- A key joined on another column of the outermost table has the name `prefix + column`. The entry may give it, and otherwise it is taken from the outermost table's row.
- Tables under a nested join give no keys: their rows are found through the join.
- A table whose features are all labels is not read online and gives no keys, except those that other tables are joined on.

A value is converted to the key's type, so `7` and `"7"` name one entity of a BIGINT key.

### Reading feature vectors

```python server
fv.get_feature_vector({"customer_id": 7})
# [7, 'SE', 2, Decimal('59.75'), 3, [{'ts': datetime(...), 'amount': Decimal('7.25'), 'category': 'food'}, ...]]

fv.get_feature_vectors([{"customer_id": 7}, {"customer_id": 8}], return_type="pandas")
fv.get_feature_vector({"customer_id": 9}, allow_missing=True, timeout=0.05)
```

`fv.get_feature_vector(serving_keys, passed_features=None, *, return_type="list", allow_missing=False, transform=True, on_demand_features=True, request_parameters=None, transformation_context=None, timeout=None)` reads the vector of one entry: the values of `fv.transformed_features`, in order.
`fv.get_feature_vectors(serving_keys, ...)` takes a list of entries and reads one vector per entry, in their order.
Both have an async form, `get_feature_vector_async` and `get_feature_vectors_async`, which runs the read in a thread.

- **`passed_features`** gives values of features by name, one dict or one per entry. They replace what is read, and a table whose features are all passed is not read and needs no key. A table joined on a feature that is passed is read by the passed value, unless the entry gives its key.
- **`return_type`**: `"list"` for the values, `"numpy"` for an array (of numbers only when NumPy holds every value exactly, otherwise of objects), `"pandas"` or `"polars"` for a DataFrame with a row per entry.
- **A collected feature** is a list of dicts, one per row, newest first unless the collect is ascending. Of an entity without rows it is an empty list. A collect ordered by a string column is served only when the column has a `_bin` collation, since RonSQL otherwise orders the rows by the collation and the client and the offline engines by code point.
- **An aggregate** over no rows is 0 for a count and `None` for the other functions. Its window is counted back from the time of the read, from one instant for all entries of a call, and has no upper bound. RonSQL computes the aggregates of a DECIMAL column as doubles, so a served sum, minimum, maximum or average is exact to about 15 significant digits; the offline statement gives the exact decimal. RonSQL prints the average of an integer column with four decimals, as MySQL does, so a served average of integers is within 0.00005 of the one in training data.
- **`allow_missing`**: without it, `hops.errors.MissingFeaturesError`, a `LookupError`, is raised when a table has no row for the entry. With it, the features of that table are `None`. A feature that is a key column has the entry's value either way. Join types do not drop vectors online: a batch returns one vector per entry.
- **The minimum or maximum of a string** is served only when the column has a `_0900_bin` collation, and the sum or average of a YEAR column not at all: RonSQL compares by the collation, and does not add years.
- **A nested join** is served only over columns of the same type, length, precision and collation: RonSQL does not convert a value it joins on.
- **A TEXT, BLOB or BIT column** cannot be collected, aggregated or read under a nested join online, and such a view is refused when it is compiled: RonSQL neither returns nor aggregates them.
- **An entry** that lacks a key, names something that is no serving key, or gives a value that is not of the key's type raises `hops.errors.EntryError`, a `ValueError`.
- **A string key** of a table read by primary key takes any text. A key that is printed in a RonSQL statement, for a collected or aggregated table or under a nested join, follows the rules for literals: a string with a control character or a backslash or of more than 1,024 characters, and an integer above 9223372036854775807, raise `EntryError`.
- **`timeout`**, in seconds, bounds the requests of the read as a whole: each gets the time that is left, and `hops.UnavailableError` is raised when the read runs out of it. Transformation functions and the conversion to the return type run after the last answer and are not bounded. Without it each request has the connection's timeout.
- **The filter** of a query applies to the rows an aggregate or a collect folds. A table that is read by primary key gives the row of its key whether or not the filter holds for it.

`fv.get_inference_helper(serving_keys, return_type="pandas")` and `fv.get_inference_helpers(serving_keys, return_type="pandas")` read the inference helper columns, as a DataFrame or with `return_type="dict"` as dicts. A helper whose row does not exist is `None`.

### What a read costs

A view is compiled once into a plan that says which request gives each feature. One call of `get_feature_vector` or `get_feature_vectors` sends:

| Part of the view | Requests |
|---|---|
| Every table read by primary key, the outermost and those joined directly to it | one batch request for all of them and all entries, per `batch_size` keys |
| An aggregated table | one RonSQL statement per entry. For a batch, one statement per 256 entries when the entity key is a single column whose values a grouped result tells apart exactly: not a FLOAT, and a string only under a `_0900_bin` collation |
| A collected table | one RonSQL statement per entry |
| The tables under a nested join | RonSQL statements that start from the row of the joined table above them: one for all of them when the joins under it are inner joins, one per table when they are left joins. Per entry, or per batch under the same condition as an aggregate |

The requests are sent at the same time, by the calling thread and a pool of seven threads that all reads of the process share, over connections that stay open.
A table whose key is taken from the outermost table's row is read in a second round, after that row has arrived.
A table that gives the vector only key columns is not read.

### Scanning the rows of an entity

`fv.scan_vectors(serving_keys, limit=None, return_type="pandas", *, timeout=None)` reads the most recent rows of one entity, as a DataFrame or with `return_type="list"` as dicts.
It reads a view of one of two shapes:

- A view with one collected table: the rows that the collected feature holds, with the key columns, in the same order. `limit` keeps the most recent of them.
- A view of one table without joins, whose primary key ends in its event time: the `limit` most recent rows of the entity, newest first. `limit` is required.

```python server
recent = hops.FeatureView(
    "recent", transactions.select(["amount", "category"]).collect(50), connection=conn
)
recent.scan_vectors({"customer_id": 7}, limit=5, return_type="list")
```

`serving_keys` gives the entity key. Transformation functions are not applied.

## Offline

### The offline tables

lakeSync copies RonDB tables into Apache Iceberg tables. `hops.offline(...)` gives the object that a feature view reads them through, with an in-process DuckDB.
It is given to each read as `offline=`, or once to `hops.connect(..., offline=...)` for every view of the connection.

```python
lake = hops.offline(
    "https://catalog.example.com/api/catalog",
    "shop_lake",
    client_id="hops-reader",
    client_secret=os.environ["CATALOG_CLIENT_SECRET"],
    oauth2_scope="PRINCIPAL_ROLE:ALL",
)
```

`hops.offline(catalog_uri, warehouse, *, ...)` takes:

| Argument | Meaning |
|---|---|
| `catalog_uri`, `warehouse` | The Iceberg REST catalog and the warehouse in it. |
| `client_id`, `client_secret` | OAuth2 client credentials for the catalog. |
| `oauth2_server_uri`, `oauth2_scope` | The token endpoint, by default the catalog's own, and the scope asked for. |
| `token` | A bearer token, in place of client credentials. |
| `access_delegation_mode` | Passed to the catalog. `"none"` for a catalog that hands out no storage credentials: the `s3_` arguments then say how the data files are reached. |
| `s3_endpoint`, `s3_access_key`, `s3_secret_key`, `s3_session_token`, `s3_region`, `s3_url_style` | The object store. The endpoint carries `http://` or `https://` for a store that is not AWS; `s3_url_style="path"` is for a store without bucket host names. |
| `namespaces` | Maps a RonDB database to another catalog namespace. By default the table of `db.t` is `t` in namespace `db`. |
| `tables` | Maps `(database, table)` to `(namespace, table)`. |
| `install_extensions` | False when DuckDB's `iceberg` and `httpfs` extensions are installed already and must not be downloaded. |

Nothing is contacted until the first read, or `lake.connect()`. Then a DuckDB session is opened in UTC, the extensions are loaded and the catalog is attached.
One such object holds one DuckDB connection and is not for use from several threads at once. `lake.close()` closes it.

**What is read.** lakeSync writes a table in one of two modes, which the library reads from the table's property `lakesync.mode`. Without the property, or with a DuckDB that cannot read it, a table with the column `_op` is an append-mode table:

- A **mirror-mode** table holds the rows RonDB holds and is read as it is.
- An **append-mode** table holds one row per change. Of it the newest row of each primary key is read, without the keys whose newest change is a delete and without the columns lakeSync adds. A row corrected later is seen in its corrected form. That is the table as RonDB holds it, as far as lakeSync captured every change: of a gap in the capture, which lakeSync fills by reading the table again, a delete leaves no trace, and the deleted row is still read. The snapshot that closes a gap has `lakesync.gap-gcis` in its summary.

A ring buffer table is not read offline.

**String keys.** RonDB compares strings by the collation of the column, and under most collations two different strings are equal, as `a` and `A`, or `a` and `a ` under `utf8mb4_bin`. DuckDB and Spark compare the characters. A read that would tell entities apart by such a column raises `hops.errors.QueryError`: one that joins on it, collects or aggregates by it, or picks the newest row of an append-mode table by it. It needs a `_0900_bin` collation. For a column that holds no two strings that differ only so, declare the table with a [schema](#getting-a-table) of plain types, which names no collation.

`TableOffline`, imported from `hops.offline`, reads tables held in memory the same way, for tests and small data.
The examples below use it, so that they run without a catalog. The times are UTC without a zone, as DATETIME columns hold them.

```python
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pyarrow as pa
from hops.offline import TableOffline

now = datetime.now(timezone.utc).replace(tzinfo=None)


def ago(days):
    return now - timedelta(days=days)


lake = TableOffline(
    {
        ("shop", "customers"): pa.table(
            {
                "customer_id": [1, 2],
                "country": ["SE", "NO"],
                "tier": [2, 1],
                "updated": [ago(60), ago(60)],
            }
        ),
        ("shop", "transactions"): pa.table(
            {
                "customer_id": [1, 1, 1, 1, 2],
                "ts": [ago(45), ago(9), ago(6), ago(2), ago(7)],
                "amount": [Decimal(a) for a in ("300.00", "12.50", "40.00", "7.25", "99.00")],
                "category": ["rent", "food", "fuel", "food", "rent"],
            }
        ),
        ("shop", "chargebacks"): pa.table(
            {
                "customer_id": [1, 1, 2, 2],
                "ts": [ago(5), ago(1), ago(8), ago(3)],
                "amount": [Decimal(a) for a in ("40.00", "7.25", "20.00", "99.00")],
                "is_fraud": [False, True, False, False],
            }
        ),
    }
)
```

### Batch data

`fv.get_batch_data(start_time=None, end_time=None, *, offline=None, primary_key=False, event_time=False, inference_helper_columns=False, dataframe_type="default", transformed=True, transformation_context=None, extra_filter=None)` reads the feature vectors of the view for every row of its outermost table: the columns an online read gives, without labels and helper columns.

```python
batch = fv.get_batch_data(offline=lake, dataframe_type="arrow").sort_by("customer_id")
for row in batch.to_pylist():
    newest_amounts = [str(spent["amount"]) for spent in row.pop("last_transactions_collect")]
    print(row, newest_amounts)
```

```text output
{'customer_id': 1, 'country': 'SE', 'tier': 2, 'd30_amount_sum': Decimal('59.75'), 'd30_count': 3} ['7.25', '40.00']
{'customer_id': 2, 'country': 'NO', 'tier': 1, 'd30_amount_sum': Decimal('99.00'), 'd30_count': 1} ['99.00']
```

The transaction of 45 days ago is outside the window of 30 days.

Every offline read has these arguments:

- **`dataframe_type`** is `"default"` or `"pandas"` for a pandas DataFrame, `"polars"`, `"numpy"`, `"python"` for a list of rows, or `"arrow"` for a pyarrow Table.
- **`primary_key`** and **`event_time`** add the key columns and the event times of the tables, after the features. One that the query does not select is named `<database>_<table>_<column>`.
- **`inference_helper_columns`** of batch data and **`training_helper_columns`** of training data add those columns, as they were read.
- **`extra_filter`** is a condition on features of the query, `fv.get_feature("tier") > 1`, that the rows have to meet beside the filter of the query.

`start_time` and `end_time` bound the event time of the rows of the outermost table: from `start_time` on, before `end_time`. Each is a `datetime` (without a zone: UTC), a `date`, text such as `20260131` or `2026-01-31 12:00:00`, or a number since the epoch: seconds when it has at most ten digits, else milliseconds.

### Training data

A view for training has its labels in a table with an event time, and joins the features as of the time of each label.
Selecting only the label from that table keeps the view servable by the entity key: the label table is then not read online.

```python
training_query = (
    chargebacks.select(["is_fraud"])
    .join(spend(), on=["customer_id"], prefix="d30_")
    .join(customers_then.select(["country", "tier"]), on=["customer_id"])
)
fraud = conn.create_feature_view("fraud", training_query, version=1, labels=["is_fraud"])

features, labels = fraud.training_data(offline=lake, dataframe_type="arrow")
rows = zip(features.to_pylist(), labels.to_pylist())
for feature_row, label_row in sorted(rows, key=lambda pair: pair[0]["d30_count"]):
    print(feature_row, label_row)
print([key.required_serving_key for key in fraud.serving_keys if key.required])
```

```text output
{'d30_amount_sum': None, 'd30_count': 0, 'country': 'NO', 'tier': 1} {'is_fraud': False}
{'d30_amount_sum': Decimal('99.00'), 'd30_count': 1, 'country': 'NO', 'tier': 1} {'is_fraud': False}
{'d30_amount_sum': Decimal('52.50'), 'd30_count': 2, 'country': 'SE', 'tier': 2} {'is_fraud': False}
{'d30_amount_sum': Decimal('59.75'), 'd30_count': 3, 'country': 'SE', 'tier': 2} {'is_fraud': True}
['customer_id']
```

Each chargeback sees the transactions up to its own time: the one of customer 2 from 8 days ago has none before it, and the two of customer 1 see two and three.

- `fv.training_data(start_time=None, end_time=None, ...)` returns features and labels of the same rows as two tables. The labels are `None` for a view without labels.
- `fv.train_test_split(test_size=None, train_start="", train_end="", test_start="", test_end="", ..., seed=None)` returns `X_train, X_test, y_train, y_test`.
- `fv.train_validation_test_split(validation_size=None, test_size=None, train_start="", ..., seed=None)` returns `X_train, X_val, X_test, y_train, y_val, y_test`.

```python
X_train, X_test, y_train, y_test = fraud.train_test_split(0.25, offline=lake, seed=7)
print(len(X_train), len(X_test))
```

```text output
3 1
```

With sizes a split is random. A size is the share of the rows in that part, between 0 and 1, rounded to whole rows.
The rows are read into memory and split there; with a `seed` the same rows give the same parts, whichever keys, event times and helper columns are asked for.
With times the parts are ranges of the event time of the outermost table, each from its start on and before its end. A bound that is left out is that of the part beside it:

```python
X_train, X_test, y_train, y_test = fraud.train_test_split(
    test_start=now - timedelta(days=5), offline=lake
)
print(len(X_train), len(X_test))
```

```text output
1 3
```

### Training dataset versions

Each read of training data makes a version of the training dataset of the view, and a `hops.errors.VersionWarning` tells its number.
A version records how the data was read, not the rows: the bounds, sizes and seed, the filter, the Iceberg snapshot of every table, the instant that windows are counted back from, and the statistics of its training part.

```python
for dataset in fraud.get_training_datasets():
    print(dataset.version, [split.name for split in dataset.splits], dataset.seed)
```

```text output
1 [] None
2 ['train', 'test'] 7
3 ['train', 'test'] None
```

| Method | What it does |
|---|---|
| `get_training_data(version)`, `get_train_test_split(version)`, `get_train_validation_test_split(version)` | Read the rows of a version again: the same snapshots, split and statistics. The method has to fit the split of the version. A version read with `transformed=False` is read that way again. |
| `create_training_data(...)`, `create_train_test_split(...)`, `create_train_validation_test_split(...)` | Read as the methods above and write the transformed rows to files. They return `(version, None)`: Hopsworks has a job in the second place, and here the files are there when the call returns. The getters read them from the files. |
| `recreate_training_dataset(version)` | Writes the files of a version again, under new names, and deletes the ones before. When it fails the version is as it was. When only the deletion fails, the version has the new files and a warning names the old ones. |
| `get_training_datasets()`, `get_training_dataset_schema(version)`, `get_training_dataset_statistics(version, before_transformation=False)` | What is known of the versions. |
| `purge_training_data(version)`, `purge_all_training_data()` | Delete the files and keep the version. |
| `delete_training_dataset(version)`, `delete_all_training_datasets()` | Delete the version with its files. Its number is not used again. |
| `init_serving(version)`, `init_batch_scoring(version)` | Choose the version whose [statistics](#statistics) the transformation functions use. |

- Files are written to `location`, a directory or a URI that `pyarrow.fs.FileSystem.from_uri` takes, or else to the registry of the connection, as `data_format="parquet"`, `"csv"` or `"tsv"`. They hold the primary keys, the event times and the helper columns too, and a getter leaves them out unless it is asked for them. Each version has a directory of its own under the location, `<view name>_<view version>_<version>`, followed for a view in a registry by `_` and eight characters that are the view's alone, so that a view made again under the name of a deleted one never meets the files of the old one. Deleting the view also deletes the directories in the registry that a write left without finishing its version.
- A query with a `limit` makes no training dataset version, since two reads of one snapshot can keep different rows.
- A version in memory is read from the tables again. When the catalog no longer has one of its snapshots, the getter raises `hops.errors.SnapshotError`. Tables given to `hops.TableOffline` have no snapshots and are read as they are.
- The `transformation_context` of a read is not recorded. A getter needs the same one for the same values.
- The versions are kept in the registry of the connection, or on the view when it has none, and in the file that `save` writes.

### Which rows a row sees

| | Rows that count |
|---|---|
| `start_time`, `end_time` of a read | Rows of the outermost table with `start_time <= event time < end_time`. |
| A point-in-time join | Of the joined table, the newest row with an event time at or before the row's own. |
| A window in a point-in-time read | Events from the row's time minus the window up to the row's time, both ends included. |
| A window in any other read, online or offline | Events from the time of the read minus the window on. There is no upper bound: a row with a later event time counts. |
| A collect in a point-in-time read | The newest `n` rows at or before the row's time. |
| A time-to-live in a point-in-time read | Rows of an aggregated or collected table with an event time in `(t - ttl, t]`. |

The start time of a read does not cut the history: a row after `start_time` still sees the events before it.

### Running on Spark

`fv.get_batch_query(start_time=None, end_time=None, *, dialect="duckdb", offline=None)` returns the statement that reads the feature vectors of the view, for DuckDB or with `dialect="spark"` for Spark SQL.

```python
view = hops.FeatureView(
    "customer_at_chargeback",
    chargebacks.select(["customer_id", "ts"]).join(
        customers_then.select(["country", "tier"]), on=["customer_id"]
    ),
)
print(view.get_batch_query())
print(view.get_batch_query(dialect="spark"))
```

```text output
SELECT "fg0"."customer_id" AS "customer_id", "fg0"."ts" AS "ts", "fg1"."country" AS "country", "fg1"."tier" AS "tier"
FROM "shop"."chargebacks" AS "fg0"
ASOF LEFT JOIN "shop"."customers" AS "fg1" ON "fg0"."customer_id" = "fg1"."customer_id" AND "fg0"."ts" >= "fg1"."updated"
WITH right_fg0 AS (SELECT *
FROM (SELECT `fg0`.`customer_id` `customer_id`, `fg0`.`ts` `ts`, `fg1`.`country` `country`, `fg1`.`tier` `tier`, `fg0`.`customer_id` `join_pk_customer_id`, `fg0`.`ts` `join_pk_ts`, `fg0`.`ts` `join_evt_ts`, RANK() OVER (PARTITION BY `fg0`.`customer_id`, `fg0`.`ts` ORDER BY `fg1`.`updated` DESC) pit_rank_hopsworks
FROM `shop`.`chargebacks` `fg0`
LEFT JOIN `shop`.`customers` `fg1` ON `fg0`.`customer_id` = `fg1`.`customer_id` AND `fg0`.`ts` >= `fg1`.`updated`) NA
WHERE `pit_rank_hopsworks` = 1) (SELECT `right_fg0`.`customer_id` `customer_id`, `right_fg0`.`ts` `ts`, `right_fg0`.`country` `country`, `right_fg0`.`tier` `tier`
FROM right_fg0)
```

- Without `offline`, the statement names each table as `database.table` and reads it as it is. That fits mirror-mode tables in a Spark session whose current catalog has them under those names.
- With `offline=lake`, it names the tables as that object reaches them, each at its current snapshot, and reads an append-mode table as the newest row of each key. For a catalog object the names are `lake.<namespace>.<table>`, so the Spark session needs the Iceberg catalog under the name `lake`.
- The statement prints timestamps in UTC without a zone: the session that runs it has to be in UTC (`spark.sql.session.timeZone`).
- The window of an aggregate outside a point-in-time join is counted back from the time of the call, so such a statement is for running now.
- The statement selects the features of a vector and the helper columns that transformation functions read. It is the statement `get_batch_data` runs; the functions are applied to its rows afterwards, not by the statement.

The Spark statements are compared in the tests with the statements Hopsworks generates for the same queries. The library does not run them: it has no Spark session, and they have not been executed on Spark as part of its tests.

### Snapshots

Each offline read is pinned: the newest snapshot of every table is looked up when the read starts, and the statement reads each table at that snapshot, also where it reads a table more than once.
`lake.snapshots` gives the snapshot ids of the last read by `(database, table)`.
A [training dataset version](#training-dataset-versions) records those of its read, `dataset.snapshots`, and its getter reads them again. A saved view keeps the versions, so a loaded view names the data its model was trained on.

## Transformation functions

A transformation function is a Python function made with `@hops.udf`.
Every parameter names the feature it takes, except `statistics` and `context`.
There are two kinds, and a view takes both:

- **On-demand functions** (`on_demand_functions=`) compute features when the data is read, online also from the parameters of the request. They run first.
- **Model-dependent functions** (`transformation_functions=`) transform the features for one model and can read statistics of the training data.

One engine applies them to feature vectors read online and to batch and training data, so both give the same values.

### Modes

`@hops.udf(return_type, drop=None, mode="default")`. `return_type` is `str`, `int`, `float`, `bool`, `datetime` or `date`, or a list of them for a function with several outputs. `drop` names the parameters whose features are removed once every function has run. `mode` says what the function is given and returns:

```python
import pyarrow.compute as pc
from hops.udf import TransformationStatistics


# python: the values of one row. A missing value is None.
@hops.udf(float, mode="python")
def amount_vs_usual(amount, d30_amount_sum, d30_count):
    if amount is None or not d30_count:
        return None
    return float(amount) * d30_count / float(d30_amount_sum)


# pandas: a Series per parameter.
@hops.udf(str, drop=["country"], mode="pandas")
def market(country):
    return country.str.lower()


# arrow: a pyarrow.Array per parameter. A missing value is null and never NaN.
@hops.udf(float, drop=["amount_sum"], mode="arrow")
def log_spend(amount_sum):
    return pc.ln(pc.cast(amount_sum, pa.float64()))


# default: as python online and as pandas offline, so it has to work with both.
@hops.udf(float)
def scaled_tier(tier, statistics=TransformationStatistics("tier")):
    return (tier - statistics.tier.mean) / statistics.tier.std_dev


print(amount_vs_usual.execute(Decimal("119.50"), Decimal("59.75"), 3))
print(scaled_tier.executor(statistics={"tier": {"mean": 1.5, "std_dev": 0.5}}).execute(2))
```

```text output
6.0
1.0
```

- A function in pandas or arrow mode is given a batch of rows, and the batch differs between reads: the result for a row must depend on that row only.
- In an online batch a python function is called once for each vector, an arrow function once with all vectors, and a pandas function once for each vector with Series of one value.
- Inputs are cast to the declared type of their feature and outputs to the declared return type, in every mode. A result that does not fit raises `hops.errors.TransformationError`.
- A timestamp is given and returned in UTC without a zone.
- `udf.execute(*arguments)` calls the function as it was written, for testing it. `udf.executor(statistics=None, context=None, online=False).execute(*arguments)` gives it statistics and a context.

### On a view

```python
scored_query = (
    chargebacks.select(["is_fraud", "amount"])
    .join(spend(), on=["customer_id"], prefix="d30_")
    .join(customers_then.select(["country", "tier"]), on=["customer_id"])
)
scored = conn.create_feature_view(
    "fraud",
    scored_query,
    version=2,
    labels=["is_fraud"],
    training_helper_columns=["amount"],
    on_demand_functions=[amount_vs_usual],
    transformation_functions=[
        scaled_tier,
        market,
        log_spend("d30_amount_sum").alias("d30_log_spend"),
    ],
)
print([feature.name for feature in scored.transformed_features])
print(scored.request_parameters)
```

```text output
['d30_count', 'tier', 'amount_vs_usual', 'd30_log_spend', 'market_country_', 'scaled_tier_tier_']
['amount']
```

- **Binding.** A function takes the features its parameters name. `log_spend("d30_amount_sum")` binds a copy to other features, one per parameter in order.
- **Output names.** `alias(...)` names the outputs. Without it a model-dependent function `f` of the features `a` and `b` gives `f_a_b_`, an on-demand function `f` gives `f`, and several outputs get the suffixes `0`, `1` and so on. A function with one output that has the name of one of its inputs replaces that input.
- **Order.** The model-dependent functions run in the order of the names of their first outputs, and one that reads an output of another after it. `drop` takes effect after every function has run.
- **Request parameters.** An input of an on-demand function that is no feature of a vector comes with the request online: `fv.request_parameters` lists them. Offline it has to be a column of the data, so the view has it as a feature, typically as a training helper column. Here `amount` is the disputed amount: a column of `chargebacks` for training, and a value of the request online.
- **Labels.** A model-dependent function that reads a label runs only on training data, and its outputs are labels there. An on-demand function cannot read a label.

```python
X_train, X_test, y_train, y_test = scored.train_test_split(
    0.25, offline=lake, seed=7, dataframe_type="arrow"
)
print(X_train.column_names == [feature.name for feature in scored.transformed_features])
print(list(scored.statistics), scored.statistics["tier"]["count"])
```

```text output
True
['tier'] 3
```

Online, the request gives what the stored rows do not have:

```python server
scored.get_feature_vector({"customer_id": 7}, request_parameters={"amount": Decimal("250.00")})
scored.get_feature_vectors(
    [{"customer_id": 7}, {"customer_id": 8}],
    request_parameters=[{"amount": Decimal("250.00")}, {"amount": Decimal("9.99")}],
)
scored.get_feature_vector({"customer_id": 7}, request_parameters={"amount": 250}, transform=False)
```

An input is taken from the request parameters, then from the vector, then from the entry. A parameter with the name of a feature replaces the value that was read.
`transform=False` online and `transformed=False` offline leave out the model-dependent functions. The on-demand features are left out online with `on_demand_features=False` beside `transform=False`.
`transformation_context` is passed to the functions that have a `context` parameter.

The functions can be applied apart from a read:

| Method | What it does |
|---|---|
| `fv.compute_on_demand_features(feature_vector, request_parameters=None)` | Adds the on-demand features to vectors read with `transform=False, on_demand_features=False`. |
| `fv.transform(feature_vector)` | Applies the model-dependent functions to vectors read with `transform=False`. |
| `fv.execute_odts(data)`, `fv.execute_mdts(data)` | Apply the functions of one kind to a dict, a list of dicts or a DataFrame with their inputs, for testing them. |
| `fv["market"]`, `fv.model_dependent_transformations`, `fv.on_demand_transformations` | The functions themselves. |
| `fv.visualize_transformations(kind="all", mode="auto", orient="LR")` | Prints the order they run in, or shows it as a flowchart in a notebook. |

### Built-in functions

`hops.builtin_transformations` has the functions of Hopsworks: `min_max_scaler`, `standard_scaler`, `robust_scaler`, `log_transform`, `label_encoder`, `one_hot_encoder`, `equal_width_binner`, `equal_frequency_binner`, `quantile_binner`, `quantile_transformer`, `rank_normalizer`, `winsorize`, `top_k_categorical_binner`, `impute_mean`, `impute_median`, `impute_constant`, `impute_mode` and `impute_category`. They need pandas.
Each is bound to a feature and drops it for its output:

```python
from hops.builtin_transformations import label_encoder, standard_scaler

encoded = conn.create_feature_view(
    "fraud",
    training_query,
    version=3,
    labels=["is_fraud"],
    transformation_functions=[standard_scaler("tier"), label_encoder("country")],
)
X_train, X_test, y_train, y_test = encoded.train_test_split(0.25, offline=lake, seed=7)
print(list(X_train.columns))
```

```text output
['d30_amount_sum', 'd30_count', 'label_encoder_country_', 'standard_scaler_tier_']
```

`one_hot_encoder` has one output for each category of the training data, so the features of a view that uses it are known once there is a training dataset version.

### Keeping functions

A connection with a registry keeps functions by name and version:

```python
shared.create_transformation_function(market).save()
print(shared.get_transformation_function("market", version=1).udf.name)
```

```text output
market
```

`get_transformation_function(name, version=None)` returns the function, or a list when the name has several versions and none is given; `get_transformation_functions()` returns all of them. The built-in functions are version 1 of their names, which no other function can be saved as. A function got this way is used as one made with `@hops.udf`: `shared.get_transformation_function("market", 1)("country")` binds it.

### Statistics

A function that declares `statistics=TransformationStatistics("tier")` reads the statistics of the feature its parameter `tier` is bound to, as `statistics.tier.mean`.

- Each read of training data computes them from its training part, or from all its rows without a split, before any function is applied, and keeps them with the [version](#training-dataset-versions) it makes.
- `fv.init_serving(training_dataset_version)` chooses the version whose statistics feature vectors and batch data are transformed with, and `fv.init_batch_scoring(training_dataset_version)` chooses for batch data alone. Choosing one with `init_serving` ends the use of statistics that were set by hand. The version is the one the model was trained on. Without a choice it is version 1, with a `VersionWarning`.
- `fv.statistics` holds those a feature vector is transformed with. It can be set from a dict such as `{"tier": {"mean": 1.5, "std_dev": 0.5}}`, and `fv.fit_statistics(data)` sets it from rows: a pyarrow Table, a DataFrame or a list of dicts with the features as a read with `transformed=False` returns them. Statistics set in one of these ways are used by every read, of training data too, until `init_serving` chooses a version.

Computed are `count`, `num_null_values`, `num_non_null_values` and `completeness` for every type; `min`, `max`, `sum`, `mean`, `std_dev` (of a sample) and `percentiles`, the 99 from the first to the 99th, for numbers; and `exact_num_distinct_values`, and for integers, strings and booleans `unique_values`, when there are at most 1,000 distinct values, and `histogram`, of the 1,000 most frequent ones. `label_encoder` and `one_hot_encoder` need `unique_values` and raise `TransformationError` for a feature with more distinct values.
A function without statistics to read raises `TransformationError` when it runs.

## Saving and loading a view

`fv.save(path)` writes the view as JSON: its tables with their schemas and event times, the query, the roles, the transformation functions as source code, the training dataset versions with their statistics, and the version chosen with `init_serving`.
A file at `path` is replaced as a whole.

```python
scored.save("fraud_v2.json")
```

The program that serves the view loads it with its own connection:

```python server
fv = conn.load_feature_view("fraud_v2.json")
fv.get_feature_vector({"customer_id": 7}, request_parameters={"amount": Decimal("250.00")})
```

**Loading a view executes the code stored in the file**: the import statements of its transformation functions, with what the imported modules do when they load, and the definitions of the functions. A view file is to be trusted like code, and one from a source that is not trusted must not be loaded.

`conn.load_feature_view(path)` compares each table of the file with the table on the server, in one schema request per table. A different primary key, a column that is gone or one of another type raises `hops.errors.FeatureViewError`. A saved schema that came from the server carries the table's id and schema version. A table that was altered or created again since is read as it is now: a column added since changes nothing, a saved column whose type changed raises, and a column that is gone raises when the view reads it. A table whose definition the server does not give is not compared, with a warning.

A program that reads only offline needs no connection:

```python
import json

with open("fraud_v2.json") as file:
    loaded = hops.FeatureView.from_dict(json.load(file))
assert loaded.statistics == scored.statistics
X_train, X_test, y_train, y_test = loaded.get_train_test_split(1, offline=lake)
```

A saved function is its definition and the imports it uses. A function that uses other names of its module, or variables of an enclosing function, cannot be saved: `save` raises `TransformationError` before anything is written.

## Differences from Hopsworks

The query model, the feature view and the generated SQL are ported from the Hopsworks Python client and backend, and the names are the same where the concept is. The methods of a feature view and of the feature store that makes views have the names, the arguments, their order and their defaults; `tests/test_conformance.py` compares them.
For the same query over the same tables the library gives the same names, types and statements, except where [DEVIATIONS.md](https://github.com/logicalclocks/hops/blob/main/DEVIATIONS.md) says otherwise. That file lists every difference with the rule on the Hopsworks side.

| Hopsworks | hops |
|---|---|
| A project and its feature store, `hopsworks.login()` | A RonDB database and a MySQL user, `hops.connect(...)` |
| Feature group, with a name and a version | `Table`: a RonDB table, without a version |
| Primary key and event time in the feature group's metadata | The primary key from RonDB's schema; the event time declared on the table object |
| Online-enabled feature groups | Every table is online |
| `fg.insert(df)` through Kafka and a materialization job | `table.insert`, `upsert`, `update`, `delete` straight to RonDB; lakeSync makes the offline copy |
| Offline feature groups in Hudi or Delta | Iceberg tables in mirror or append mode |
| Feature views, training dataset versions and transformation functions kept by the backend | In a directory, the `registry` of the connection, or in a file with `save` and `load_feature_view` |
| Online reads through the feature store REST API | Primary key reads and RonSQL statements on plain tables |
| Offline reads by Spark or ArrowFlight, training datasets as files | DuckDB in the process, training datasets in memory or as files; a statement for Spark |
| On-demand functions on feature groups | On the feature view |
| Statistics of training data computed by a job | Computed by the read that makes the version |
| Feature logging, tags, keywords, alerts, monitoring, models and deployments, `find_neighbors`, spines, lookbacks, `as_of`, expectations | Not available. The names and arguments of the feature view raise `NotSupportedError`. |

## Development

### Building and testing

The Python package is under `python/hops` and the Rust crate at the root; maturin builds them into one distribution. Building needs a Rust toolchain, a C compiler and cmake.

```bash
python -m venv .venv
.venv/bin/pip install "maturin>=1.16,<2" ".[dev]"
.venv/bin/maturin develop --release     # builds the extension into python/hops
.venv/bin/ruff check
.venv/bin/pytest

cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test                              # without the python feature: needs no Python
```

The unit tests need no server. Requests go to a stand-in in the test process (`tests/rest_standin.py`), and the offline statements are executed on an in-process DuckDB and compared with results computed in Python.
`tests/fixtures/backend` holds the statements Hopsworks generates for the same queries, which the generators are compared with.

Every Python block of this file is executed by `tests/test_readme.py`, in order and in one namespace, and what it prints is compared with the `text output` block after it. The blocks marked `python server` need a running REST server; they are only compiled. The test also checks that the `hops.` names this file gives exist, and that the variables listed below are the ones the live checks read.

### Live checks

Four scripts under `tests/integration` run against a real cluster. They are not part of the unit tests, are told where the cluster is by environment variables, and print what they checked.

| Script | Checks | Needs |
|---|---|---|
| `check.py` | Every table operation, grants per column, TLS, a write whose reply is lost | A REST server with MySQL users |
| `serving_check.py` | Online reads of feature views, compared with values computed from the rows it wrote | The same |
| `offline_check.py` | Tables read through `hops.offline`, compared with the same snapshot read row by row. Reads only. | An Iceberg REST catalog with tables lakeSync wrote |
| `e2e_check.py` | Rows written through the REST server, read online, and read offline after lakeSync copied them. A view with transformation functions gives the same values in both, also after it is saved and loaded. | All of it |

The tables and MySQL users each script expects are in its docstring. The variables:

| Variable | Used by | Meaning |
|---|---|---|
| `HOPS_CHECK_HOST`, `HOPS_CHECK_PORT`, `HOPS_CHECK_DATABASE` | `check`, `serving_check`, `e2e_check` | The REST server; the port is 4406 if unset |
| `HOPS_CHECK_CA_FILE` | the same | The certificate authority of the server, if it is a private one |
| `HOPS_CHECK_VERIFY` | the same | `0` for a server whose certificate cannot be verified |
| `HOPS_CHECK_USER`, `HOPS_CHECK_PASSWORD_FILE` | the same | The MySQL user, and a file that holds its password |
| `HOPS_CHECK_COLUMN_USER`, `HOPS_CHECK_READER_USER` | `check` | A user with column grants and a read-only user, with the same password |
| `HOPS_CHECK_TYPES_TABLE` | `check` | Optional: a table with a column of every type |
| `HOPS_CHECK_BATCH` | `serving_check` | Entities of the timed batch read, 200 if unset |
| `HOPS_CHECK_CATALOG_URI`, `HOPS_CHECK_WAREHOUSE` | `offline_check`, `e2e_check` | The Iceberg REST catalog |
| `HOPS_CHECK_CLIENT_ID_FILE`, `HOPS_CHECK_CLIENT_SECRET_FILE` | the same | Files that hold the catalog's OAuth2 client credentials |
| `HOPS_CHECK_OAUTH2_SCOPE`, `HOPS_CHECK_ACCESS_DELEGATION` | the same | Optional |
| `HOPS_CHECK_S3_ENDPOINT`, `HOPS_CHECK_S3_ACCESS_KEY_FILE`, `HOPS_CHECK_S3_SECRET_KEY_FILE`, `HOPS_CHECK_S3_REGION`, `HOPS_CHECK_S3_URL_STYLE` | the same | Optional: the object store, for a catalog that hands out no credentials |
| `HOPS_CHECK_OFFLINE_TABLES` | `offline_check` | The tables to read, as `database.table:key` separated by commas, the columns of a key separated by `+` |
| `HOPS_CHECK_WAIT` | `e2e_check` | Seconds to wait for lakeSync, 120 if unset |

```bash
python tests/integration/check.py
```

### Packaging

`packaging/build.sh` builds the source distribution and the `manylinux_2_28` x86_64 wheel into `dist/`, in containers pinned by digest, with docker or podman.
It builds the wheel from the unpacked source distribution, checks the wheel's platform tag, installs it into clean Python 3.10 and 3.13 containers, and runs `packaging/check_install.sh`: the wheel installed beside `hopsworks` leaves that package's `hops` command as it was, and an upgrade from the old `hops` gives this library.

```bash
packaging/build.sh                                      # into dist/
CARGO_BUILD_JOBS=4 BUILD_NICE=19 packaging/build.sh     # on a machine that has other work
packaging/check_install.sh dist/hops-*.whl              # the install check alone, in the Python at hand
```

Publishing is not part of either script.

### Layout

```text
src/                Rust: client.rs (transport, TLS, login), ops.rs (the calls of the REST server),
                    convert.rs (Arrow to and from the server's JSON), python.rs (the extension module)
python/hops/        connection.py, table.py, schema.py, errors.py       connections, tables, rows
                    feature.py, filter.py, query.py, join.py            the query model
                    resolve.py, validate.py                             a query checked against schemas
                    feature_view.py, serving.py                         views and their online reads
                    offline.py                                          the offline tables
                    training_dataset.py, registry.py                    training dataset versions, kept views
                    udf.py, transformation.py                           transformation functions
                    builtin_transformations.py                          those that come with the library
python/hops/sql/    The generators: RonSQL (ronsql.py), DuckDB and Spark SQL (select.py, pit.py,
                    pushdown.py, history.py), literals and identifiers (literals.py, dialect.py)
tests/              Unit tests; fixtures/backend holds the expected statements of Hopsworks
tests/integration/  The live checks
packaging/          build.sh, check_install.sh
DEVIATIONS.md       Where the library differs from Hopsworks
```
