# Feature store benchmark: RonDB and Databricks Lakebase

Online feature store requests, measured on RonDB through the `hops` library and on Databricks Lakebase (Postgres 17) through `psycopg`. The results are the latest of each system: Lakebase from 2026-12-26 and RonDB from 2026-12-29. Every measured level is a line of JSON in `results/`; `report.py` prints them as a table.

## Summary

**Same price ($3.92 per hour for RonDB, $4.42 for Lakebase; AWS on-demand and Databricks list prices).** Two copies of the data on RonDB, one on Lakebase.

- The workloads are 28 different ones. RonDB has the higher peak throughput in 26: 4.4 to 5.0 times for reads of a single row, 1.9 to 3.7 times for aggregates over up to 250 rows, 1.3 to 1.7 times for batches of whole rows. Lakebase is 7 and 3 percent ahead in the other two.
- At 128 clients RonDB has the lower p99 in 21 of 28 workloads. A single vector takes 1.0 ms, against 7.7 ms. At 256 clients it has the lower p99 in 15 of 28, at 512 clients in 12 of the 25 measured on both. With each system at its own peak, RonDB has it in 10 of 28.
- Lakebase has the lower p99 at 128 clients for aggregates over 1,000 and 10,000 rows, for those with a filter that half of the rows pass, for batches of 500 whole rows and for batches of 100 rows with 4 columns. For the newest events with a filter that 1 percent pass the two are equal (67.2 and 67.4 ms).
- RonDB uses 98 vCPUs, Lakebase about 16. Per vCPU RonDB reaches 15 to 82 percent of the peak throughput of Lakebase, per dollar 1.1 to 5.6 times. These results do not show which is faster on equal hardware.

## Workloads

`customer_features` has 1,000,000 rows with 64 features (40 doubles, 16 bigints, 8 strings). `events` has 2,000 customers with 10,000 events each. `datagen.py` computes every row from its number, so both systems hold the same data, and the first reply of every workload is compared with it.

| Workload | Request |
|---|---|
| `vector` | The 64 features of one customer |
| `batch` | The 64 features of `b` customers in one call. `hops` sends at most 256 rows per HTTP request, so `b=500` is two requests, sent at the same time |
| `projection` | `c` of the 64 features of `b` customers |
| `latest` | The newest `n` events of a customer |
| `aggregate` | Count, sum, minimum, maximum and average over the newest `n` events of a customer |
| `filter_aggregate` | The same over those of the newest `n` events that pass a filter on a column outside the index; `pct` percent do |
| `filter_latest` | The newest 100 events that pass the filter |
| `insert` | `b` new events in one request (in the driver, not measured here) |

Projection, limit, filter and aggregation run in the store on both systems. RonDB: key reads and RonSQL statements through the REST server (RDRS2), which compiles an aggregate to an index scan with a filter and an aggregation program that the data nodes run. Lakebase: prepared statements on the primary key index, checked with `EXPLAIN`.

## Method

- Closed loop: each client is a thread with its own connection that sends the next request when it has decoded the last reply.
- Percentiles are over all requests of a level. Where several client machines took part, their latencies were merged first (`fleet.py`).
- TLS on every connection. No level had a failed request.

## The same price: RonDB on Graviton and Lakebase

The nearest RonDB setup below the list price of a Lakebase compute of 64 CU, both in one availability zone of AWS us-west-2. The clients of Lakebase used at most 14 percent of their CPUs, so they did not limit it.

| | RonDB | Lakebase |
|---|---|---|
| Price per hour | $3.92 | $4.42 always on, $5.89 with autoscaling |
| Store | Two data nodes, c8g.4xlarge (16 vCPUs, 32 GiB) each | One compute of 64 CU: 16 vCPUs, 128 GB |
| Access layer | Four REST servers, c8g.4xlarge each | Postgres itself, behind the proxy of the service |
| Other | One m8g.large (2 vCPUs, 8 GiB) for the management server and MySQL | |
| Total | 98 vCPUs, 200 GiB | 16 vCPUs, 128 GB |
| Copies of the data in the store | Two, on two machines | One; a standby is another compute at the same price |
| CPU | Graviton4 (Neoverse V2) | aarch64, model not visible |
| Version | RonDB 26.10.3; REST server built from the RONDB-1203 branch | Postgres 17 |
| Clients | Six c8g.4xlarge | Six c8g.4xlarge |

- The prices are on-demand list prices of the region on the day of the run. They leave out storage, network traffic and the clients. The price of Lakebase includes its machines. Promotions and reservations are left out on both sides.
- The setup spends its money on more and cheaper vCPUs: 6 times as many as Lakebase. The 98 include the REST servers, the management server and MySQL.
- The documentation of Lakebase gives 2 GB of memory per capacity unit and no CPU count. CPU-bound queries stopped scaling at 4, 8 and 16 connections with 16, 32 and 64 CU, so a unit is taken as 0.25 vCPU. The 16 vCPUs of Lakebase, and every figure per vCPU, rest on this estimate.
- 1,000,000 customers and 20,000,000 events. `events` has 4 partitions by `customer_id` on RonDB, so all events of a customer are in one of them. All data was in memory on both systems.
- 3 seconds of warm-up and 10 measured seconds per level, with 8, 32, 128, 256, 512, 1,024 and 2,048 clients. A workload stops when more clients no longer raise its rate. No request failed.
- A `SELECT 1` on Lakebase took 1.8 ms (median) from the zone of the clients, the lowest of the zones tried.

p99 in ms and, in brackets, requests per second. `projection c=64` sends the same requests as `vector` (`b=1`) and `batch b=100` (`b=100`). It is a second measurement of them and is left out of the counts in the summary.

| Workload | RonDB, 128 clients | Lakebase, 128 clients | RonDB peak requests/s | Lakebase peak requests/s | Ratio of the peaks | Client CPU at the RonDB peak |
|---|---|---|---|---|---|---|
| vector | 1.0 (221,636) | 7.7 (45,800) | 596,882 | 135,554 | 4.4 | 81% |
| batch b=50 | 6.9 (47,834) | 11.2 (26,671) | 53,884 | 31,156 | 1.7 | 29% |
| batch b=100 | 8.7 (25,256) | 15.9 (18,053) | 26,179 | 18,214 | 1.4 | 24% |
| batch b=250 | 22.1 (10,426) | 34.4 (8,055) | 10,854 | 8,138 | 1.3 | 21% |
| batch b=500 | 69.9 (5,169) | 64.7 (4,215) | 5,352 | 4,227 | 1.3 | 24% |
| latest n=50 | 1.2 (162,744) | 6.2 (49,582) | 300,704 | 127,222 | 2.4 | 60% |
| latest n=100 | 1.4 (128,741) | 7.3 (45,455) | 214,652 | 105,544 | 2.0 | 59% |
| latest n=250 | 2.6 (77,374) | 8.4 (39,690) | 116,242 | 70,230 | 1.7 | 55% |
| latest n=500 | 6.1 (35,524) | 9.3 (33,091) | 43,807 | 46,741 | 0.9 | 37% |
| aggregate n=50 | 1.0 (202,248) | 6.1 (53,447) | 510,419 | 138,683 | 3.7 | 67% |
| aggregate n=100 | 1.3 (177,409) | 8.4 (45,831) | 419,235 | 123,920 | 3.4 | 54% |
| aggregate n=250 | 2.4 (120,044) | 7.2 (48,968) | 184,733 | 100,053 | 1.8 | 23% |
| aggregate n=500 | 4.9 (69,734) | 7.5 (48,147) | 105,680 | 75,113 | 1.4 | 13% |
| aggregate n=1000 | 9.0 (40,699) | 7.9 (41,712) | 53,790 | 51,461 | 1.0 | 6% |
| aggregate n=10000 | 246.0 (4,648) | 84.6 (4,535) | 5,683 | 4,535 | 1.3 | 1% |
| filter_aggregate n=1000 pct=1 | 5.3 (61,178) | 6.8 (46,374) | 77,723 | 60,082 | 1.3 | 10% |
| filter_aggregate n=1000 pct=10 | 5.6 (58,529) | 6.4 (47,548) | 73,188 | 59,669 | 1.2 | 8% |
| filter_aggregate n=1000 pct=50 | 7.1 (48,208) | 6.5 (45,818) | 62,582 | 52,434 | 1.2 | 7% |
| filter_aggregate n=10000 pct=1 | 58.1 (7,891) | 71.9 (5,194) | 8,554 | 5,194 | 1.6 | 1% |
| filter_aggregate n=10000 pct=10 | 59.9 (7,437) | 75.0 (5,065) | 8,099 | 5,065 | 1.6 | 1% |
| filter_aggregate n=10000 pct=50 | 83.4 (6,000) | 82.8 (4,625) | 6,580 | 4,625 | 1.4 | 1% |
| filter_latest pct=1 | 67.4 (7,915) | 67.2 (5,363) | 8,547 | 5,363 | 1.6 | 2% |
| filter_latest pct=10 | 5.8 (54,592) | 7.2 (42,054) | 67,649 | 53,301 | 1.3 | 16% |
| filter_latest pct=50 | 1.6 (119,883) | 7.0 (47,848) | 207,598 | 91,643 | 2.3 | 55% |
| projection c=4 b=1 | 1.0 (246,534) | 7.3 (47,980) | 847,359 | 169,583 | 5.0 | 82% |
| projection c=4 b=100 | 13.5 (27,543) | 9.6 (28,990) | 28,614 | 29,538 | 1.0 | 9% |
| projection c=16 b=1 | 1.0 (248,717) | 6.5 (53,336) | 778,792 | 161,428 | 4.8 | 83% |
| projection c=16 b=100 | 11.3 (27,145) | 13.1 (23,610) | 28,314 | 25,206 | 1.1 | 13% |
| projection c=64 b=1 | 1.0 (220,885) | 6.9 (47,277) | 576,251 | 135,000 | 4.3 | 77% |
| projection c=64 b=100 | 8.8 (25,075) | 16.8 (17,610) | 26,610 | 18,305 | 1.5 | 24% |

- **Single rows, newest events and aggregates over up to 250 rows:** RonDB has 4.4 to 5.0 times the peak for single rows, 1.9 to 3.7 times for the aggregates, and 2.4, 2.0 and 1.7 times for the newest 50, 100 and 250 events. At 128 clients its p99 is 1.0 to 2.6 ms, against 6.1 to 8.4 ms.
- **Aggregates over 500 and 1,000 rows:** 1.4 and 1.05 times the peak. Over 1,000 rows Lakebase has the lower p99 at 128 clients, 7.9 against 9.0 ms.
- **10,000 rows per request:** RonDB has 1.3 to 1.6 times the peak. At 128 clients Lakebase has the lower p99 without a filter, 85 against 246 ms, and by less than 1 ms when half of the rows count. RonDB has it when 1 or 10 percent do.
- **Batches of whole rows:** 1.3 to 1.7 times the peak. At 8 and 32 clients the p99 of RonDB is 38 to 75 percent lower, for 500 rows 7.6 against 15.2 ms and 11.3 against 28.4 ms. From 128 clients on Lakebase has it for 500 rows, 65 against 70 ms.
- **Lakebase is ahead** in peak throughput for the newest 500 events and for batches of 100 rows with 4 columns, by 7 and 3 percent.
- **The peaks have different latencies.** At its peak of 135,554 vectors/s Lakebase had a p99 of 73 ms, at 87,186/s one of 7.8 ms. RonDB had 10.5 ms at 596,882/s and 2.9 ms at 510,689/s. For large aggregates it is the other way round: over 10,000 rows RonDB had 730 ms at its peak, Lakebase 85 ms. `report.py` prints every level.

```bash
python report.py --levels 8,32,128,256,512,1024 rondb_aws98.jsonl lakebase_aws.jsonl
```

### What limits RonDB

- **Single rows:** the REST servers use about 90 percent of their CPUs at the peak, and the clients 77 to 83 percent.
- **The newest 50 and 100 events:** the REST servers and the data nodes use about 90 percent of their CPUs.
- **Batches** stop at 2.6 to 2.9 million rows/s, with 50 to 500 rows and with 4 to 64 columns. The data nodes use 51 to 57 percent of their CPUs there.
- **Aggregates over 500 rows or more**, with or without a filter: the clients use at most 13 percent of their CPUs and are not the limit.

## Limits of these results

- One run per level on each system. Differences of a few percent are within the variation between runs.
- RonDB and Lakebase were measured three days apart.
- The systems have different numbers of CPUs, 98 and about 16, and different processors.
- Lakebase was measured with one compute size and its default server settings, which cannot all be changed: shared buffers are about 1 GB at every size. The benchmark sets `plan_cache_mode = force_generic_plan` in its sessions.
- `hops` is measured with its default settings. It is a client over HTTP with JSON replies, `psycopg` one with a binary protocol.

## Running it

```bash
READS=vector,batch,projection,latest,aggregate,filter_aggregate,filter_latest

python load_rondb.py ddl --one-partition | mysql && python load_rondb.py load
python driver.py --system rondb --workloads $READS --out results/rondb.jsonl

python load_lakebase.py ddl | psql && python load_lakebase.py load && python load_lakebase.py prewarm
python driver.py --system lakebase --workloads $READS --out results/lakebase.jsonl
```

Without `--workloads` the driver also runs `insert`, which writes to the table that `FSBENCH_RONDB_INGEST` names (`fsbench_write.events` if unset). The loader does not create that table.

The servers and logins come from environment variables, which the docstrings of `backend_rondb.py` and `backend_lakebase.py` name. `fleet.py` runs a level from several machines, and takes `--workloads` too. `python driver.py --system fake` tries the driver without a server.
