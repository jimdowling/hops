# Feature store benchmark: RonDB and Databricks Lakebase

Online feature store requests, measured on RonDB through the `hops` library and on Databricks Lakebase (Postgres 17) through `psycopg`. Run on 2026-12-26. Every measured level is a line of JSON in `results/`; `report.py` prints them as a table.

## Summary

**Same price ($3.92 per hour for RonDB, $4.42 for Lakebase; AWS on-demand and Databricks list prices).** Two copies of the data on RonDB, one on Lakebase.

- The workloads are 28 different ones. RonDB has the higher peak throughput in 26: 2.7 times for single vectors, 1.9 to 3.9 times for aggregates over up to 250 rows, 1.3 to 1.6 times for batches of whole rows. Lakebase is 5 to 7 percent ahead in the other two.
- At 128 clients RonDB has the lower p99 in 24 of 28 workloads. A single vector takes 1.2 ms, against 7.7 ms. At 256 clients it has the lower p99 in 18 of 28, at 512 clients in 14 of the 25 measured on both. With each system at its own peak, RonDB has it in 10 of 28.
- Lakebase has the lower p99 at 128 clients for aggregates over 1,000 and 10,000 rows, and for those with a filter that half of the rows pass.
- RonDB uses 98 vCPUs, Lakebase about 16. Per vCPU RonDB reaches 15 to 64 percent of the peak throughput of Lakebase, per dollar 1.1 to 4.4 times. These results do not show which is faster on equal hardware.

## Workloads

`customer_features` has 1,000,000 rows with 64 features (40 doubles, 16 bigints, 8 strings). `events` has 2,000 customers with 10,000 events each. `datagen.py` computes every row from its number, so both systems hold the same data, and the first reply of every workload is compared with it.

| Workload | Request |
|---|---|
| `vector` | The 64 features of one customer |
| `batch` | The 64 features of `b` customers in one call. `hops` sends at most 256 rows per HTTP request, so `b=500` is two requests. They went one after the other in the version measured here |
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

The nearest RonDB setup below the list price of a Lakebase compute of 64 CU, both in one availability zone of AWS us-west-2. 2026-12-26.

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
| Clients | Six c8g.4xlarge | The same six |

- The prices are on-demand list prices of the region on the day of the run. They leave out storage, network traffic and the clients. The price of Lakebase includes its machines. Promotions and reservations are left out on both sides.
- The setup spends its money on more and cheaper vCPUs: 6 times as many as Lakebase. The 98 include the REST servers, the management server and MySQL.
- The documentation of Lakebase gives 2 GB of memory per capacity unit and no CPU count. CPU-bound queries stopped scaling at 4, 8 and 16 connections with 16, 32 and 64 CU, so a unit is taken as 0.25 vCPU. The 16 vCPUs of Lakebase, and every figure per vCPU, rest on this estimate.
- 1,000,000 customers and 20,000,000 events. `events` has 4 partitions by `customer_id`. All of it was in memory on both systems.
- 3 seconds of warm-up and 10 measured seconds per level, with 8, 32, 128, 256, 512, 1,024 and 2,048 clients. A workload stops when more clients no longer raise its rate. No request failed.
- A `SELECT 1` on Lakebase took 1.8 ms (median) from the zone of the clients, the lowest of the zones tried.

p99 in ms and, in brackets, requests per second. `projection c=64` sends the same requests as `vector` (`b=1`) and `batch b=100` (`b=100`). It is a second measurement of them and is left out of the counts in the summary.

| Workload | RonDB, 128 clients | Lakebase, 128 clients | RonDB peak requests/s | Lakebase peak requests/s | Ratio of the peaks | RonDB peak with a fifth REST server |
|---|---|---|---|---|---|---|
| vector | 1.2 (177,998) | 7.7 (45,800) | 362,651 | 135,554 | 2.7 | 364,873 |
| batch b=50 | 5.3 (37,030) | 11.2 (26,671) | 51,104 | 31,156 | 1.6 | 50,220 |
| batch b=100 | 9.8 (20,989) | 15.9 (18,053) | 25,498 | 18,214 | 1.4 | 25,361 |
| batch b=250 | 22.4 (9,369) | 34.4 (8,055) | 10,672 | 8,138 | 1.3 | 10,510 |
| batch b=500 | 42.9 (4,627) | 64.7 (4,215) | 5,370 | 4,227 | 1.3 | 5,330 |
| latest n=50 | 1.3 (141,091) | 6.2 (49,582) | 303,626 | 127,222 | 2.4 | 326,859 |
| latest n=100 | 1.6 (106,492) | 7.3 (45,455) | 202,102 | 105,544 | 1.9 | 221,767 |
| latest n=250 | 2.6 (63,833) | 8.4 (39,690) | 105,748 | 70,230 | 1.5 | 109,761 |
| latest n=500 | 6.8 (30,848) | 9.3 (33,091) | 43,811 | 46,741 | 0.9 | 43,802 |
| aggregate n=50 | 1.1 (185,366) | 6.1 (53,447) | 542,884 | 138,683 | 3.9 | 656,980 |
| aggregate n=100 | 1.2 (167,595) | 8.4 (45,831) | 411,541 | 123,920 | 3.3 | 417,189 |
| aggregate n=250 | 2.4 (116,277) | 7.2 (48,968) | 191,758 | 100,053 | 1.9 | 191,704 |
| aggregate n=500 | 4.9 (70,003) | 7.5 (48,147) | 108,168 | 75,113 | 1.4 | 106,008 |
| aggregate n=1000 | 9.2 (40,591) | 7.9 (41,712) | 56,451 | 51,461 | 1.1 | 54,558 |
| aggregate n=10000 | 150.8 (4,990) | 84.6 (4,535) | 5,836 | 4,535 | 1.3 | 5,787 |
| filter_aggregate n=1000 pct=1 | 5.0 (64,812) | 6.8 (46,374) | 83,719 | 60,082 | 1.4 | 82,888 |
| filter_aggregate n=1000 pct=10 | 5.4 (61,067) | 6.4 (47,548) | 77,077 | 59,669 | 1.3 | 77,211 |
| filter_aggregate n=1000 pct=50 | 7.5 (48,349) | 6.5 (45,818) | 67,759 | 52,434 | 1.3 | 65,299 |
| filter_aggregate n=10000 pct=1 | 55.9 (8,572) | 71.9 (5,194) | 9,252 | 5,194 | 1.8 | 8,992 |
| filter_aggregate n=10000 pct=10 | 69.4 (7,980) | 75.0 (5,065) | 8,684 | 5,065 | 1.7 | 8,667 |
| filter_aggregate n=10000 pct=50 | 105.3 (6,074) | 82.8 (4,625) | 6,805 | 4,625 | 1.5 | 6,795 |
| filter_latest pct=1 | 54.0 (8,648) | 67.2 (5,363) | 9,291 | 5,363 | 1.7 | 9,159 |
| filter_latest pct=10 | 5.5 (54,787) | 7.2 (42,054) | 68,376 | 53,301 | 1.3 | 72,454 |
| filter_latest pct=50 | 1.8 (102,264) | 7.0 (47,848) | 199,169 | 91,643 | 2.2 | 205,001 |
| projection c=4 b=1 | 1.1 (195,388) | 7.3 (47,980) | 454,301 | 169,583 | 2.7 | 461,925 |
| projection c=4 b=100 | 8.6 (27,354) | 9.6 (28,990) | 28,216 | 29,538 | 1.0 | 28,434 |
| projection c=16 b=1 | 1.2 (191,755) | 6.5 (53,336) | 431,704 | 161,428 | 2.7 | 435,857 |
| projection c=16 b=100 | 7.4 (27,166) | 13.1 (23,610) | 28,138 | 25,206 | 1.1 | 27,627 |
| projection c=64 b=1 | 1.2 (173,460) | 6.9 (47,277) | 359,849 | 135,000 | 2.7 | 364,594 |
| projection c=64 b=100 | 9.8 (20,908) | 16.8 (17,610) | 25,656 | 18,305 | 1.4 | 25,175 |

- **Key reads, newest events and aggregates over up to 250 rows:** RonDB has 1.9 to 3.9 times the peak for single vectors, aggregates and the newest 50 and 100 events, and 1.5 times for the newest 250. At 128 clients its p99 is 1.1 to 2.6 ms, against 6.1 to 8.4 ms.
- **Aggregates over 500 and 1,000 rows:** 1.4 and 1.1 times the peak. Over 1,000 rows Lakebase has the lower p99 at 128 clients, 7.9 against 9.2 ms.
- **10,000 rows per request:** RonDB has 1.3 to 1.8 times the peak. Lakebase has the lower p99 at 128 clients when all or half of the rows count, 85 against 151 ms without a filter. RonDB has it when 1 or 10 percent do.
- **Batches of whole rows:** 1.3 to 1.6 times the peak. RonDB has the lower p99 from 32 to 512 clients at every level measured on both. At 8 clients Lakebase has it for 250 and 500 rows, 9.5 against 11.8 ms and 15.2 against 23.3 ms. At its peak RonDB has a p99 of 47 ms for 100 rows and 541 ms for 500, Lakebase 34 and 129 ms, with fewer clients. The clients used 85 to 92 percent of their CPUs there, so the servers were not at their limit: see [Where the client is the limit](#where-the-client-is-the-limit).
- **Lakebase is ahead** in peak throughput for the newest 500 events and for batches of 100 rows with 4 columns, by 7 and 5 percent.
- **The peaks have different latencies.** At its peak of 135,554 vectors/s Lakebase had a p99 of 73 ms, at 87,186/s one of 7.8 ms. RonDB had 3.4 ms at 362,651/s. For aggregates over 100 rows or more it is the other way round: over 10,000 rows RonDB had 795 ms at its peak, Lakebase 85 ms. `report.py` prints every level.
- **A fifth REST server** ($4.56 per hour, 114 vCPUs) raises the peaks of the newest events by up to 10 percent and that of aggregates over 50 rows by 21 percent. Elsewhere the difference is within the variation between runs: large aggregates are limited by the data nodes, vectors by the clients.

```bash
python report.py --levels 8,32,128,256,512,1024 rondb_aws98.jsonl lakebase_aws.jsonl
```

### What the client costs

The first run used an earlier `hops` and a fifth REST server. In batches of whole rows its clients used 92 percent of their CPUs while the REST servers used 30 percent. `hops` now decodes a reply straight into the values of its columns, which takes 2.5 ms of CPU instead of 4.7 ms for 100 rows of 64 features. Peak batches per second:

| Rows per batch | `hops` before | `hops` after | Lakebase |
|---|---|---|---|
| 50 | 31,701 | 50,220 | 31,156 |
| 100 | 16,026 | 25,361 | 18,214 |
| 250 | 6,728 | 10,510 | 8,138 |
| 500 | 3,377 | 5,330 | 4,227 |

Single vectors rose from 332,194 to 364,873/s. In the column with a fifth REST server, `aggregate`, `filter_aggregate` and `filter_latest` are from the first run and the others from the second.

### Where the client is the limit

`client_cpu` in the results says how much of the 96 vCPUs of the six client machines the RonDB runs used at their peak:

| Workload | Client CPU at the peak |
|---|---|
| latest n=50, 100 and 250, filter_latest pct=50 | 93 to 97% |
| batches of 50 to 500 whole rows | 88 to 91% |
| vector, projection b=1 | 80 to 85% |
| latest n=500 | 73% |
| aggregate n=50, n=100 | 70%, 52% |
| projection b=100 with c=16, c=4 | 40%, 26% |
| filter_latest pct=10 | 28% |
| aggregate n=250 and more, all filter_aggregate, filter_latest pct=1 | 1 to 22% |

In the first three lines the clients were at or near their limit, so those peaks are lower bounds of what the servers can do. In the last three the client is not the limit. Lakebase runs used at most 14% of the client CPUs.

`hops` has been changed since, and **the tables above have not been measured again**. It reads a reply in one pass, makes the vectors of a view over one table without a dict per row, and sends the requests of a batch above 256 rows at the same time. CPU time of the client per request before and after, on one core of an x86_64 laptop against a local server that sends stored replies over TLS (lowest of three runs):

| Request | Before, us | After, us | Ratio |
|---|---|---|---|
| vector | 151 | 61 | 2.5 |
| projection c=4 b=1 | 91 | 34 | 2.7 |
| projection c=4 b=100 | 626 | 173 | 3.6 |
| batch b=50 | 1,216 | 327 | 3.7 |
| batch b=100 | 2,217 | 595 | 3.7 |
| batch b=250 | 5,745 | 1,402 | 4.1 |
| batch b=500 | 11,096 | 3,088 | 3.6 |
| latest n=50 | 141 | 85 | 1.7 |
| latest n=100 | 247 | 116 | 2.1 |
| latest n=500 | 1,022 | 364 | 2.8 |
| aggregate n=50 | 61 | 50 | 1.2 |

These are times of the client alone. They do not say what throughput the servers then reach.

### Partitions

The same events partitioned by their whole primary key (`spread`, 16 partitions), with five REST servers:

| Workload | One partition: 32 clients | 128 clients | Spread: 32 clients | 128 clients |
|---|---|---|---|---|
| aggregate n=50 | 0.9 (63,703) | 1.1 (191,883) | 0.9 (57,270) | 1.3 (154,905) |
| aggregate n=1000 | 3.6 (23,970) | 8.7 (41,830) | 1.5 (34,589) | 10.7 (35,135) |
| aggregate n=10000 | 30.7 (3,142) | 134.4 (5,117) | 13.7 (5,253) | 101.9 (2,512) |
| latest n=100 | 1.3 (32,698) | 1.6 (106,740) | 2.5 (20,554) | 26.1 (20,976) |
| filter_latest pct=1 | 16.0 (5,387) | 54.8 (8,647) | 8.6 (8,790) | 102.9 (4,936) |

Spreading helps aggregates over 10,000 rows at low concurrency. It costs the newest events most: every request asks all partitions. Partition by an id that the tables share (`customer_id`, `merchant_id`) when requests read the newest events of an entity. The id has to be part of every primary key.

## Threads and CPUs of the data nodes

RonDB has threads for transactions (`tc`), data (`ldm`), receiving, sending, and file I/O, which `ThreadConfig` counts and binds to CPUs.

Each data node has a machine with 16 vCPUs to itself, in the AWS setup with five REST servers. The automatic configuration makes 8 `ldm`, 4 `tc`, 2 receive, 1 send and 1 main thread. One run each, p99 in ms (requests/s):

| Workload | Clients | Automatic | 2 send, 2 receive | 2 send, 3 receive | 15 combined |
|---|---|---|---|---|---|
| projection c=4 b=100 | 256 | 24.1 (28,368) | 20.1 (28,552) | 20.7 (29,082) | 45.6 (24,890) |
| batch b=100 | 256 | 20.5 (25,198) | 20.3 (25,691) | 20.4 (25,986) | 28.6 (22,829) |
| vector | 512 | 3.4 (364,659) | 3.4 (365,821) | 3.4 (366,158) | 3.4 (364,361) |
| latest n=100 | 256 | 2.1 (182,616) | 2.1 (182,318) | 2.1 (180,030) | 2.3 (179,284) |
| aggregate n=50 | 512 | 1.5 (526,664) | 1.5 (515,870) | 1.5 (513,228) | 1.7 (521,600) |
| aggregate n=1000 | 256 | 12.6 (55,098) | 11.4 (53,298) | 13.2 (54,197) | 36.4 (44,358) |
| aggregate n=10000 | 128 | 113.7 (5,188) | 61.7 (5,548) | 83.2 (5,724) | 110.5 (5,126) |

The first three are within 4 percent of the automatic configuration in throughput, except for aggregates over 10,000 rows. There two send threads are 6.9 percent faster, and with three receive threads 10.3 percent, with a p99 of 62 and 83 ms against 114 ms. Combined threads, which receive, coordinate and read, are 9 to 19 percent slower in batches and in aggregates over 1,000 rows. The automatic configuration is the one to use, unless aggregates over 10,000 rows are most of the load: then try two send threads. With one run each, the gain is not certain.

```bash
python report.py --levels 128,256,512 rondb_aws_threads.jsonl
```

In batches of 100 rows with 4 columns the `ldm`, `tc` and receive threads were executing 80 to 95 percent of the time while the machine used 57 percent of its CPUs. The send thread was at 45 percent. What the threads wait for is not known.

## Limits of these results

- One run per level on each system. Differences of a few percent are within the variation between runs.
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
