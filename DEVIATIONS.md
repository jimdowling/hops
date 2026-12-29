# Where hops differs from Hopsworks

The query model and the SQL generation of this library are ported from the Hopsworks Python client and backend. For the same query over the same tables they give the same names, types and statements, except where this file says otherwise. Each entry names the rule on the Hopsworks side.

## Tables in place of feature groups

- A table is a RonDB table. Its name has no version, and names derived from it use the table name: `<table>_collect`, the automatic prefix `<table>_`.
- Column names are kept as RonDB spells them. Hopsworks lower-cases feature names.
- The event time of a table is declared when the table object is made; RonDB does not record it.
- Every table is online. The key layout rules of collect and aggregate (entity key first, order column last) therefore always apply.
- A feature has a name, a type, and whether it is part of the primary key or the event time. Default values, descriptions and fully qualified names do not exist.

## Queries

- **Joins:** inner and left. Right and full joins are refused.
- **Join keys in a point-in-time query.** Without `on`, the keys are the primary key columns both tables share, except a column that is the event time of its own table. With `on`, the event time of the joined table may be left out of its key. Hopsworks requires the whole primary key of the joined table (`QueryController.extractPrimaryKeysJoin`, `checkJoinOnIsPrimaryKey`). In hops a table has history only when the event time is in its key, so the Hopsworks rule would match a label only with a row of exactly its time.
- **A limit on a joined query** is refused. Hopsworks accepts and ignores it.
- **`right_on` without `left_on`** is refused. Hopsworks ignores `right_on`.
- **`on` together with `left_on` or `right_on`** is refused. Hopsworks takes `on` and ignores the others.
- **A column of the joined table named twice in the join keys** is refused. Hopsworks accepts it.
- **Two outputs with one name** are refused when the query is resolved. Hopsworks leaves them to the engine.
- **A selected feature that an aggregate neither groups by nor aggregates** is refused for every query. Hopsworks refuses it only for a feature view.
- **One filter condition that reads a collected or aggregated table and another table** is refused when the query is resolved. Hopsworks refuses it when the statement is generated, and only for a point-in-time query.
- **A required serving key whose name is taken** gets the prefix `<table>_<node number>_`, with a counter after the node number when that name is taken as well. Hopsworks uses the feature group's id.
- **A feature taken from a query** (`query["b_amount"]`) remembers its join. A filter binds a feature by its table, so where the table is joined more than once and the filter would read another join than the feature's, the query is refused: write the filter on the query of that join. Hopsworks binds it to the first join of the table.
- **The key of one aggregated feature** is kept to the letter; only the spaces around the commas of a list of features are dropped.
- **Join prefixes** may also hold upper case letters and start with an underscore.
- Not available: `as_of`, lookbacks, spines, `read`, `show`.

## Filters and literals

- **Values are checked against the column's type** and printed from the checked value: an integer must be an integer in the column's range, a decimal must fit precision and scale, a timestamp is a `datetime` or ISO text. An integer must also be in the range of the column itself (a tinyint takes -128 to 127, an unsigned column no negative number), and a decimal is printed without zeros after the column's scale: RonSQL refuses a statement with either. Hopsworks prints every value that is not a string, date or timestamp as given (`FilterController.generateFilterNode`).
- **Strings** that hold a control character or a backslash, or are longer than 1,024 characters, are refused in every dialect. Hopsworks refuses the first two only for RonSQL. The warehouse, the endpoint and the delegation mode of `hops.offline` are checked the same way. A serving key that is read by primary key is no literal and takes any string.
- **A quote in a string for Spark** is printed as `\'`. Hopsworks doubles it, which Spark reads as a quote from 4.1 on; Spark 3.5 and 4.0 read two literals there and join them without the quote.
- **`feature != None`** is `IS NOT NULL`. Hopsworks prints `<> NULL`, which is never true.
- **`isin([None])`** is `IS NULL`; an empty `isin` and a `like` on a column that is not a string are refused.
- **Timestamps** are printed in UTC without a zone. DuckDB and Spark get milliseconds always and microseconds when present. RonSQL gets the form the Hopsworks client writes: no fraction for a whole second, six digits otherwise, and a date as `'YYYY-MM-DD'`. A session that runs a generated statement must be in UTC.
- **Floats** are printed without an exponent for RonSQL, whose number literals have none. For DuckDB and Spark a float that needs more than 38 digits is printed with an exponent.
- **Identifiers** come only from the resolved schema. A name with a quote character, a control character or a character outside the Basic Multilingual Plane, or longer than 64 bytes, is refused.

## Online serving

Hopsworks serves a view through the REST server's feature store calls, which read the view's definition from Hopsworks' own tables. hops reads plain tables: rows by primary key in one batch request, and RonSQL statements for collected and aggregated tables and for tables under a nested join. The statements are those of the backend (`PreparedStatementBuilder`), compared in the tests with its exported cases.

- **String filters** on a collected or aggregated table are refused online, as the backend's current code does; one of its older exported cases (`filter_like`) still expects such a statement.
- **A filter on a collected or aggregated table in a view with nested joins** is applied. The backend refuses the view.
- **A condition written on another table's query that reads a column of a collected or aggregated table** is refused online. The backend would apply it.
- **A collect ordered by a string column** is served only when the column has a `_bin` collation. Under any other, RonSQL picks and orders the rows by the collation, and the client and the offline engines by code point.
- **The minimum or maximum of a string column** is served only when the column has a `_0900_bin` collation, for the same reason. The sum and the average of a YEAR column are refused, since RonSQL does not compute them.
- **A nested join** over columns that differ in type, length, precision, scale, character set or collation is refused, since RonSQL does not convert a value it joins on. What a declared schema leaves out is not compared.
- **A TEXT, BLOB or BIT column** cannot be collected, aggregated or read under a join online: RonSQL neither returns nor aggregates them, and the view is refused.
- **A collect needs an ordered index** on the entity key followed by the order column; without it the view is refused. The backend does not check.
- **A grouped statement for a batch,** one statement for many entities, is used only when the entity key is one column that is not a FLOAT and, for a string, has a `_0900_bin` collation. Otherwise a batch is read with one statement per entity, and each entity gets what the server counts for its key (`ann` and `ann ` are one visitor under `utf8mb4_bin`).
- **A key joined on a root column outside the root's primary key** may be left out of the entry and is then taken from the root's row. Hopsworks requires it in the entry.
- **A missing row** raises `MissingFeaturesError` unless `allow_missing` is given; with it, the features of that table are None. Join types do not drop vectors online, and a batch returns one vector per entry; Hopsworks drops an entry whose lookups all came back empty.
- **A feature that is a key column** has the entry's value even when the row is missing. An aggregate over no rows gives a count of 0 and None for the other functions; a collect gives an empty list.
- **Aggregates of a decimal column** are computed by RonSQL as doubles and printed at the column's scale, so a served sum, minimum, maximum or average is exact to about 15 significant digits. A collected decimal is exact, and so is the offline statement. The average of an integer column is served with four decimals, which is how RonSQL prints it, and read offline as a double.
- **A filter on a table read by primary key** is not applied online, as in Hopsworks. `scan_vectors` on a single filtered table is refused.
- **`scan_vectors(limit=)`** on a collect puts the smaller of the two limits into the statement.
- **`return_type="numpy"`** gives an array of numbers only when NumPy holds every value exactly; a value that is not a number, or a bigint beyond 2^53 beside a float, gives an object array.
- **`timeout`** bounds the requests of a read. Transformation functions and the conversion to the return type come after the last answer and are not bounded, and a read that sends nothing does not time out.
- **Errors** of a read are `EntryError` and `MissingFeaturesError`.
- **One client.** `external`, `force_rest_client`, `n_processes` and the arguments of `init_serving` that choose and configure clients have no effect. `force_sql_client` and `logging_data` are refused.
- **Passed features** replace what is read before missing rows are looked for, and a table whose features are all passed is not read and needs no key. A passed column of the root that another table is joined on is the key of that table, unless the entry gives one. A passed value that is no feature of a vector is an input of the transformation functions.
- **The async reads** run the read in a thread.
- Not available: `scan_vectors` over joined tables, `find_neighbors`.

## Feature views and training datasets

`tests/test_conformance.py` compares the names, arguments, order and defaults of the feature view and of the methods that make one with those of the Hopsworks client. What is added has a default: `offline=` and `transformed=` of training data, `dialect=` and `offline=` of `get_batch_query`, `timeout=` of the helper reads, `on_demand_functions=` and `online=` of `create_feature_view`.

- **Where they are kept.** Views, training dataset versions and transformation functions are kept in a directory, the `registry` of the connection. Without one a view and its versions are in the program that made it, and the methods that get a view raise an error.
- **A view does not change** but for its description. The properties that Hopsworks lets be set, such as `labels` and `query`, are read-only.
- **Services of Hopsworks.** Tags, keywords, alerts, monitoring, scheduled statistics, feature logging, models, deployments and provenance raise `NotSupportedError`, as do spines and lookbacks.
- **`create_training_data` and the like** write the files before they return, and give None where Hopsworks gives a job. They write one Parquet, CSV or TSV file for each split. `coalesce`, `write_options` and `read_options` have no effect, and `storage_connector` and `data_source` are refused: `location` is a directory or a URI of pyarrow.
- **A version in memory is read again at its snapshots,** those of the first read of every table. When one has expired the getter raises `SnapshotError`.
- **The number of a deleted version** is not given to another one, so that a version always means the same statistics. A saved view keeps the last number given out. One that was saved serving a version deleted since has no statistics until `init_serving` chooses another.
- **A random split without a seed** is given one, which the version records, so that it can be read again.
- **Sizes with a start or an end time only** split the rows between the two times at random. Hopsworks makes two time ranges that overlap.
- **`transformation_context` is not recorded** with a version. A getter for a version in memory needs the same one for the same values.
- **Batch data without a version chosen** uses the statistics of version 1, with a warning, as `init_serving()` does. Hopsworks raises.
- **Batch data** never returns a label, also not one that is a key or an event time that was asked for.
- **Statistics set by hand** with `view.statistics` or `fit_statistics` are used by every read, of training data too, until `init_serving` chooses a version. `init_batch_scoring` chooses for batch data alone.
- **`get_training_dataset_statistics`** computes the statistics after transformation when it is called. Those before transformation are of the features whose statistics a function reads.
- **Names of keys and event times** that the query does not select are `<database>_<table>_<column>`, where Hopsworks has `<feature store>_<group>_<version>_<column>`.
- **`dataframe_type="python"`** gives None for a missing value, and `"numpy"` an array of objects when a bigint beyond 2^53 stands beside a float or a missing value. In a pandas DataFrame such a column with a missing value has the type `Int64`. Hopsworks gives NaN and a rounded number.
- **`dataframe_type="arrow"`** gives pyarrow Tables. There is no Spark.

## Offline

- **What is read.** A mirror-mode table of lakeSync is read as it is. An append-mode table is read as the newest row of each primary key, without deleted keys. Point-in-time joins order by the declared event time over that relation. A row corrected later with an earlier event time is seen in its corrected form.
- **The limit** of a query is part of the statement. Hopsworks applies it in the client. Training data of a query with a limit is refused: which rows a limit keeps is not the same in two reads.
- **String keys** under a collation in which two different strings can be equal, every one but the `_0900_bin` ones, are refused where a statement joins on them, collects or aggregates by them, or ranks the changes of an append-mode table by them. Hopsworks compares the characters. A column whose collation is not known is accepted.
- **A delete that lakeSync did not capture** is not seen: after a gap in the capture of an append-mode table the deleted row is still read.
- **DuckDB identifiers** are printed with double quotes by the generator. Hopsworks prints backticks and rewrites them before execution.
- **Each read is pinned to a snapshot.** The newest snapshot of every table is looked up when a read starts and the statement reads the table at that snapshot, so every reference to a table in one statement sees the same rows. A training dataset version records those of its read. A table that has no snapshot when the read starts is read as no rows. RonDB tables that are mapped to one Iceberg table are read at one snapshot.
- **A key that can be NULL** is compared with the engine's own operator for it, `IS NOT DISTINCT FROM` in DuckDB and `<=>` in Spark, where a windowed aggregate is joined back to its labels. Hopsworks prints `a = b OR a IS NULL AND b IS NULL`, which both engines test row by row after they have joined on the row number alone: 16,000 entities with five labels each took 13 s in DuckDB and take 0.8 s.
- **A plain join beside a windowed aggregate** is an ASOF join in DuckDB, which picks the newest row itself. Hopsworks joins on the range of event times and ranks the pairs, in DuckDB as in Spark, and that pairs every label with every older row of its entity: with 16,000 labels and rows of one entity the read took 95 seconds, and takes 0.15. Rows with the same event time: the ASOF join gives one of them, the rank all.
- **Parts of a time split that overlap** are refused: a part cannot start before the part before it ends. Hopsworks accepts it, and the rows between the two times are in both parts.
- **Event-time bounds** of a batch or training read are filters on the root's event time, from `start_time` inclusive to `end_time` exclusive, as in Hopsworks.
- **The window of an aggregate** in a read that is not point-in-time is counted back from the time of the read, printed as a timestamp literal, and has no upper bound, as online and in Hopsworks: a row with a later event time counts. Aggregates are always cast to their output type, since a column of hops always has a type.
- **A bound on an event time that is a number of milliseconds** is rounded up when it has a fraction of one, for the start and for the end; Hopsworks takes whole milliseconds. On a DATE event time a bound counts by its day, as in Hopsworks: the day of the start is read, the day of the end is not.
- **A LIKE pattern** is printed with the escape clause of the dialect (`ESCAPE '\'` for DuckDB, the doubled form for Spark).
- **A composite key in the row filter of a collect** is printed as `(a, b) IN (SELECT DISTINCT ...)`. Hopsworks prints `ROW(a, b)`.
- **Refused in a point-in-time query,** where Hopsworks prints a statement that does not run: a joined table without an event time under a nested join, and a filter of a joined table that reads another table's columns.
- **Refused by an offline read,** where Hopsworks prints a statement: an output of a collect or an aggregate with the name of a key column of its table (two columns of one name); a filter written on one table's query that reads a column of another table that is collected or aggregated; in a point-in-time read, an aggregate with a window or a time-to-live joined on a string to a column that is not a string, where the windowed timeline counts an event once per label key the join casts to its key (`'1'` and `'01'`), or on two number types without a type that holds the values of both exactly, as BIGINT and DOUBLE, where two labels could become one.
- **Ties.** Where several rows of a joined table have the newest event time for a row of the query, the ASOF form returns one of them and the rank form all of them, as in Hopsworks. A join with keys, and every join onto a collect or an aggregate, covers the joined table's primary key apart from its event time and has no such rows; a join without keys can.
- **Spark statements are for Spark 4.** An apostrophe in a string is doubled, as Hopsworks prints it; Spark 3 reads that as two adjacent strings and drops the apostrophe.
- **The rank form for Spark** refuses two different columns that would get one name in a WITH query and asks for a prefix; Hopsworks prints both. Where a nested chain stands beside plain joins, the chain is joined with INNER when any join of the chain is INNER, so that the result equals the ASOF form; Hopsworks takes the type of the last nested join.
- **The ASOF form** selects the features of the query only. Hopsworks also selects a filtered column of a nested table.
- **Training data is split at random in memory.** The rows are first put in an order of their features, keys and event times, so the same rows and seed give the same parts whatever order they were read in and whichever columns are returned.
- **Collect and aggregate under a point-in-time join** use the plans of Hopsworks: a running window read through the point-in-time join, the timeline of the labels where the rank form joins on the entity key, and the windowed timeline for an aggregate with a window or a time-to-live. A statement with such an aggregate joined to the root takes the rank form in the DuckDB dialect too, as in Hopsworks. The statements are compared byte for byte with the backend's 23 expected files.
- **The windowed timeline** computes its buckets in floating point, as Hopsworks prints them. That is exact for event times within 2^53 microseconds of the epoch, the years 1684 to 2255.
- **The window of an aggregate** in a point-in-time read holds the events from the label's time minus the window up to the label's time, both ends included, as in Hopsworks.
- **A time-to-live** is the table's `ttl_seconds` on its `ttl_column`. lakeSync by default does not copy the deletes of expired rows, so the offline table still holds them. In a point-in-time read a row of a collected or aggregated table counts for a root row at time t when its event time is in (t - ttl, t], as in Hopsworks. A time-to-live on a column other than the event time is refused there: a Hopsworks feature group expires by its event time only.
- **A collect or an aggregate that is not point-in-time** over a table with a time-to-live leaves out the rows whose time-to-live column is at or before the time of the read minus the time-to-live, in every read. A row whose time-to-live column is NULL never expires in RonDB and is kept. Hopsworks adds this bound to the stored query of a feature view only, and on the event time.
- **A plain table with a time-to-live** is read whole offline, as in Hopsworks. The bound applies to collected and aggregated tables.
- **The start time of a read** whose root is collected or aggregated in a point-in-time query selects the root's rows after their windows are computed, so the first rows keep the events before it, as in Hopsworks. The end time filters the root's rows before they are collected or aggregated.

## Transformation functions

The decorator, the modes, the binding of inputs by argument name, aliases, drops, the default output names and the order of execution are those of Hopsworks.

- **On-demand functions** are given to the feature view. Hopsworks attaches them to feature groups. Their outputs follow the features of the vector.
- **Types.** Inputs are cast to the declared type of their feature and outputs to the declared return type, in every mode and in both reads. Hopsworks does so for arrow mode only.
- **Missing values.** A python function gets None for a missing value offline too, where Hopsworks gives NaN for a number. A NaN result is stored as missing in both reads.
- **A pandas function** gets integers and booleans that have a missing value among them in a nullable dtype (`Int64`, `boolean`), so that integers stay exact and one vector and a table compute with the same numbers. Hopsworks passes float64 offline and an object Series online.
- **A timestamp result** is UTC without a zone; Hopsworks gives it the zone of the process. `datetime.time` is not an output type.
- **In an online batch** only pandas functions are called once per vector. Hopsworks calls every function per vector as soon as one pandas function is attached.
- **`transformed=False`** leaves out the model-dependent functions only; on-demand features are always computed offline. Online, `on_demand_features=False` with `transform=False` leaves them out too, as in Hopsworks.
- **Inputs online** are taken from the request parameters, then the vector, then the passed features that are no feature of a vector, then the entry. Offline a request parameter has to be a feature of the view, typically a training helper column; a helper column that a function reads is read for it.
- **Statistics** are computed locally from the training rows, the sum, the mean and the standard deviation of integers without rounding the values first: count, nulls, min, max, sum, mean and sample standard deviation for numbers; the distinct count and up to 1,000 distinct values for integers, strings and booleans, with their counts as a histogram; and 99 percentiles for numbers. Each training read computes them, on the training part of a split, for the version it makes.
- **Refused when the view is made:** an input of a model-dependent function that is neither a feature nor an output of another function; an output with the name of a column its function does not read; an on-demand function that reads a label; two functions that read the statistics of one name, one before a function replaces that column and one after (statistics are kept by name: give the replacement another name with `alias()`; Hopsworks fits the statistics of a name once and gives them to both). A model-dependent function that reads a label runs only on data that holds the labels, as in Hopsworks.
- **A saved function** is its definition and the imports it uses, written as the names are bound when the view is saved. Loading a view executes those imports and that definition and refuses a file whose function source holds anything else, so a view file is to be trusted like code. A function that uses other names of its module, or variables of an enclosing function, cannot be saved.
- **The built-in functions** are those of Hopsworks, compared with them in the tests. `one_hot_encoder` has its outputs once there is a training dataset version.
- **The context of a call** replaces the one set on a function; the two are not merged.
- Not available: Spark, the process pool.
