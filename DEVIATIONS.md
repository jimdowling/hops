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
- **Two outputs with one name** are refused when the query is resolved. Hopsworks leaves them to the engine.
- **A selected feature that an aggregate neither groups by nor aggregates** is refused for every query. Hopsworks refuses it only for a feature view.
- **One filter condition that reads a collected or aggregated table and another table** is refused when the query is resolved. Hopsworks refuses it when the statement is generated, and only for a point-in-time query.
- **A required serving key whose name is taken** gets the prefix `<table>_<node number>_`. Hopsworks uses the feature group's id.
- **Join prefixes** may also hold upper case letters and start with an underscore.
- Not available: `as_of`, lookbacks, spines, `read`, `show`.

## Filters and literals

- **Values are checked against the column's type** and printed from the checked value: an integer must be an integer in the column's range, a decimal must fit precision and scale, a timestamp is a `datetime` or ISO text. Hopsworks prints every value that is not a string, date or timestamp as given (`FilterController.generateFilterNode`).
- **Strings** that hold a control character or a backslash, or are longer than 1,024 characters, are refused in every dialect. Hopsworks refuses the first two only for RonSQL.
- **`feature != None`** is `IS NOT NULL`. Hopsworks prints `<> NULL`, which is never true.
- **`isin([None])`** is `IS NULL`; an empty `isin` and a `like` on a column that is not a string are refused.
- **Timestamps** are printed in UTC without a zone, with milliseconds always and microseconds when present. A session that runs a generated statement must be in UTC.
- **Floats** are printed without an exponent for RonSQL, whose number literals have none. For DuckDB and Spark a float that needs more than 38 digits is printed with an exponent.
- **Identifiers** come only from the resolved schema. A name with a quote character or a control character, or longer than 64 bytes, is refused.

## Online serving

Hopsworks serves a view through the REST server's feature store calls, which read the view's definition from Hopsworks' own tables. hops reads plain tables: rows by primary key in one batch request, and RonSQL statements for collected and aggregated tables and for tables under a nested join. The statements are those of the backend (`PreparedStatementBuilder`), compared in the tests with its exported cases.

- **String filters** on a collected or aggregated table are refused online, as the backend's current code does; one of its older exported cases (`filter_like`) still expects such a statement.
- **A filter on a collected or aggregated table in a view with nested joins** is applied. The backend refuses the view.
- **A condition written on another table's query that reads a column of a collected or aggregated table** is refused online. The backend would apply it.
- **A collect needs an ordered index** on the entity key followed by the order column; without it the view is refused. The backend does not check.
- **A grouped statement for a batch** is used when the entity key is one column, and for a string key only when its collation is binary or case-sensitive, since the server groups `a` and `A` together under a case-insensitive collation while results are matched by exact value. Otherwise a batch is read with one statement per entity.
- **A key joined on a root column outside the root's primary key** may be left out of the entry and is then taken from the root's row. Hopsworks requires it in the entry.
- **A missing row** raises `MissingFeaturesError` unless `allow_missing` is given; with it, the features of that table are None. Join types do not drop vectors online, and a batch returns one vector per entry; Hopsworks drops an entry whose lookups all came back empty.
- **A feature that is a key column** has the entry's value even when the row is missing. An aggregate over no rows gives a count of 0 and None for the other functions; a collect gives an empty list.
- **A filter on a table read by primary key** is not applied online, as in Hopsworks. `scan_vectors` on a single filtered table is refused.
- **`scan_vectors(limit=)`** on a collect puts the smaller of the two limits into the statement.
- **`return_type="numpy"`** gives an object array when a value is not a number.
- **Errors** of a read are `EntryError` and `MissingFeaturesError`.
- Not available: `passed_features`, the async reads, `scan_vectors` over joined tables.

## Offline

- **What is read.** A mirror-mode table of lakeSync is read as it is. An append-mode table is read as the newest row of each primary key, without deleted keys. Point-in-time joins order by the declared event time over that relation. A row corrected later with an earlier event time is seen in its corrected form.
- **The limit** of a query is part of the statement. Hopsworks applies it in the client.
- **DuckDB identifiers** are printed with double quotes by the generator. Hopsworks prints backticks and rewrites them before execution.
- **Each read is pinned to a snapshot.** The newest snapshot of every table is looked up when a read starts and the statement reads the table at that snapshot, so every reference to a table in one statement sees the same rows. `training_snapshots` of a view keeps those of its last training read.
- **Event-time bounds** of a batch or training read are filters on the root's event time, from `start_time` inclusive to `end_time` exclusive, as in Hopsworks.
- **The window of an aggregate** in a read that is not point-in-time ends at the time of the read, printed as a timestamp literal. Aggregates are always cast to their output type, since a column of hops always has a type.
- **A LIKE pattern** is printed with the escape clause of the dialect (`ESCAPE '\'` for DuckDB, the doubled form for Spark).
- **A composite key in the row filter of a collect** is printed as `(a, b) IN (SELECT DISTINCT ...)`. Hopsworks prints `ROW(a, b)`.
- **Refused in a point-in-time query,** where Hopsworks prints a statement that does not run: a joined table without an event time under a nested join, and a filter of a joined table that reads another table's columns.
- **The rank form for Spark** refuses two different columns that would get one name in a WITH query and asks for a prefix; Hopsworks prints both. Where a nested chain stands beside plain joins, the chain is joined with INNER when any join of the chain is INNER, so that the result equals the ASOF form; Hopsworks takes the type of the last nested join.
- **The ASOF form** selects the features of the query only. Hopsworks also selects a filtered column of a nested table.
- **Training data is split in memory.** With a seed, the rows are first put in an order of their values, so the same rows give the same parts whatever order they were read in.
- **Collect and aggregate under a point-in-time join** use the plans of Hopsworks: a running window read through the point-in-time join, the timeline of the labels where the rank form joins on the entity key, and the windowed timeline for an aggregate with a window or a time-to-live. A statement with such an aggregate joined to the root takes the rank form in the DuckDB dialect too, as in Hopsworks. The statements are compared byte for byte with the backend's 23 expected files.
- **The window of an aggregate** in a point-in-time read holds the events from the label's time minus the window up to the label's time, both ends included, as in Hopsworks.
- **A time-to-live** is the table's `ttl_seconds` on its `ttl_column`. lakeSync by default does not copy the deletes of expired rows, so the offline table still holds them. In a point-in-time read a row of a collected or aggregated table counts for a root row at time t when its event time is in (t - ttl, t], as in Hopsworks. A time-to-live on a column other than the event time is refused there: a Hopsworks feature group expires by its event time only.
- **A collect or an aggregate that is not point-in-time** over a table with a time-to-live leaves out the rows whose time-to-live column is at or before the time of the read minus the time-to-live, in every read. Hopsworks adds this bound to the stored query of a feature view only, and on the event time.
- **A plain table with a time-to-live** is read whole offline, as in Hopsworks. The bound applies to collected and aggregated tables.
- **The start time of a read** whose root is collected or aggregated in a point-in-time query selects the root's rows after their windows are computed, so the first rows keep the events before it, as in Hopsworks. The end time filters the root's rows before they are collected or aggregated.

## Transformation functions

The decorator, the modes, the binding of inputs by argument name, aliases, drops, the default output names and the order of execution are those of Hopsworks.

- **On-demand functions** are given to the feature view. Hopsworks attaches them to feature groups. Their outputs follow the features of the vector.
- **Types.** Inputs are cast to the declared type of their feature and outputs to the declared return type, in every mode and in both reads. Hopsworks does so for arrow mode only.
- **Missing values.** A python function gets None for a missing value offline too, where Hopsworks gives NaN for a number. A NaN result is stored as missing in both reads.
- **A timestamp result** is UTC without a zone; Hopsworks gives it the zone of the process. `datetime.time` is not an output type.
- **In an online batch** only pandas functions are called once per vector. Hopsworks calls every function per vector as soon as one pandas function is attached.
- **`transform=False` and `transformed=False`** leave out the model-dependent functions only; on-demand features are always computed.
- **Inputs online** are taken from the request parameters, then the vector, then the entry. Offline a request parameter has to be a feature of the view, typically a training helper column; a helper column that a function reads is read for it.
- **Statistics** are computed locally from the training rows: count, nulls, min, max, sum, mean and sample standard deviation for numbers; the distinct count and up to 1,000 distinct values for integers, strings and booleans. There are no percentiles or histograms. They are kept on the view and in its file. A training read fits them, on the training part of a split, only when the view has none.
- **Refused when the view is made:** an input of a model-dependent function that is neither a feature nor an output of another function; an output with the name of a column its function does not read; an on-demand function that reads a label. A model-dependent function that reads a label runs only on data that holds the labels, as in Hopsworks.
- **A saved function** is its definition and the imports it uses. Loading a view executes that code, so a view file is to be trusted like code. A function that uses other names of its module, or variables of an enclosing function, cannot be saved.
- Not available: the built-in functions of Hopsworks (scalers, encoders, imputers), Spark, the process pool.
