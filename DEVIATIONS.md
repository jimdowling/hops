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

## Offline

- **What is read.** A mirror-mode table of lakeSync is read as it is. An append-mode table is read as the newest row of each primary key, without deleted keys. Point-in-time joins order by the declared event time over that relation. A row corrected later with an earlier event time is seen in its corrected form.
- **The limit** of a query is part of the statement. Hopsworks applies it in the client.
- **DuckDB identifiers** are printed with double quotes by the generator. Hopsworks prints backticks and rewrites them before execution.
