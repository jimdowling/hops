// Copyright 2026 Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

//! The calls of the REST server: what is sent for each and what its reply means.
//!
//! Rows go to the server as operations of a batch request, each naming its table, so one request
//! can address several tables. A call with many rows is split into requests of bounded size;
//! every row is encoded once before the first request, so that a row that cannot be sent stops
//! the call while nothing has been written.
//!
//! The server cannot write NULL: it refuses a null value in a request. A null cell is therefore
//! left out of its row, which gives a new row the column's default and leaves a stored row's
//! column as it is. A caller for whom that is not what a null means asks for an error instead.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;
use std::time::{Duration, Instant};

use arrow::array::RecordBatch;
use serde::Deserialize;
use serde_json::Value;
use serde_json::value::RawValue;

use crate::client::{Client, Failure, Method};
use crate::convert::{self, Cells, Column, Encoder, Kind, Object, Row, json_string};
use crate::reply::{self, KindOf};

/// Further attempts of a read that could not connect.
const READ_RETRIES: u32 = 2;
const RETRY_PAUSE: Duration = Duration::from_millis(200);

/// Bytes of a batch request around its operations: `{"operations":[` and `]}`.
const ENVELOPE: usize = 17;

/// Longest text of an error reply kept in a message.
const MESSAGE_LIMIT: usize = 500;

#[derive(Debug, PartialEq)]
pub enum Error {
    /// What the caller gave cannot be sent. Nothing was sent.
    Invalid(String),
    /// The server could not be reached, or did not answer a read. Nothing was changed by this
    /// request.
    Unavailable(String),
    /// A write was sent and no usable reply came: it may or may not have been applied.
    UnknownOutcome(String),
    /// The server's certificate was not accepted. Nothing was sent, and the same call fails
    /// the same way until the certificate or the client's configuration changes.
    NotTrusted(String),
    /// A write failed with a status that means "try again later", but rows of the call are
    /// written or may be, so it cannot be sent again as it is. `failed` as in `Status`.
    Partial {
        status: u16,
        message: String,
        failed: Vec<(usize, u16)>,
    },
    /// The caller's interrupt check stopped the wait for a reply. With `write`, to a write:
    /// it may or may not have been applied.
    Interrupted { write: bool },
    /// The server answered with `status`. `failed` holds the position and status of each row
    /// that failed in a batch that was accepted as a whole, and is empty otherwise.
    Status {
        status: u16,
        message: String,
        failed: Vec<(usize, u16)>,
    },
}

/// A table as far as its rows' conversion needs it.
#[derive(Clone, Debug)]
pub struct Table {
    pub database: String,
    pub name: String,
    pub columns: Vec<Column>,
    pub primary_key: Vec<String>,
    /// Where each column is in `columns`: a read looks every column up by name, twice.
    places: HashMap<String, usize>,
}

impl Table {
    pub fn new(
        database: String,
        name: String,
        columns: Vec<Column>,
        primary_key: Vec<String>,
    ) -> Table {
        let mut places = HashMap::with_capacity(columns.len());
        for (at, column) in columns.iter().enumerate() {
            places.entry(column.name.clone()).or_insert(at);
        }
        Table {
            database,
            name,
            columns,
            primary_key,
            places,
        }
    }

    fn column(&self, name: &str) -> Result<&Column, Error> {
        self.places
            .get(name)
            .map(|at| &self.columns[*at])
            .ok_or_else(|| {
                Error::Invalid(format!(
                    "{}.{} has no column '{name}'",
                    self.database, self.name
                ))
            })
    }

    /// The kind of a column, None for a name the table does not have.
    pub fn kind(&self, name: &str) -> Option<&Kind> {
        self.places.get(name).map(|at| &self.columns[*at].kind)
    }

    /// `database/table/operation`, the address of an operation inside a batch request.
    fn relative_url(&self, operation: &str) -> Result<String, Error> {
        addressable(&self.database, &self.name)?;
        Ok(format!("{}/{}/{operation}", self.database, self.name))
    }
}

/// A batch request addresses a table as `database/table`, which a slash in a name would break.
fn addressable(database: &str, table: &str) -> Result<(), Error> {
    match [database, table]
        .iter()
        .find(|name| name.is_empty() || name.contains('/'))
    {
        Some(name) => Err(Error::Invalid(format!(
            "'{name}' cannot be addressed: a database or table name is not empty and holds no \
             slash"
        ))),
        None => Ok(()),
    }
}

/// The path of a call on one table, each name percent-encoded.
fn path(database: &str, table: &str, operation: &str) -> Result<String, Error> {
    addressable(database, table)?;
    let segment = |name: &str| {
        name.bytes()
            .map(|byte| match byte {
                b'-' | b'.' | b'_' | b'~' | b'$' => char::from(byte).to_string(),
                _ if byte.is_ascii_alphanumeric() => char::from(byte).to_string(),
                _ => format!("%{byte:02X}"),
            })
            .collect::<String>()
    };
    Ok(format!(
        "/{}/{}/{operation}",
        segment(database),
        segment(table)
    ))
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Write {
    /// Fails with 409 for a row that exists.
    Insert,
    /// Inserts, or overwrites the given columns of a row that exists.
    Upsert,
    /// Fails with 404 for a row that does not exist.
    Update,
    /// Appends to a ring buffer table. The key is the ring's: the primary key without the slot.
    Append,
}

impl Write {
    fn operation(self) -> &'static str {
        match self {
            Write::Insert => "pk-insert",
            Write::Upsert => "pk-write",
            Write::Update => "pk-update",
            Write::Append => "ring-append",
        }
    }
}

/// Keys to read from one table, as the rows of `keys`.
pub struct Read<'a> {
    pub table: &'a Table,
    pub keys: &'a RecordBatch,
    /// Columns to read, none of them a key column; `None` reads whole rows.
    pub columns: Option<&'a [String]>,
}

/// Rows of one reply.
#[derive(Debug)]
pub enum Found {
    /// The reply, which holds the text of the fields, and what was read in it.
    Quick(Arc<String>, reply::Rows),
    Cells(Vec<Option<Cells>>),
}

/// The rows of the replies to one read as a RecordBatch of `columns`: a row per key or per row
/// of the result, all null for a key without a row.
pub fn found_batch(
    found: Vec<Found>,
    columns: &[(String, Option<Kind>)],
) -> Result<RecordBatch, Error> {
    let count = found
        .iter()
        .map(|found| match found {
            Found::Quick(_, rows) => rows.found.len(),
            Found::Cells(rows) => rows.len(),
        })
        .sum();
    let mut gathered = convert::Gathered::new(columns, count);
    for found in found {
        match found {
            Found::Cells(rows) => {
                for row in rows {
                    for (name, cell) in row.into_iter().flatten() {
                        if let Some(place) = gathered.place(&name) {
                            gathered.put(place, cell);
                        }
                    }
                    gathered.end_row();
                }
            }
            Found::Quick(text, rows) => {
                let places: Vec<_> = rows.names.iter().map(|n| gathered.place(n)).collect();
                let mut fields = rows.fields.into_iter();
                for found in rows.found {
                    if found {
                        for ((place, name), field) in
                            places.iter().zip(&rows.names).zip(fields.by_ref())
                        {
                            if let Some(place) = place {
                                let cell = reply::cell(&text, field)
                                    .map_err(|e| format!("column '{name}': {e}"))
                                    .map_err(Error::Invalid)?;
                                gathered.put(*place, cell);
                            }
                        }
                    }
                    gathered.end_row();
                }
            }
        }
    }
    gathered.batch().map_err(Error::Invalid)
}

/// The rows of one batch as the bodies of the operations that address them.
struct Operations {
    /// `{"method":"POST","relative-url":"db/table/operation","body":`
    head: Vec<u8>,
    keys: Vec<Field>,
    /// Columns sent as `writeColumns`; `None` for a read or a delete.
    written: Option<Vec<Field>>,
    /// `,"readColumns":[...]` of a read that names its columns.
    read_columns: Vec<u8>,
}

struct Field {
    name: String,
    /// `{"column":"name","value":`
    head: Vec<u8>,
    encoder: Encoder,
}

impl Operations {
    /// `key` names the columns that address a row. With `written`, every other column of
    /// `batch` is a written column; without, other columns are ignored.
    fn new(
        table: &Table,
        operation: &str,
        batch: &RecordBatch,
        key: &[String],
        written: bool,
        read_columns: Option<&[String]>,
    ) -> Result<Operations, Error> {
        let field_of = |name: &str| -> Result<Field, Error> {
            let column = table.column(name)?;
            let array = batch.column_by_name(name).ok_or_else(|| {
                Error::Invalid(format!("key column '{name}' is missing from the rows"))
            })?;
            let mut head = b"{\"column\":".to_vec();
            json_string(name, &mut head);
            head.extend_from_slice(b",\"value\":");
            Ok(Field {
                name: name.to_string(),
                head,
                encoder: Encoder::new(column, array).map_err(Error::Invalid)?,
            })
        };
        if key.is_empty() {
            return Err(Error::Invalid(format!(
                "{}.{} has no key columns to address a row by",
                table.database, table.name
            )));
        }
        let keys = key
            .iter()
            .map(|name| field_of(name))
            .collect::<Result<_, _>>()?;
        let written = match written {
            true => Some(
                batch
                    .schema()
                    .fields()
                    .iter()
                    .filter(|column| !key.contains(column.name()))
                    .map(|column| field_of(column.name()))
                    .collect::<Result<Vec<_>, _>>()?,
            ),
            false => None,
        };
        let mut read = Vec::new();
        if let Some(columns) = read_columns {
            read.extend_from_slice(b",\"readColumns\":[");
            for (at, name) in columns.iter().enumerate() {
                table.column(name)?;
                if key.contains(name) {
                    return Err(Error::Invalid(format!(
                        "'{name}' is a key column: the columns to read are the others"
                    )));
                }
                if at > 0 {
                    read.push(b',');
                }
                read.extend_from_slice(b"{\"column\":");
                json_string(name, &mut read);
                read.push(b'}');
            }
            read.push(b']');
        }
        let mut head = b"{\"method\":\"POST\",\"relative-url\":".to_vec();
        json_string(&table.relative_url(operation)?, &mut head);
        head.extend_from_slice(b",\"body\":");
        Ok(Operations {
            head,
            keys,
            written,
            read_columns: read,
        })
    }

    /// Appends the body of the operation on `row`: its key, then what it writes or reads.
    fn body(&self, row: usize, null_is_error: bool, out: &mut Vec<u8>) -> Result<(), Error> {
        let in_row = |name: &str, error: String| {
            Error::Invalid(format!("row {row}, column '{name}': {error}"))
        };
        out.extend_from_slice(b"{\"filters\":[");
        for (at, key) in self.keys.iter().enumerate() {
            if key.encoder.is_null(row) {
                return Err(in_row(&key.name, "a key column holds no null".to_string()));
            }
            if at > 0 {
                out.push(b',');
            }
            out.extend_from_slice(&key.head);
            key.encoder
                .write(row, out)
                .map_err(|error| in_row(&key.name, error))?;
            out.push(b'}');
        }
        out.push(b']');
        if let Some(written) = &self.written {
            out.extend_from_slice(b",\"writeColumns\":[");
            let mut any = false;
            for column in written {
                if column.encoder.is_null(row) {
                    if null_is_error {
                        return Err(in_row(
                            &column.name,
                            "the REST server cannot write NULL. Leave the column out of the row \
                             to keep what is stored"
                                .to_string(),
                        ));
                    }
                    continue;
                }
                if any {
                    out.push(b',');
                }
                any = true;
                out.extend_from_slice(&column.head);
                column
                    .encoder
                    .write(row, out)
                    .map_err(|error| in_row(&column.name, error))?;
                out.push(b'}');
            }
            if !any {
                return Err(Error::Invalid(format!(
                    "row {row} holds only key columns: a write needs a column to write"
                )));
            }
            out.push(b']');
        }
        out.extend_from_slice(&self.read_columns);
        out.push(b'}');
        Ok(())
    }

    /// Appends the operation on `row` as an entry of a batch request.
    fn entry(&self, row: usize, null_is_error: bool, out: &mut Vec<u8>) -> Result<(), Error> {
        out.extend_from_slice(&self.head);
        self.body(row, null_is_error, out)?;
        out.push(b'}');
        Ok(())
    }
}

#[derive(Deserialize)]
struct BatchReply<'a> {
    #[serde(default, borrow)]
    result: Vec<Object<OperationReply<'a>>>,
}

#[derive(Deserialize)]
struct OperationReply<'a> {
    code: u16,
    #[serde(default, borrow)]
    body: Option<&'a RawValue>,
    /// Why the operation failed, for another reason than that its row does not exist. An
    /// older server gives none.
    #[serde(default)]
    message: Option<String>,
}

#[derive(Deserialize)]
struct RowReply {
    data: Row,
}

#[derive(Deserialize)]
struct RowsReply {
    data: Vec<Row>,
}

impl Client {
    /// Fails unless the server answers.
    pub fn ping(&self, timeout: Option<Duration>) -> Result<(), Error> {
        self.exchange(Method::Get, "/ping", b"", timeout, false)
            .map(drop)
    }

    /// The server's description of a table as JSON text, or `None` when the server has no such
    /// call.
    pub fn schema(
        &self,
        database: &str,
        table: &str,
        timeout: Option<Duration>,
    ) -> Result<Option<String>, Error> {
        let path = path(database, table, "schema")?;
        match self.exchange(Method::Get, &path, b"", timeout, false) {
            Ok(reply) => text(reply).map(Some),
            // A path the server has no route for gets its web framework's page; a call that
            // exists answers in its own words.
            Err(Error::Status {
                status: 404,
                message,
                ..
            }) if message.starts_with('<') => Ok(None),
            Err(error) => Err(error),
        }
    }

    /// Writes the rows of `batch`: `key` columns address a row and every other column is
    /// written, except where its cell is null. With `null_is_error` a null cell fails the call
    /// instead. Returns the number of rows sent.
    ///
    /// A request is one transaction only if the server is set up that way. Otherwise, when a
    /// request fails, rows of it may have been written; rows of earlier requests have been in
    /// either case.
    pub fn write(
        &self,
        table: &Table,
        write: Write,
        batch: &RecordBatch,
        key: &[String],
        null_is_error: bool,
        timeout: Option<Duration>,
    ) -> Result<usize, Error> {
        let operations = Operations::new(table, write.operation(), batch, key, true, None)?;
        let entry = |row: usize, out: &mut Vec<u8>| operations.entry(row, null_is_error, out);
        self.modify(
            Method::Post,
            "/batchwrite",
            batch.num_rows(),
            entry,
            timeout,
        )
    }

    /// Deletes the rows whose primary keys are the rows of `keys`. Fails with 404 for a row that
    /// does not exist. Returns the number of rows sent.
    pub fn delete(
        &self,
        table: &Table,
        keys: &RecordBatch,
        timeout: Option<Duration>,
    ) -> Result<usize, Error> {
        let operations =
            Operations::new(table, "pk-delete", keys, &table.primary_key, false, None)?;
        let entry = |row: usize, out: &mut Vec<u8>| operations.entry(row, false, out);
        self.modify(
            Method::Delete,
            "/batchdelete",
            keys.num_rows(),
            entry,
            timeout,
        )
    }

    /// Reads the row whose primary key is the one row of `key`. `None` when there is no such
    /// row.
    pub fn pk_read(
        &self,
        table: &Table,
        key: &RecordBatch,
        columns: Option<&[String]>,
        timeout: Option<Duration>,
    ) -> Result<Option<Row>, Error> {
        if key.num_rows() != 1 {
            return Err(Error::Invalid(format!(
                "a read by key takes one key, not {}",
                key.num_rows()
            )));
        }
        let operations =
            Operations::new(table, "pk-read", key, &table.primary_key, false, columns)?;
        let mut body = Vec::new();
        operations.body(0, false, &mut body)?;
        let path = path(&table.database, &table.name, "pk-read")?;
        match self.exchange(Method::Post, &path, &body, timeout, false) {
            Ok(reply) => Ok(Some(parse::<Object<RowReply>>(&reply)?.0.data)),
            // Another 404 than this one is about the table or a column, not about the row.
            Err(Error::Status {
                status: 404,
                message,
                ..
            }) if message.eq_ignore_ascii_case("not found") => Ok(None),
            Err(error) => Err(error),
        }
    }

    /// Reads rows by primary key, of one table or of several, in as few requests as the batch
    /// limits allow. Returns the rows of each part in the order of its keys, `None` where there
    /// is no such row. `timeout` bounds the requests of the call together: each gets the time
    /// that is left.
    pub fn batch_read(
        &self,
        parts: &[Read],
        timeout: Option<Duration>,
    ) -> Result<Vec<Vec<Option<Row>>>, Error> {
        let mut rows: Vec<Vec<Option<Row>>> = parts
            .iter()
            .map(|read| Vec::with_capacity(read.keys.num_rows()))
            .collect();
        let mut misfit = None;
        self.exchange_reads(parts, timeout, |places, reply| {
            let read = rows_of(&text(reply)?, places, &mut misfit, |_, body| found(body))?;
            for ((part, _), row) in places.iter().zip(read) {
                rows[*part].push(row);
            }
            Ok(())
        })?;
        match misfit {
            Some(reason) => Err(Error::Invalid(reason)),
            None => Ok(rows),
        }
    }

    /// As `batch_read`, with the values read for the kinds of their columns. Returns for each
    /// part its rows in the replies they came in.
    pub fn batch_read_rows(
        &self,
        parts: &[Read],
        timeout: Option<Duration>,
    ) -> Result<Vec<Vec<Found>>, Error> {
        let kinds: Vec<_> = parts
            .iter()
            .map(|part| |name: &str| part.table.kind(name))
            .collect();
        let mut found: Vec<Vec<Found>> = parts.iter().map(|_| Vec::new()).collect();
        let mut misfit = None;
        self.exchange_reads(parts, timeout, |places, reply| {
            let text = text(reply)?;
            let runs: Vec<&[(usize, usize)]> = places.chunk_by(|a, b| a.0 == b.0).collect();
            let shape: Vec<(usize, KindOf)> = runs
                .iter()
                .map(|run| (run.len(), &kinds[run[0].0] as KindOf))
                .collect();
            if let Some(read) = reply::batch(&text, &shape) {
                let text = Arc::new(text);
                for (run, rows) in runs.iter().zip(read) {
                    found[run[0].0].push(Found::Quick(Arc::clone(&text), rows));
                }
                return Ok(());
            }
            // Again as any reply is read, for the values and the errors of that.
            let mut rows = rows_of(&text, places, &mut misfit, |part, body| {
                let row = convert::rows(vec![Some(self::found(body)?)], &parts[part].table.columns);
                Ok(row.map_err(Error::Invalid)?.remove(0).unwrap_or_default())
            })?
            .into_iter();
            for run in runs {
                found[run[0].0].push(Found::Cells(rows.by_ref().take(run.len()).collect()));
            }
            Ok(())
        })?;
        match misfit {
            Some(reason) => Err(Error::Invalid(reason)),
            None => Ok(found),
        }
    }

    /// Sends the reads of `batch_read` and gives `take` each reply with the places, part and
    /// row, that its results are for.
    fn exchange_reads(
        &self,
        parts: &[Read],
        timeout: Option<Duration>,
        mut take: impl FnMut(&[(usize, usize)], Vec<u8>) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let mut operations = Vec::with_capacity(parts.len());
        let mut places = Vec::new();
        for (part, read) in parts.iter().enumerate() {
            let key = &read.table.primary_key;
            operations.push(Operations::new(
                read.table,
                "pk-read",
                read.keys,
                key,
                false,
                read.columns,
            )?);
            places.extend((0..read.keys.num_rows()).map(|row| (part, row)));
        }
        // Columns that every read of the batch asks for are named once, beside the operations:
        // the server gives them to each operation that names none.
        let shared = match operations.split_first() {
            Some((first, rest))
                if rest
                    .iter()
                    .all(|other| other.read_columns == first.read_columns) =>
            {
                first.read_columns.clone()
            }
            _ => Vec::new(),
        };
        if !shared.is_empty() {
            for operations in &mut operations {
                operations.read_columns.clear();
            }
        }
        let entry = |at: usize, out: &mut Vec<u8>| {
            let (part, row) = places[at];
            operations[part].entry(row, false, out)
        };
        let end = timeout.map(|timeout| Instant::now() + timeout);
        for range in self.requests(places.len(), shared.len(), &entry)? {
            let left = end.map(|end| end.saturating_duration_since(Instant::now()));
            if left.is_some_and(|left| left.is_zero()) {
                return Err(Error::Unavailable(format!(
                    "no answer to a read of {} rows within {} seconds",
                    places.len(),
                    timeout.unwrap_or_default().as_secs_f64()
                )));
            }
            let body = request(range.clone(), &entry, &shared)?;
            let reply = self.exchange(Method::Post, "/batch", &body, left, false)?;
            take(&places[range], reply)?;
        }
        Ok(())
    }

    /// Scans a table. `body` is the JSON of the scan request: its limit, and optionally its
    /// read columns, filter and index range.
    pub fn scan(
        &self,
        table: &Table,
        body: &[u8],
        timeout: Option<Duration>,
    ) -> Result<Vec<Row>, Error> {
        let path = path(&table.database, &table.name, "scan")?;
        let reply = self.exchange(Method::Post, &path, body, timeout, false)?;
        Ok(parse::<Object<RowsReply>>(&reply)?.0.data)
    }

    /// As `scan`, with the values read for the kinds of the table's columns.
    pub fn scan_rows(
        &self,
        table: &Table,
        body: &[u8],
        timeout: Option<Duration>,
    ) -> Result<Found, Error> {
        let path = path(&table.database, &table.name, "scan")?;
        let text = text(self.exchange(Method::Post, &path, body, timeout, false)?)?;
        if let Some(rows) = reply::data(&text, &|name| table.kind(name)) {
            return Ok(Found::Quick(Arc::new(text), rows));
        }
        let rows = parse::<Object<RowsReply>>(text.as_bytes())?.0.data;
        let rows = rows.into_iter().map(Some).collect();
        convert::rows(rows, &table.columns)
            .map(Found::Cells)
            .map_err(Error::Invalid)
    }

    /// Runs one RonSQL statement, a SELECT, in `database` and returns its rows.
    pub fn ronsql(
        &self,
        database: &str,
        query: &str,
        timeout: Option<Duration>,
    ) -> Result<Vec<Row>, Error> {
        let reply = self.statement(database, query, timeout)?;
        Ok(parse::<Object<RowsReply>>(&reply)?.0.data)
    }

    /// As `ronsql`, with the values read for the kinds that `types` gives the columns it names.
    pub fn ronsql_rows(
        &self,
        database: &str,
        query: &str,
        types: &[Column],
        timeout: Option<Duration>,
    ) -> Result<Found, Error> {
        let text = text(self.statement(database, query, timeout)?)?;
        if let Some(rows) = reply::data(&text, &|name| convert::kind_of(types, name)) {
            return Ok(Found::Quick(Arc::new(text), rows));
        }
        let rows = parse::<Object<RowsReply>>(text.as_bytes())?.0.data;
        let rows = rows.into_iter().map(Some).collect();
        convert::rows(rows, types)
            .map(Found::Cells)
            .map_err(Error::Invalid)
    }

    fn statement(
        &self,
        database: &str,
        query: &str,
        timeout: Option<Duration>,
    ) -> Result<Vec<u8>, Error> {
        let mut statement = query.trim_end().to_string();
        // RonSQL takes a statement only with its terminator.
        if !statement.ends_with(';') {
            statement.push(';');
        }
        let body = serde_json::json!({
            "query": statement,
            "database": database,
            "outputFormat": "JSON",
        });
        self.exchange(
            Method::Post,
            "/ronsql",
            body.to_string().as_bytes(),
            timeout,
            false,
        )
    }

    /// Sends `count` write or delete operations and reads each row's own status from the
    /// replies. Stops at the first request with a failed row; later requests are not sent.
    fn modify(
        &self,
        method: Method,
        path: &str,
        count: usize,
        entry: impl Fn(usize, &mut Vec<u8>) -> Result<(), Error>,
        timeout: Option<Duration>,
    ) -> Result<usize, Error> {
        for range in self.requests(count, 0, &entry)? {
            let body = request(range.clone(), &entry, b"")?;
            let reply = self
                .exchange(method, path, &body, timeout, true)
                .map_err(|error| in_request(error, &range, count))?;
            // The request was answered with 200, but not in a way that says what became of
            // each row.
            let unknown = |reason: String| {
                let message = format!("the server's reply to a write cannot be read: {reason}");
                in_request(Error::UnknownOutcome(message), &range, count)
            };
            let results = match serde_json::from_slice::<Object<BatchReply>>(&reply) {
                Ok(reply) => reply.0.result,
                Err(error) => return Err(unknown(error.to_string())),
            };
            if results.len() != range.len() {
                return Err(unknown(format!(
                    "{} results for {} rows",
                    results.len(),
                    range.len()
                )));
            }
            let failed: Vec<(usize, u16)> = results
                .iter()
                .enumerate()
                .filter(|(_, result)| result.0.code != 200)
                .map(|(at, result)| (range.start + at, result.0.code))
                .collect();
            if let Some(&(first, status)) = failed.first() {
                let mut message = format!(
                    "{} of {count} rows failed, the first at position {first}; the other rows \
                     of the request were written",
                    failed.len()
                );
                if let Some(reason) = &results[first - range.start].0.message {
                    message = format!("{message}: {reason}");
                }
                if later(status) && failed.len() < range.end {
                    return Err(Error::Partial {
                        status,
                        message,
                        failed,
                    });
                }
                return Err(Error::Status {
                    status,
                    message,
                    failed,
                });
            }
        }
        Ok(count)
    }

    /// Splits `count` operations into requests of at most `batch_rows` operations and about
    /// `batch_bytes` bytes each. Encodes every operation once, so an operation that cannot be
    /// sent, or that alone is more than the server takes in a request, fails here, before
    /// anything is sent.
    fn requests(
        &self,
        count: usize,
        shared: usize,
        entry: &impl Fn(usize, &mut Vec<u8>) -> Result<(), Error>,
    ) -> Result<Vec<Range<usize>>, Error> {
        let envelope = ENVELOPE + shared;
        let mut ranges = Vec::new();
        let mut scratch = Vec::new();
        let (mut start, mut bytes) = (0, envelope);
        for at in 0..count {
            scratch.clear();
            entry(at, &mut scratch)?;
            if scratch.len() + envelope > self.request_bytes {
                return Err(Error::Invalid(format!(
                    "row {at} makes a request of {} bytes, and the server takes {} in one",
                    scratch.len() + envelope,
                    self.request_bytes
                )));
            }
            let full = at - start >= self.batch_rows || bytes + scratch.len() > self.batch_bytes;
            if full && at > start {
                ranges.push(start..at);
                (start, bytes) = (at, envelope);
            }
            bytes += scratch.len() + 1;
        }
        if count > start {
            ranges.push(start..count);
        }
        Ok(ranges)
    }

    /// One request, with what its failure means for a read or for a write. A read that could
    /// not connect is tried again, since nothing was sent; nothing else is ever sent twice.
    fn exchange(
        &self,
        method: Method,
        path: &str,
        body: &[u8],
        timeout: Option<Duration>,
        write: bool,
    ) -> Result<Vec<u8>, Error> {
        let deadline = timeout.unwrap_or(self.timeout);
        let started = Instant::now();
        let left = || deadline.saturating_sub(started.elapsed());
        let mut retries = if write { 0 } else { READ_RETRIES };
        loop {
            let reason = match self.send(method, path, body, left()) {
                Ok(reply) => return Ok(reply),
                // The time the failed attempt took is gone from what is left for another.
                Err(Failure::NotConnected(_)) if retries > 0 && left() > RETRY_PAUSE => {
                    retries -= 1;
                    std::thread::sleep(RETRY_PAUSE);
                    continue;
                }
                Err(Failure::NotConnected(reason)) => {
                    format!("cannot connect to {}: {reason}", self.base)
                }
                Err(Failure::NotTrusted(reason)) => {
                    return Err(Error::NotTrusted(format!(
                        "the certificate of {} was not accepted: {reason}",
                        self.base
                    )));
                }
                Err(Failure::NoReply(reason)) if write => {
                    return Err(Error::UnknownOutcome(format!(
                        "no answer to a write; it may or may not have been applied: {reason}"
                    )));
                }
                Err(Failure::NoReply(reason)) => format!("no answer from {}: {reason}", self.base),
                Err(Failure::Interrupted) => return Err(Error::Interrupted { write }),
                // An answer of a gateway in front of the server, which did not get the
                // server's own in time or at all. The server may have written.
                Err(Failure::Status(status @ (502 | 504), _)) if write => {
                    return Err(Error::UnknownOutcome(format!(
                        "the answer to a write was {status}, from a gateway and not from the \
                         server; it may or may not have been applied"
                    )));
                }
                Err(Failure::Status(status, body)) => {
                    return Err(Error::Status {
                        status,
                        message: message_of(&body),
                        failed: Vec::new(),
                    });
                }
            };
            return Err(Error::Unavailable(reason));
        }
    }
}

/// The body of a batch request with the operations of `range`.
fn request(
    range: Range<usize>,
    entry: &impl Fn(usize, &mut Vec<u8>) -> Result<(), Error>,
    shared: &[u8],
) -> Result<Vec<u8>, Error> {
    let mut body = b"{\"operations\":[".to_vec();
    for at in range.clone() {
        if at > range.start {
            body.push(b',');
        }
        entry(at, &mut body)?;
    }
    body.push(b']');
    body.extend_from_slice(shared);
    body.push(b'}');
    Ok(body)
}

/// The statuses that mean "try again later".
fn later(status: u16) -> bool {
    matches!(status, 429 | 503 | 504)
}

/// Says which rows the failed request of a larger write held, and what went before it. A
/// failure that would mean "send it again later" means that only when nothing was written: a
/// request that never went out as the first, or one row that the server refused. The server
/// writes each row of a request on its own, and answers for the whole request when one of
/// them runs into a limit.
fn in_request(error: Error, range: &Range<usize>, count: usize) -> Error {
    let error = match error {
        Error::Status {
            status,
            message,
            failed,
        } if later(status) && (range.start > 0 || range.len() > 1) => Error::Partial {
            status,
            message: match range.len() {
                1 => message,
                _ => format!("{message}; rows of the request may have been written"),
            },
            failed,
        },
        other => other,
    };
    if range.len() == count {
        return error;
    }
    let place = format!(
        " (the request with rows {} to {} of {count}; the {} rows before it were sent and \
         answered)",
        range.start,
        range.end - 1,
        range.start
    );
    match error {
        Error::UnknownOutcome(message) => Error::UnknownOutcome(message + &place),
        Error::Unavailable(message) if range.start > 0 => Error::Partial {
            status: 0,
            message: message + &place,
            failed: Vec::new(),
        },
        Error::Unavailable(message) => Error::Unavailable(message + &place),
        Error::Partial {
            status,
            message,
            failed,
        } => Error::Partial {
            status,
            message: message + &place,
            failed,
        },
        Error::Status {
            status,
            message,
            failed,
        } => Error::Status {
            status,
            message: message + &place,
            failed,
        },
        other => other,
    }
}

/// What an error reply says: the message of a JSON error object, or the text of the body.
fn message_of(body: &[u8]) -> String {
    let text = String::from_utf8_lossy(body);
    let message = serde_json::from_str::<Value>(&text)
        .ok()
        .and_then(|value| value["error"]["message"].as_str().map(str::to_string))
        .unwrap_or_else(|| text.trim().to_string());
    match message.char_indices().nth(MESSAGE_LIMIT) {
        Some((end, _)) => format!("{}...", &message[..end]),
        None => message,
    }
}

fn text(reply: Vec<u8>) -> Result<String, Error> {
    String::from_utf8(reply).map_err(|error| unreadable(error.to_string()))
}

fn parse<'a, T: Deserialize<'a>>(reply: &'a [u8]) -> Result<T, Error> {
    serde_json::from_slice(reply).map_err(|error| unreadable(error.to_string()))
}

/// A reply to a read, with status 200, that does not read as what the call returns.
/// The row in the body of a result of a batch.
fn found(body: &str) -> Result<Row, Error> {
    match parse(body.as_bytes())? {
        Value::Object(mut body) => match body.remove("data") {
            Some(Value::Object(data)) => Ok(data),
            _ => Err(unreadable("a read result without data".to_string())),
        },
        _ => Err(unreadable("a read result without a body".to_string())),
    }
}

/// The rows of a reply to a batch read, for `places`, each made by `row` from its part and the
/// body of its result. The first value that its column cannot hold goes to `misfit`: it is
/// reported after what the server says is wrong.
fn rows_of<T>(
    reply: &str,
    places: &[(usize, usize)],
    misfit: &mut Option<String>,
    mut row: impl FnMut(usize, &str) -> Result<T, Error>,
) -> Result<Vec<Option<T>>, Error> {
    let results = parse::<Object<BatchReply>>(reply.as_bytes())?.0.result;
    if results.len() != places.len() {
        return Err(unreadable(format!(
            "{} results for {} reads",
            results.len(),
            places.len()
        )));
    }
    let mut rows = Vec::with_capacity(places.len());
    for ((part, _), Object(result)) in places.iter().zip(results) {
        let body = result.body.map_or("null", RawValue::get);
        rows.push(match (result.code, result.message) {
            (200, _) => match row(*part, body) {
                Ok(row) => Some(row),
                Err(Error::Invalid(reason)) => {
                    misfit.get_or_insert(reason);
                    None
                }
                Err(error) => return Err(error),
            },
            (404, None) => None,
            (status, message) => {
                return Err(Error::Status {
                    status,
                    message: match message {
                        Some(message) => message,
                        None => parse::<Value>(body.as_bytes())?.to_string(),
                    },
                    failed: Vec::new(),
                });
            }
        });
    }
    Ok(rows)
}

fn unreadable(reason: String) -> Error {
    Error::Status {
        status: 200,
        message: format!("the server's reply cannot be read: {reason}"),
        failed: Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::Ordering;

    use arrow::array::{ArrayRef, Int64Array, StringArray};
    use serde_json::json;

    use super::*;
    use crate::client::testing::*;
    use crate::convert::Kind;

    fn orders() -> Table {
        let column = |name: &str, kind: Kind| Column {
            name: name.to_string(),
            kind,
        };
        let int = Kind::Integer {
            bits: 32,
            unsigned: false,
        };
        Table::new(
            "shop".to_string(),
            "orders".to_string(),
            vec![
                column("id", int.clone()),
                column("total", int),
                column("note", Kind::Text),
            ],
            vec!["id".to_string()],
        )
    }

    fn key() -> Vec<String> {
        vec!["id".to_string()]
    }

    fn batch(columns: Vec<(&str, ArrayRef)>) -> RecordBatch {
        RecordBatch::try_from_iter(columns).unwrap()
    }

    fn ints(values: Vec<Option<i64>>) -> ArrayRef {
        Arc::new(Int64Array::from(values))
    }

    fn texts(values: Vec<Option<&str>>) -> ArrayRef {
        Arc::new(StringArray::from(values))
    }

    fn ids(range: std::ops::Range<i64>) -> ArrayRef {
        ints(range.map(Some).collect())
    }

    fn written(codes: &[u16]) -> Reply {
        let results: Vec<Value> = codes
            .iter()
            .map(|code| json!({"code": code, "body": {"operationId": "", "data": {}}}))
            .collect();
        ok(&json!({"result": results}).to_string())
    }

    #[test]
    fn an_insert_splits_key_and_written_columns() {
        let server = Server::start(vec![written(&[200])]);
        let rows = batch(vec![
            ("id", ints(vec![Some(1)])),
            ("total", ints(vec![Some(12)])),
            ("note", texts(vec![Some("x")])),
        ]);
        let sent = server
            .client()
            .write(&orders(), Write::Insert, &rows, &key(), false, None);
        assert_eq!(sent, Ok(1));
        let request = &server.requests()[0];
        assert_eq!(request.line, "POST /0.1.0/batchwrite HTTP/1.1");
        assert_eq!(
            request.json(),
            json!({"operations": [{
                "method": "POST",
                "relative-url": "shop/orders/pk-insert",
                "body": {
                    "filters": [{"column": "id", "value": 1}],
                    "writeColumns": [
                        {"column": "total", "value": 12},
                        {"column": "note", "value": "x"},
                    ],
                },
            }]})
        );
    }

    #[test]
    fn each_write_has_its_operation_and_a_delete_its_method() {
        let server = Server::start(vec![
            written(&[200]),
            written(&[200]),
            written(&[200]),
            written(&[200]),
        ]);
        let client = server.client();
        let rows = batch(vec![("id", ids(1..2)), ("total", ids(1..2))]);
        for write in [Write::Upsert, Write::Update, Write::Append] {
            client
                .write(&orders(), write, &rows, &key(), false, None)
                .unwrap();
        }
        assert_eq!(client.delete(&orders(), &rows, None), Ok(1));
        let requests = server.requests();
        let urls: Vec<Value> = requests
            .iter()
            .map(|request| request.json()["operations"][0]["relative-url"].clone())
            .collect();
        assert_eq!(
            urls,
            [
                "shop/orders/pk-write",
                "shop/orders/pk-update",
                "shop/orders/ring-append",
                "shop/orders/pk-delete"
            ]
        );
        assert_eq!(requests[3].line, "DELETE /0.1.0/batchdelete HTTP/1.1");
        assert_eq!(
            requests[3].json()["operations"][0]["body"],
            json!({"filters": [{"column": "id", "value": 1}]})
        );
    }

    #[test]
    fn a_null_cell_is_left_out_of_its_row() {
        let server = Server::start(vec![written(&[200, 200])]);
        let rows = batch(vec![
            ("id", ids(1..3)),
            ("total", ints(vec![Some(5), None])),
            ("note", texts(vec![None, Some("b")])),
        ]);
        server
            .client()
            .write(&orders(), Write::Insert, &rows, &key(), false, None)
            .unwrap();
        let sent = server.requests()[0].json();
        assert_eq!(
            sent["operations"][0]["body"]["writeColumns"],
            json!([{"column": "total", "value": 5}])
        );
        assert_eq!(
            sent["operations"][1]["body"]["writeColumns"],
            json!([{"column": "note", "value": "b"}])
        );
    }

    #[test]
    fn rows_that_cannot_be_sent_stop_the_call_before_anything_is_sent() {
        let server = Server::start(vec![]);
        let client = server.client_with(Duration::from_secs(5), 1, 1 << 19, || false);
        let invalid = |rows: RecordBatch, null_is_error: bool| match client.write(
            &orders(),
            Write::Update,
            &rows,
            &key(),
            null_is_error,
            None,
        ) {
            Err(Error::Invalid(message)) => message,
            other => panic!("{other:?}"),
        };
        let null_key = batch(vec![
            ("id", ints(vec![Some(1), None])),
            ("total", ids(1..3)),
        ]);
        assert_eq!(
            invalid(null_key, false),
            "row 1, column 'id': a key column holds no null"
        );
        let only_key = batch(vec![
            ("id", ids(1..3)),
            ("total", ints(vec![Some(1), None])),
        ]);
        assert!(invalid(only_key.clone(), false).starts_with("row 1 holds only key columns"));
        assert!(
            invalid(only_key, true)
                .starts_with("row 1, column 'total': the REST server cannot write NULL")
        );
        let no_key = batch(vec![("total", ids(1..3))]);
        assert_eq!(
            invalid(no_key, false),
            "key column 'id' is missing from the rows"
        );
        let unknown = batch(vec![("id", ids(1..3)), ("colour", ids(1..3))]);
        assert_eq!(
            invalid(unknown, false),
            "shop.orders has no column 'colour'"
        );
        let too_large = batch(vec![
            ("id", ids(1..3)),
            ("total", ints(vec![Some(1), Some(1 << 40)])),
        ]);
        assert!(invalid(too_large, false).starts_with("row 1, column 'total': 1099511627776"));
        assert!(server.requests().is_empty());
    }

    #[test]
    fn writes_are_sent_in_requests_bounded_by_rows() {
        let server = Server::start(vec![written(&[200, 200]), written(&[200])]);
        let client = server.client_with(Duration::from_secs(5), 2, 1 << 19, || false);
        let rows = batch(vec![("id", ids(0..3)), ("total", ids(0..3))]);
        let sent = client.write(&orders(), Write::Insert, &rows, &key(), false, None);
        assert_eq!(sent, Ok(3));
        let sizes: Vec<usize> = server
            .requests()
            .iter()
            .map(|request| request.json()["operations"].as_array().unwrap().len())
            .collect();
        assert_eq!(sizes, [2, 1]);
    }

    #[test]
    fn writes_are_sent_in_requests_bounded_by_bytes() {
        let server = Server::start(vec![written(&[200]), written(&[200]), written(&[200])]);
        let note = "n".repeat(200);
        let rows = batch(vec![
            ("id", ids(0..3)),
            ("note", texts(vec![Some(&note), Some(&note), Some(&note)])),
        ]);
        // Two rows of this size are above the limit, so every row travels alone.
        let client = server.client_with(Duration::from_secs(5), 256, 400, || false);
        let sent = client.write(&orders(), Write::Insert, &rows, &key(), false, None);
        assert_eq!(sent, Ok(3));
        assert_eq!(server.requests().len(), 3);
        assert!(server.requests().iter().all(|r| r.body.len() < 400));
    }

    #[test]
    fn a_row_that_failed_inside_an_accepted_request_is_reported() {
        let server = Server::start(vec![written(&[200, 200]), written(&[404, 200])]);
        let client = server.client_with(Duration::from_secs(5), 2, 1 << 19, || false);
        let rows = batch(vec![("id", ids(0..6)), ("total", ids(0..6))]);
        let error = client
            .write(&orders(), Write::Update, &rows, &key(), false, None)
            .unwrap_err();
        assert_eq!(
            error,
            Error::Status {
                status: 404,
                message: "1 of 6 rows failed, the first at position 2; the other rows of the \
                          request were written"
                    .to_string(),
                failed: vec![(2, 404)],
            }
        );
        // The third request is not sent.
        assert_eq!(server.requests().len(), 2);
    }

    #[test]
    fn a_write_whose_reply_is_lost_has_an_unknown_outcome_and_is_not_sent_again() {
        let server = Server::start(vec![written(&[200]), Reply::Hangup, written(&[200])]);
        let client = server.client_with(Duration::from_secs(5), 1, 1 << 19, || false);
        let rows = batch(vec![("id", ids(0..3)), ("total", ids(0..3))]);
        match client.write(&orders(), Write::Insert, &rows, &key(), false, None) {
            Err(Error::UnknownOutcome(message)) => assert!(
                message.contains("the request with rows 1 to 1 of 3; the 1 rows before it"),
                "{message}"
            ),
            other => panic!("{other:?}"),
        }
        assert_eq!(server.requests().len(), 2);
    }

    #[test]
    fn a_write_that_never_connected_was_not_applied_and_is_not_retried() {
        let client = client_to(
            &format!("http://127.0.0.1:{}/0.1.0", closed_port()),
            Duration::from_secs(5),
            256,
            1 << 19,
            || false,
        );
        let rows = batch(vec![("id", ids(0..1)), ("total", ids(0..1))]);
        let started = Instant::now();
        let error = client
            .write(&orders(), Write::Insert, &rows, &key(), false, None)
            .unwrap_err();
        assert!(matches!(error, Error::Unavailable(_)), "{error:?}");
        assert!(started.elapsed() < RETRY_PAUSE);
    }

    #[test]
    fn a_gateways_answer_to_a_write_is_an_unknown_outcome() {
        let rows = batch(vec![("id", ids(0..1)), ("total", ids(0..1))]);
        let write = |status: u16| {
            let server = Server::start(vec![Reply::Status(status, "<html>".to_string())]);
            server
                .client()
                .write(&orders(), Write::Insert, &rows, &key(), false, None)
                .unwrap_err()
        };
        for status in [502, 504] {
            let error = write(status);
            assert!(
                matches!(error, Error::UnknownOutcome(_)),
                "{status}: {error:?}"
            );
        }
        // The server's own way to say that it wrote nothing.
        let error = write(503);
        assert!(
            matches!(error, Error::Status { status: 503, .. }),
            "{error:?}"
        );
        // A read changes nothing, whatever became of it.
        let server = Server::start(vec![Reply::Status(504, String::new())]);
        let error = server.client().ping(None).unwrap_err();
        assert!(
            matches!(error, Error::Status { status: 504, .. }),
            "{error:?}"
        );
    }

    #[test]
    fn a_read_that_cannot_connect_is_tried_three_times() {
        let client = client_to(
            &format!("http://127.0.0.1:{}/0.1.0", closed_port()),
            Duration::from_secs(5),
            256,
            1 << 19,
            || false,
        );
        let started = Instant::now();
        let error = client.ping(None).unwrap_err();
        assert!(matches!(error, Error::Unavailable(_)), "{error:?}");
        assert!(started.elapsed() >= 2 * RETRY_PAUSE);
    }

    #[test]
    fn a_read_without_an_answer_is_unavailable_and_not_sent_again() {
        let server = Server::start(vec![Reply::Hangup, ok("{\"data\":[]}")]);
        let error = server
            .client()
            .ronsql("shop", "select 1", None)
            .unwrap_err();
        assert!(matches!(error, Error::Unavailable(_)), "{error:?}");
        assert_eq!(server.requests().len(), 1);
    }

    #[test]
    fn a_status_is_an_error_with_the_message_of_its_body() {
        let json_error = json!({"error": {"code": 400, "message": "identifier is empty"}});
        let server = Server::start(vec![
            Reply::Status(401, " no such user \n".to_string()),
            Reply::Status(400, json_error.to_string()),
            Reply::Status(409, "exists".to_string()),
        ]);
        let client = server.client();
        let status = |error: Error| match error {
            Error::Status {
                status, message, ..
            } => (status, message),
            other => panic!("{other:?}"),
        };
        assert_eq!(
            status(client.ping(None).unwrap_err()),
            (401, "no such user".to_string())
        );
        assert_eq!(
            status(client.ronsql("shop", "select 1", None).unwrap_err()),
            (400, "identifier is empty".to_string())
        );
        let rows = batch(vec![("id", ids(0..1)), ("total", ids(0..1))]);
        let error = client
            .write(&orders(), Write::Insert, &rows, &key(), false, None)
            .unwrap_err();
        assert_eq!(status(error), (409, "exists".to_string()));
    }

    #[test]
    fn a_key_read_returns_the_row_or_none() {
        let server = Server::start(vec![
            ok("{\"code\":200,\"operationId\":\"\",\"data\":{\n\"total\":12\n}}"),
            Reply::Status(404, "Not Found".to_string()),
            Reply::Status(404, "Table does not exist".to_string()),
        ]);
        let client = server.client();
        let one = batch(vec![("id", ids(1..2))]);
        let columns = vec!["total".to_string()];
        let row = client
            .pk_read(&orders(), &one, Some(&columns), None)
            .unwrap();
        assert_eq!(Value::Object(row.unwrap()), json!({"total": 12}));
        assert_eq!(client.pk_read(&orders(), &one, None, None), Ok(None));
        let error = client.pk_read(&orders(), &one, None, None).unwrap_err();
        assert!(
            matches!(error, Error::Status { status: 404, .. }),
            "{error:?}"
        );
        let requests = server.requests();
        assert_eq!(requests[0].line, "POST /0.1.0/shop/orders/pk-read HTTP/1.1");
        assert_eq!(
            requests[0].json(),
            json!({
                "filters": [{"column": "id", "value": 1}],
                "readColumns": [{"column": "total"}],
            })
        );
        assert_eq!(
            requests[1].json(),
            json!({"filters": [{"column": "id", "value": 1}]})
        );
        let key_column = vec!["id".to_string()];
        let error = client
            .pk_read(&orders(), &one, Some(&key_column), None)
            .unwrap_err();
        assert!(matches!(error, Error::Invalid(_)), "{error:?}");
    }

    #[test]
    fn a_batch_read_keeps_the_order_of_the_keys_over_tables_and_requests() {
        let found =
            |value: i64| json!({"code": 200, "body": {"operationId": "", "data": {"v": value}}});
        let missing = json!({"code": 404, "body": {"operationId": "", "data": {}}});
        let server = Server::start(vec![
            ok(&json!({"result": [found(1), missing]}).to_string()),
            ok(&json!({"result": [found(3)]}).to_string()),
        ]);
        let client = server.client_with(Duration::from_secs(5), 2, 1 << 19, || false);
        let customers = Table {
            name: "customers".to_string(),
            ..orders()
        };
        let (first, second) = (
            batch(vec![("id", ids(1..3))]),
            batch(vec![("id", ids(7..8))]),
        );
        let columns = vec!["note".to_string()];
        let parts = [
            Read {
                table: &orders(),
                keys: &first,
                columns: None,
            },
            Read {
                table: &customers,
                keys: &second,
                columns: Some(&columns),
            },
        ];
        let rows = client.batch_read(&parts, None).unwrap();
        let values: Vec<Vec<Option<Value>>> = rows
            .into_iter()
            .map(|part| part.into_iter().map(|row| row.map(Value::Object)).collect())
            .collect();
        assert_eq!(
            values,
            [
                vec![Some(json!({"v": 1})), None],
                vec![Some(json!({"v": 3}))]
            ]
        );
        let requests = server.requests();
        assert_eq!(requests[0].line, "POST /0.1.0/batch HTTP/1.1");
        assert_eq!(
            requests[1].json(),
            json!({"operations": [{
                "method": "POST",
                "relative-url": "shop/customers/pk-read",
                "body": {
                    "filters": [{"column": "id", "value": 7}],
                    "readColumns": [{"column": "note"}],
                },
            }]})
        );
    }

    #[test]
    fn a_batch_read_names_columns_once_when_every_read_asks_for_the_same() {
        let found = json!({"code": 200, "body": {"operationId": "", "data": {"note": "x"}}});
        let server = Server::start(vec![
            ok(&json!({"result": [found, found]}).to_string()),
            ok(&json!({"result": [found]}).to_string()),
        ]);
        let client = server.client_with(Duration::from_secs(5), 2, 1 << 19, || false);
        let keys = batch(vec![("id", ids(1..4))]);
        let columns = vec!["note".to_string()];
        let parts = [Read {
            table: &orders(),
            keys: &keys,
            columns: Some(&columns),
        }];
        assert_eq!(client.batch_read(&parts, None).unwrap()[0].len(), 3);
        let operation = |id: i64| {
            json!({
                "method": "POST",
                "relative-url": "shop/orders/pk-read",
                "body": {"filters": [{"column": "id", "value": id}]},
            })
        };
        let requests = server.requests();
        assert_eq!(
            requests[0].json(),
            json!({
                "operations": [operation(1), operation(2)],
                "readColumns": [{"column": "note"}],
            })
        );
        assert_eq!(
            requests[1].json(),
            json!({"operations": [operation(3)], "readColumns": [{"column": "note"}]})
        );
    }

    fn wide() -> Table {
        let column = |name: &str, kind: Kind| Column {
            name: name.to_string(),
            kind,
        };
        let integer = |unsigned| Kind::Integer { bits: 64, unsigned };
        Table::new(
            "shop".to_string(),
            "wide".to_string(),
            vec![
                column("id", integer(false)),
                column("big", integer(true)),
                column("ratio", Kind::Double),
                column("small", Kind::Float),
                column(
                    "price",
                    Kind::Decimal {
                        precision: 10,
                        scale: 2,
                        unsigned: false,
                    },
                ),
                column("note", Kind::Text),
                column("at", Kind::Datetime),
                column("seen", Kind::Timestamp),
                column("day", Kind::Date),
                column("flag", Kind::Boolean),
            ],
            vec!["id".to_string()],
        )
    }

    const WIDE_ROWS: &str = r#"{"id": 1, "big": 18446744073709551615, "ratio": 0.1, "small": 1.5e3,
        "price": "12.50", "note": "plain", "at": "2026-01-02 03:04:05.000006",
        "seen": "2026-01-02 03:04:05", "day": "2026-01-02", "flag": 1},
        {"id": 2, "big": null, "ratio": null, "small": null, "price": null, "note": "",
        "at": null, "seen": null, "day": null, "flag": 0}"#;

    #[test]
    fn a_batch_from_the_rows_read_in_one_pass_is_that_of_the_other_reader() {
        let table = wide();
        let columns: Vec<(String, Option<Kind>)> = table
            .columns
            .iter()
            .map(|column| (column.name.clone(), Some(column.kind.clone())))
            .collect();
        let text = format!(r#"{{"data": [{WIDE_ROWS}]}}"#);
        let rows = parse::<Object<RowsReply>>(text.as_bytes()).unwrap().0.data;
        let other = convert::batch(rows.into_iter().map(Some).collect(), &columns).unwrap();

        let quick = reply::data(&text, &|name| table.kind(name)).expect("read in one pass");
        let found = vec![Found::Quick(Arc::new(text.clone()), quick)];
        assert_eq!(found_batch(found, &columns).unwrap(), other);

        // A column that was not asked for is left out, and one that no row has is null.
        let some = vec![
            ("note".to_string(), Some(Kind::Text)),
            ("absent".to_string(), Some(Kind::Double)),
        ];
        let quick = reply::data(&text, &|name| table.kind(name)).unwrap();
        let found = vec![Found::Quick(Arc::new(text.clone()), quick)];
        let rows = parse::<Object<RowsReply>>(text.as_bytes()).unwrap().0.data;
        let other = convert::batch(rows.into_iter().map(Some).collect(), &some).unwrap();
        assert_eq!(found_batch(found, &some).unwrap(), other);
    }

    #[test]
    fn a_scan_reads_its_reply_in_one_pass_and_a_reply_with_an_escape_as_any() {
        let table = wide();
        let plain = format!(r#"{{"data": [{WIDE_ROWS}]}}"#);
        let escaped = plain.replace("plain", r#"a \"quoted\" one"#);
        let server = Server::start(vec![ok(&plain), ok(&escaped)]);
        let client = server.client();
        let columns = vec![
            ("id".to_string(), table.kind("id").cloned()),
            ("note".to_string(), table.kind("note").cloned()),
            ("at".to_string(), table.kind("at").cloned()),
        ];

        let found = client.scan_rows(&table, b"{\"limit\":2}", None).unwrap();
        assert!(matches!(found, Found::Quick(..)));
        let first = found_batch(vec![found], &columns).unwrap();
        let found = client.scan_rows(&table, b"{\"limit\":2}", None).unwrap();
        assert!(matches!(found, Found::Cells(..)));
        let second = found_batch(vec![found], &columns).unwrap();

        assert_eq!((first.num_rows(), second.num_rows()), (2, 2));
        assert_eq!(first.column(0), second.column(0));
        assert_eq!(first.column(2), second.column(2));
        let notes = |batch: &RecordBatch| {
            let notes = batch
                .column(1)
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap();
            (notes.value(0).to_string(), notes.value(1).to_string())
        };
        assert_eq!(notes(&first), ("plain".to_string(), String::new()));
        assert_eq!(notes(&second).0, "a \"quoted\" one");
    }

    #[test]
    fn a_batch_read_fails_as_a_whole_for_another_status_than_found_or_missing() {
        let refused = json!({"result": [{"code": 400, "body": {"data": {}}}]});
        let server = Server::start(vec![ok(&refused.to_string())]);
        let keys = batch(vec![("id", ids(1..2))]);
        let parts = [Read {
            table: &orders(),
            keys: &keys,
            columns: None,
        }];
        let error = server.client().batch_read(&parts, None).unwrap_err();
        assert!(
            matches!(error, Error::Status { status: 400, .. }),
            "{error:?}"
        );
    }

    #[test]
    fn a_scan_posts_its_body_and_returns_the_rows() {
        let server = Server::start(vec![ok("{\"data\":[{\"id\":1},{\"id\":2}],\"rows\":2}")]);
        let rows = server
            .client()
            .scan(&orders(), b"{\"limit\":2}", None)
            .unwrap();
        assert_eq!(rows.len(), 2);
        let request = &server.requests()[0];
        assert_eq!(request.line, "POST /0.1.0/shop/orders/scan HTTP/1.1");
        assert_eq!(request.body, "{\"limit\":2}");
    }

    #[test]
    fn a_statement_gets_the_terminator_ronsql_needs() {
        let server = Server::start(vec![ok("{\"data\":\n[{\"n\":2,\"avg\":10.5000}\n]\n}\n")]);
        let rows = server
            .client()
            .ronsql("shop", "select count(*) as n from orders \n", None)
            .unwrap();
        assert_eq!(rows[0]["n"], json!(2));
        // The digits of a number survive the parse.
        assert_eq!(rows[0]["avg"].to_string(), "10.5000");
        assert_eq!(
            server.requests()[0].json(),
            json!({
                "query": "select count(*) as n from orders;",
                "database": "shop",
                "outputFormat": "JSON",
            })
        );
    }

    #[test]
    fn the_schema_call_returns_text_or_none_from_a_server_without_it() {
        let page = "<html>\n<head><title>404 Not Found</title></head></html>";
        let server = Server::start(vec![
            ok("{\"database\":\"shop\"}"),
            Reply::Status(404, page.to_string()),
            Reply::Status(401, "no".to_string()),
        ]);
        let client = server.client();
        let schema = client.schema("shop", "orders", None).unwrap();
        assert_eq!(schema.as_deref(), Some("{\"database\":\"shop\"}"));
        assert_eq!(client.schema("shop", "orders", None), Ok(None));
        let error = client.schema("shop", "orders", None).unwrap_err();
        assert!(
            matches!(error, Error::Status { status: 401, .. }),
            "{error:?}"
        );
        assert_eq!(
            server.requests()[0].line,
            "GET /0.1.0/shop/orders/schema HTTP/1.1"
        );
    }

    #[test]
    fn names_are_encoded_in_a_path_and_a_slash_is_refused() {
        let server = Server::start(vec![ok("{\"data\":[]}")]);
        let odd = Table {
            name: "my orders".to_string(),
            ..orders()
        };
        server.client().scan(&odd, b"{\"limit\":1}", None).unwrap();
        assert_eq!(
            server.requests()[0].line,
            "POST /0.1.0/shop/my%20orders/scan HTTP/1.1"
        );
        let slashed = Table {
            name: "a/b".to_string(),
            ..orders()
        };
        let error = server.client().scan(&slashed, b"{}", None).unwrap_err();
        assert!(matches!(error, Error::Invalid(_)), "{error:?}");
    }

    #[test]
    fn a_later_request_the_server_does_not_take_is_a_partial_write() {
        let busy = || Reply::Status(503, "busy".to_string());
        let server = Server::start(vec![written(&[200]), busy(), busy()]);
        let client = server.client_with(Duration::from_secs(5), 1, 1 << 19, || false);
        let rows = batch(vec![("id", ids(0..2)), ("total", ids(0..2))]);
        match client.write(&orders(), Write::Append, &rows, &key(), false, None) {
            Err(Error::Partial {
                status: 503,
                message,
                ..
            }) => assert!(
                message.contains("the 1 rows before it were sent and answered"),
                "{message}"
            ),
            other => panic!("{other:?}"),
        }
        // Nothing is written when the first request is the one not taken.
        let error = client
            .write(&orders(), Write::Append, &rows, &key(), false, None)
            .unwrap_err();
        assert!(
            matches!(error, Error::Status { status: 503, .. }),
            "{error:?}"
        );
        let unreachable = in_request(Error::Unavailable("refused".to_string()), &(1..2), 2);
        assert!(
            matches!(unreachable, Error::Partial { status: 0, .. }),
            "{unreachable:?}"
        );
        let first = in_request(Error::Unavailable("refused".to_string()), &(0..1), 2);
        assert!(matches!(first, Error::Unavailable(_)), "{first:?}");
    }

    #[test]
    fn a_busy_server_in_the_middle_of_a_request_is_a_partial_write() {
        // Two rows are written and one is not, and then the reply as a whole is a refusal,
        // which can come after rows of the request are written.
        let server = Server::start(vec![
            written(&[200, 429, 200]),
            Reply::Status(429, "busy".to_string()),
            written(&[429, 429, 429]),
        ]);
        let client = server.client();
        let rows = batch(vec![("id", ids(0..3)), ("total", ids(0..3))]);
        let write = || {
            client
                .write(&orders(), Write::Append, &rows, &key(), false, None)
                .unwrap_err()
        };
        match write() {
            Error::Partial { status, failed, .. } => {
                assert_eq!((status, failed), (429, vec![(1, 429)]))
            }
            other => panic!("{other:?}"),
        }
        let whole = write();
        assert!(
            matches!(whole, Error::Partial { status: 429, .. }),
            "{whole:?}"
        );
        let none = write();
        assert!(
            matches!(none, Error::Status { status: 429, .. }),
            "{none:?}"
        );
    }

    #[test]
    fn an_operation_that_failed_says_why() {
        let missing = json!({"code": 404, "message": "no column 'x'", "body": {"data": {}}});
        let reply = json!({"result": [missing]}).to_string();
        let server = Server::start(vec![ok(&reply), ok(&reply)]);
        let client = server.client();
        let keys = batch(vec![("id", ids(1..2))]);
        let parts = [Read {
            table: &orders(),
            keys: &keys,
            columns: None,
        }];
        let status = |message: &str, failed: Vec<(usize, u16)>| Error::Status {
            status: 404,
            message: message.to_string(),
            failed,
        };
        assert_eq!(
            client.batch_read(&parts, None).unwrap_err(),
            status("no column 'x'", vec![])
        );
        let rows = batch(vec![("id", ids(1..2)), ("total", ids(1..2))]);
        assert_eq!(
            client
                .write(&orders(), Write::Update, &rows, &key(), false, None)
                .unwrap_err(),
            status(
                "1 of 1 rows failed, the first at position 0; the other rows of the request were \
                 written: no column 'x'",
                vec![(0, 404)]
            )
        );
    }

    #[test]
    fn a_reply_that_is_an_array_where_an_object_belongs_is_malformed() {
        let server = Server::start(vec![ok("[[]]"), ok("{\"result\": [[200, null, null]]}")]);
        let client = server.client();
        let keys = batch(vec![("id", ids(1..2))]);
        let parts = [Read {
            table: &orders(),
            keys: &keys,
            columns: None,
        }];
        for _ in 0..2 {
            let error = client.batch_read(&parts, None).unwrap_err();
            assert!(
                !matches!(error, Error::Invalid(_) | Error::Unavailable(_)),
                "{error:?}"
            );
        }
        assert!(serde_json::from_str::<Object<RowReply>>("[{\"id\": 1}]").is_err());
    }

    #[test]
    fn a_reply_that_does_not_account_for_every_row_is_an_unknown_outcome() {
        let server = Server::start(vec![
            ok("{}"),
            written(&[200, 200, 404]),
            ok("{\"result\":["),
        ]);
        let client = server.client();
        let rows = batch(vec![("id", ids(0..2)), ("total", ids(0..2))]);
        for reason in ["0 results for 2 rows", "3 results for 2 rows", "EOF"] {
            match client.write(&orders(), Write::Update, &rows, &key(), false, None) {
                Err(Error::UnknownOutcome(message)) => {
                    assert!(message.contains(reason), "{message}")
                }
                other => panic!("{other:?}"),
            }
        }
        assert_eq!(server.requests().len(), 3);
    }

    #[test]
    fn a_row_larger_than_a_request_may_be_stops_the_call_before_anything_is_sent() {
        let server = Server::start(vec![]);
        let note = "n".repeat((1 << 20) + 1);
        let rows = batch(vec![
            ("id", ids(0..2)),
            ("note", texts(vec![Some("small"), Some(&note)])),
        ]);
        match server
            .client()
            .write(&orders(), Write::Insert, &rows, &key(), false, None)
        {
            Err(Error::Invalid(message)) => assert!(
                message.starts_with("row 1 makes a request of 1048"),
                "{message}"
            ),
            other => panic!("{other:?}"),
        }
        assert!(server.requests().is_empty());
    }

    #[test]
    fn a_read_gives_up_when_a_connection_attempt_has_spent_its_time() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        // Takes connections and says nothing, so a TLS handshake lasts until the deadline.
        std::thread::spawn(move || listener.incoming().flatten().collect::<Vec<_>>());
        let client = client_to(
            &format!("https://127.0.0.1:{port}/0.1.0"),
            Duration::from_millis(400),
            256,
            1 << 19,
            || false,
        );
        let started = Instant::now();
        match client.ping(None) {
            Err(Error::Unavailable(message)) => {
                assert!(message.starts_with("cannot connect"), "{message}")
            }
            other => panic!("{other:?}"),
        }
        assert!(
            started.elapsed() < Duration::from_millis(550),
            "{:?}",
            started.elapsed()
        );
    }

    #[test]
    fn calls_share_one_connection() {
        let server = Server::start(vec![ok(""), ok(""), ok("")]);
        let client = server.client();
        for _ in 0..3 {
            client.ping(None).unwrap();
        }
        assert_eq!(server.connections.load(Ordering::SeqCst), 1);
    }
}
