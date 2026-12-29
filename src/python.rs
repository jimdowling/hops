// Copyright 2026 Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

//! `hops._native`: the client as a Python extension module.
//!
//! Rows go in as pyarrow RecordBatches and come back as Python rows or as RecordBatches. The
//! GIL is released for all of a call but the building of Python rows: encoding, the requests and
//! decoding run without it. Python's signal handlers run while a call waits for a reply, so
//! Ctrl-C interrupts it.

use std::cell::RefCell;
use std::ops::Range;
use std::sync::Arc;
use std::time::Duration;

use arrow::array::{ArrayRef, Int64Array, LargeStringArray, RecordBatch, UInt64Array};
use arrow::pyarrow::{PyArrowType, ToPyArrow};
use chrono::{Datelike, Timelike};
use pyo3::exceptions::{PyKeyboardInterrupt, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{
    PyBool, PyBytes, PyDate, PyDateTime, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple, PyType,
    PyTzInfo,
};
use serde_json::Value;

use crate::client::{Client, Options};
use crate::convert::{self, Cell, Cells, Column, Kind};
use crate::ops::{self, Found, Read, Write};
use crate::reply::Field;

/// What the server takes in one request by default (`MaxHttpReqSize`).
const REQUEST_BYTES: usize = 1024 * 1024;
/// Half of that: the size at which a batch request is closed.
const BATCH_BYTES: usize = REQUEST_BYTES / 2;
const MAX_IDLE: usize = 32;

/// A column as Python gives it: name, kind name, bits, unsigned, precision, scale, and for a
/// string its character set, empty when not known.
type ColumnSpec = (String, String, u8, bool, u8, u8, String);

/// The keys of `read_values`.
#[derive(FromPyObject)]
enum Keys<'py> {
    Tuples(Vec<Bound<'py, PyTuple>>),
    Batch(PyArrowType<RecordBatch>),
}

/// The rows of one reply, in the form the caller asked for.
enum Output {
    Found(Vec<Found>),
    Batch(RecordBatch),
}

static DECIMAL: PyOnceLock<Py<PyType>> = PyOnceLock::new();

const INTERRUPTED_WRITE: &str = "A write was under way when this was raised: it may or may not \
    have been applied, and was not sent again. Read the rows to find out.";

thread_local! {
    // What a signal handler raised while this thread's call waited for a reply.
    static SIGNALLED: RefCell<Option<PyErr>> = const { RefCell::new(None) };
}

/// Runs Python's signal handlers. True when one raised: the call then stops and raises that.
fn signal_raised() -> bool {
    Python::attach(|py| match py.check_signals() {
        Ok(()) => false,
        Err(error) => {
            SIGNALLED.with_borrow_mut(|signalled| *signalled = Some(error));
            true
        }
    })
}

/// Runs `call` without the GIL and raises what it failed with.
fn run<T: Send>(
    py: Python<'_>,
    call: impl FnOnce() -> Result<T, ops::Error> + Send,
) -> PyResult<T> {
    SIGNALLED.with_borrow_mut(|signalled| *signalled = None);
    py.detach(call).map_err(|error| raise(py, error))
}

/// The exception of `hops.errors` for an error, by the rules of that module.
fn raise(py: Python<'_>, error: ops::Error) -> PyErr {
    let (class, status, message, failed) = match error {
        ops::Error::Invalid(message) => return PyValueError::new_err(message),
        ops::Error::Interrupted { write } => {
            let signalled = SIGNALLED
                .with_borrow_mut(Option::take)
                .unwrap_or_else(|| PyKeyboardInterrupt::new_err(()));
            if write {
                // What the handler raised goes on unchanged, Ctrl-C as KeyboardInterrupt. A
                // note is the place for more; Python before 3.11 has none, and is left out.
                let _ = signalled
                    .value(py)
                    .call_method1("add_note", (INTERRUPTED_WRITE,));
            }
            return signalled;
        }
        ops::Error::Unavailable(message) => ("UnavailableError", 0, message, Vec::new()),
        ops::Error::UnknownOutcome(message) => ("UnknownOutcomeError", 0, message, Vec::new()),
        // Not an UnavailableError either: trying again changes nothing.
        ops::Error::NotTrusted(message) => ("RonDBError", 0, message, Vec::new()),
        // Not an UnavailableError, which says that trying again is safe.
        ops::Error::Partial {
            status,
            message,
            failed,
        } => ("RonDBError", status, message, failed),
        ops::Error::Status {
            status,
            message,
            failed,
        } => {
            let class = match status {
                401 => "AuthError",
                404 => "NotFoundError",
                409 => "ConflictError",
                429 | 503 | 504 => "UnavailableError",
                _ => "RonDBError",
            };
            (class, status, message, failed)
        }
    };
    let built = py
        .import("hops.errors")
        .and_then(|errors| errors.getattr(class)?.call1((status, message)))
        .and_then(|error| {
            if !failed.is_empty() {
                error.setattr("failed", failed)?;
            }
            Ok(error)
        });
    match built {
        Ok(error) => PyErr::from_value(error),
        Err(error) => error,
    }
}

fn seconds(timeout: Option<f64>) -> PyResult<Option<Duration>> {
    timeout
        .map(|seconds| {
            Duration::try_from_secs_f64(seconds).map_err(|_| {
                PyValueError::new_err(format!("a timeout of {seconds} seconds is not a duration"))
            })
        })
        .transpose()
}

fn column(spec: ColumnSpec) -> PyResult<Column> {
    let (name, kind, bits, unsigned, precision, scale, charset) = spec;
    let kind = Kind::new(&kind, bits, unsigned, precision, scale, &charset)
        .map_err(|error| PyValueError::new_err(format!("column '{name}': {error}")))?;
    Ok(Column { name, kind })
}

/// A table's name, columns and primary key: what converting its rows needs.
#[pyclass(module = "hops._native", name = "Table", frozen)]
struct PyTable {
    table: Arc<ops::Table>,
}

#[pymethods]
impl PyTable {
    /// Each column is `(name, kind, bits, unsigned, precision, scale, charset)`, with `kind` a
    /// kind name of `hops.schema` and the rest as in its `ColumnType`.
    #[new]
    fn new(
        database: String,
        name: String,
        columns: Vec<ColumnSpec>,
        primary_key: Vec<String>,
    ) -> PyResult<Self> {
        let columns = columns
            .into_iter()
            .map(column)
            .collect::<PyResult<Vec<_>>>()?;
        Ok(PyTable {
            table: Arc::new(ops::Table::new(database, name, columns, primary_key)),
        })
    }
}

/// A connection pool to one REST server, with a login.
#[pyclass(module = "hops._native", name = "Client", frozen)]
struct PyClient {
    client: Client,
}

#[pymethods]
impl PyClient {
    /// `base_url` ends with the API version, as `https://host:4406/0.1.0`. Without `user` no
    /// login is sent. `ca_pem` holds the certificate authorities to verify the server against,
    /// in place of the built-in Mozilla roots. `timeout`, in seconds, bounds each request of a
    /// call that gives none. A batch request holds at most `batch_rows` rows and about
    /// `batch_bytes` bytes. A row that alone makes a request above `max_request_bytes`, which
    /// is to be what the server takes (`MaxHttpReqSize`), raises ValueError. A login is sent
    /// only to an `https` address or to this machine.
    #[new]
    #[pyo3(signature = (base_url, user, password, ca_pem, verify, timeout, batch_rows, batch_bytes=BATCH_BYTES, max_idle=MAX_IDLE, max_request_bytes=REQUEST_BYTES))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        base_url: &str,
        user: Option<&str>,
        password: Option<&str>,
        ca_pem: Option<Vec<u8>>,
        verify: bool,
        timeout: f64,
        batch_rows: usize,
        batch_bytes: usize,
        max_idle: usize,
        max_request_bytes: usize,
    ) -> PyResult<Self> {
        let options = Options {
            credentials: user.map(|user| (user, password.unwrap_or(""))),
            ca_pem: ca_pem.as_deref(),
            verify,
            timeout: seconds(Some(timeout))?.unwrap_or_default(),
            batch_rows,
            batch_bytes,
            request_bytes: max_request_bytes,
            max_idle,
            interrupted: signal_raised,
        };
        let client = Client::new(base_url, options).map_err(PyValueError::new_err)?;
        Ok(PyClient { client })
    }

    /// A client with the same settings and no connection, for a forked child process.
    fn reopened(&self) -> PyClient {
        PyClient {
            client: self.client.reopened(),
        }
    }

    /// Raises unless the server answers.
    #[pyo3(signature = (timeout=None))]
    fn ping(&self, py: Python<'_>, timeout: Option<f64>) -> PyResult<()> {
        let timeout = seconds(timeout)?;
        run(py, || self.client.ping(timeout))
    }

    /// The server's description of a table as JSON text, or None from a server without the
    /// schema call.
    #[pyo3(signature = (database, table, timeout=None))]
    fn schema(
        &self,
        py: Python<'_>,
        database: &str,
        table: &str,
        timeout: Option<f64>,
    ) -> PyResult<Option<String>> {
        let timeout = seconds(timeout)?;
        run(py, || self.client.schema(database, table, timeout))
    }

    /// Writes the rows of `batch` with `operation`: insert, upsert, update or append. The
    /// columns of `key`, by default the primary key, address a row; every other column of the
    /// batch is written. A null cell is left out of its row, or with `null_is_error` raises
    /// ValueError. Returns the number of rows sent. Nothing is sent if a row cannot be.
    #[pyo3(signature = (table, operation, batch, key=None, null_is_error=false, timeout=None))]
    #[allow(clippy::too_many_arguments)]
    fn write(
        &self,
        py: Python<'_>,
        table: &Bound<'_, PyTable>,
        operation: &str,
        batch: PyArrowType<RecordBatch>,
        key: Option<Vec<String>>,
        null_is_error: bool,
        timeout: Option<f64>,
    ) -> PyResult<usize> {
        let write = match operation {
            "insert" => Write::Insert,
            "upsert" => Write::Upsert,
            "update" => Write::Update,
            "append" => Write::Append,
            other => {
                return Err(PyValueError::new_err(format!(
                    "no write operation '{other}'"
                )));
            }
        };
        let table = Arc::clone(&table.get().table);
        let key = key.unwrap_or_else(|| table.primary_key.clone());
        let timeout = seconds(timeout)?;
        run(py, || {
            self.client
                .write(&table, write, &batch.0, &key, null_is_error, timeout)
        })
    }

    /// Deletes the rows whose primary keys are the rows of `keys`. Returns the number sent.
    #[pyo3(signature = (table, keys, timeout=None))]
    fn delete(
        &self,
        py: Python<'_>,
        table: &Bound<'_, PyTable>,
        keys: PyArrowType<RecordBatch>,
        timeout: Option<f64>,
    ) -> PyResult<usize> {
        let table = Arc::clone(&table.get().table);
        let timeout = seconds(timeout)?;
        run(py, || self.client.delete(&table, &keys.0, timeout))
    }

    /// Reads the row whose primary key is the one row of `key`, whole or only `columns`.
    /// Returns a dict, or None when there is no such row.
    #[pyo3(signature = (table, key, columns=None, timeout=None))]
    fn get<'py>(
        &self,
        py: Python<'py>,
        table: &Bound<'py, PyTable>,
        key: PyArrowType<RecordBatch>,
        columns: Option<Vec<String>>,
        timeout: Option<f64>,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        let table = Arc::clone(&table.get().table);
        let timeout = seconds(timeout)?;
        let mut rows = run(py, || {
            let row = self
                .client
                .pk_read(&table, &key.0, columns.as_deref(), timeout)?;
            convert::rows(vec![row], &table.columns).map_err(ops::Error::Invalid)
        })?;
        rows.pop()
            .flatten()
            .map(|cells| py_row(py, cells, &mut Vec::new()))
            .transpose()
    }

    /// Reads rows by primary key from one table or several, in as few requests as the batch
    /// limits allow. Each part is `(table, keys, columns)`: the keys as the rows of a
    /// RecordBatch and the columns to read, or None for whole rows. Returns one entry per part:
    /// a list with a dict or None per key, or with `arrow` a RecordBatch with a row per key,
    /// all null for a key without a row. `timeout` bounds the requests of the call together.
    #[pyo3(signature = (parts, arrow=false, timeout=None))]
    #[allow(clippy::type_complexity)]
    fn read<'py>(
        &self,
        py: Python<'py>,
        parts: Vec<(
            Bound<'py, PyTable>,
            PyArrowType<RecordBatch>,
            Option<Vec<String>>,
        )>,
        arrow: bool,
        timeout: Option<f64>,
    ) -> PyResult<Bound<'py, PyList>> {
        let parts: Vec<(Arc<ops::Table>, RecordBatch, Option<Vec<String>>)> = parts
            .into_iter()
            .map(|(table, keys, columns)| (Arc::clone(&table.get().table), keys.0, columns))
            .collect();
        let timeout = seconds(timeout)?;
        let outputs = run(py, || {
            let reads: Vec<Read> = parts
                .iter()
                .map(|(table, keys, columns)| Read {
                    table,
                    keys,
                    columns: columns.as_deref(),
                })
                .collect();
            let rows = self.client.batch_read_rows(&reads, timeout)?;
            if !arrow {
                return Ok(rows.into_iter().map(Output::Found).collect());
            }
            rows.into_iter()
                .zip(&parts)
                .map(|(found, (table, _, columns))| {
                    found_batch(found, &table_columns(table, columns.as_deref()))
                })
                .collect::<Result<Vec<_>, _>>()
        })?;
        let list = PyList::empty(py);
        for output in outputs {
            list.append(py_output(py, output)?)?;
        }
        Ok(list)
    }

    /// Reads rows of one table by primary key, as `read` does. `keys` is a RecordBatch or, for a
    /// primary key of integers and strings, a list with the tuple of each row. Returns per key a
    /// list with the values of `columns` in that order, or None.
    #[pyo3(signature = (table, keys, columns, timeout=None))]
    fn read_values<'py>(
        &self,
        py: Python<'py>,
        table: &Bound<'py, PyTable>,
        keys: Keys<'py>,
        columns: Vec<String>,
        timeout: Option<f64>,
    ) -> PyResult<Bound<'py, PyList>> {
        let table = &table.get().table;
        let keys = match keys {
            Keys::Batch(batch) => batch.0,
            Keys::Tuples(keys) => key_batch(table, &keys)?,
        };
        let timeout = seconds(timeout)?;
        let read = [Read {
            table,
            keys: &keys,
            columns: Some(&columns),
        }];
        let mut found = run(py, || self.client.batch_read_rows(&read, timeout))?;
        py_values(py, found.remove(0), &columns)
    }

    /// `read_values` of several tables in the requests of one read. Each part is `(table,
    /// keys, columns)`. Returns for each part what `read_values` returns.
    #[pyo3(signature = (parts, timeout=None))]
    #[allow(clippy::type_complexity)]
    fn read_values_of<'py>(
        &self,
        py: Python<'py>,
        parts: Vec<(Bound<'py, PyTable>, Keys<'py>, Vec<String>)>,
        timeout: Option<f64>,
    ) -> PyResult<Bound<'py, PyList>> {
        let parts = parts
            .into_iter()
            .map(|(table, keys, columns)| {
                let table = Arc::clone(&table.get().table);
                let keys = match keys {
                    Keys::Batch(batch) => batch.0,
                    Keys::Tuples(keys) => key_batch(&table, &keys)?,
                };
                Ok((table, keys, columns))
            })
            .collect::<PyResult<Vec<(Arc<ops::Table>, RecordBatch, Vec<String>)>>>()?;
        let timeout = seconds(timeout)?;
        let found = run(py, || {
            let reads: Vec<Read> = parts
                .iter()
                .map(|(table, keys, columns)| Read {
                    table,
                    keys,
                    columns: Some(columns),
                })
                .collect();
            self.client.batch_read_rows(&reads, timeout)
        })?;
        let list = PyList::empty(py);
        for (found, (_, _, columns)) in found.into_iter().zip(&parts) {
            list.append(py_values(py, found, columns)?)?;
        }
        Ok(list)
    }

    /// Scans a table. `body` is the JSON of the scan request. `columns` names the columns the
    /// request reads, in the order wanted for a RecordBatch, or is None for all. Returns the
    /// rows as a list of dicts, or with `arrow` as a RecordBatch.
    #[pyo3(signature = (table, body, columns=None, arrow=false, timeout=None))]
    #[allow(clippy::too_many_arguments)]
    fn scan<'py>(
        &self,
        py: Python<'py>,
        table: &Bound<'py, PyTable>,
        body: &str,
        columns: Option<Vec<String>>,
        arrow: bool,
        timeout: Option<f64>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let table = Arc::clone(&table.get().table);
        let timeout = seconds(timeout)?;
        let found = run(py, || {
            let found = self.client.scan_rows(&table, body.as_bytes(), timeout)?;
            if !arrow {
                return Ok(Output::Found(vec![found]));
            }
            found_batch(vec![found], &table_columns(&table, columns.as_deref()))
        })?;
        py_output(py, found)
    }

    /// Runs a RonSQL statement, a SELECT, in `database`. `types` gives the types of result
    /// columns as the columns of a `Table` are given; a column it does not name
    /// is read by the shape of its values. Returns the rows as a list of dicts, or with `arrow`
    /// as a RecordBatch.
    #[pyo3(signature = (database, query, types=None, arrow=false, timeout=None))]
    #[allow(clippy::too_many_arguments)]
    fn ronsql<'py>(
        &self,
        py: Python<'py>,
        database: &str,
        query: &str,
        types: Option<Vec<ColumnSpec>>,
        arrow: bool,
        timeout: Option<f64>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let types = types
            .unwrap_or_default()
            .into_iter()
            .map(column)
            .collect::<PyResult<Vec<_>>>()?;
        let timeout = seconds(timeout)?;
        let found = run(py, || {
            let found = self.client.ronsql_rows(database, query, &types, timeout)?;
            if !arrow {
                return Ok(Output::Found(vec![found]));
            }
            // A result names its columns only in its rows; without rows, the given types do.
            let named: Vec<&String> = match &found {
                Found::Quick(_, rows) => rows.names.iter().collect(),
                Found::Cells(rows) => rows
                    .iter()
                    .flatten()
                    .next()
                    .map(|row| row.iter().map(|(name, _)| name).collect())
                    .unwrap_or_default(),
            };
            let columns: Vec<(String, Option<Kind>)> = if named.is_empty() {
                types
                    .iter()
                    .map(|column| (column.name.clone(), Some(column.kind.clone())))
                    .collect()
            } else {
                named
                    .into_iter()
                    .map(|name| (name.clone(), kind_of(&types, name)))
                    .collect()
            };
            found_batch(vec![found], &columns)
        })?;
        py_output(py, found)
    }
}

fn kind_of(columns: &[Column], name: &str) -> Option<Kind> {
    convert::kind_of(columns, name).cloned()
}

/// `columns` of `table` with their kinds, by default all of the table's.
fn table_columns(table: &ops::Table, columns: Option<&[String]>) -> Vec<(String, Option<Kind>)> {
    match columns {
        Some(names) => names
            .iter()
            .map(|name| (name.clone(), table.kind(name).cloned()))
            .collect(),
        None => table
            .columns
            .iter()
            .map(|column| (column.name.clone(), Some(column.kind.clone())))
            .collect(),
    }
}

fn found_batch(
    found: Vec<Found>,
    columns: &[(String, Option<Kind>)],
) -> Result<Output, ops::Error> {
    ops::found_batch(found, columns).map(Output::Batch)
}

fn py_output<'py>(py: Python<'py>, output: Output) -> PyResult<Bound<'py, PyAny>> {
    match output {
        Output::Batch(batch) => batch.to_pyarrow(py),
        Output::Found(replies) => {
            let list = PyList::empty(py);
            for found in replies {
                match found {
                    Found::Cells(rows) => add_rows(&list, rows)?,
                    Found::Quick(text, rows) => {
                        let names: Vec<_> =
                            rows.names.iter().map(|n| PyString::new(py, n)).collect();
                        let mut fields = rows.fields.into_iter();
                        for found in rows.found {
                            if !found {
                                list.append(py.None())?;
                                continue;
                            }
                            let row = PyDict::new(py);
                            for (name, field) in names.iter().zip(fields.by_ref()) {
                                row.set_item(name, py_field(py, &text, field)?)?;
                            }
                            list.append(row)?;
                        }
                    }
                }
            }
            Ok(list.into_any())
        }
    }
}

fn add_rows(list: &Bound<'_, PyList>, rows: Vec<Option<Cells>>) -> PyResult<()> {
    let py = list.py();
    let mut names = Vec::new();
    for row in rows {
        match row {
            Some(cells) => list.append(py_row(py, cells, &mut names)?)?,
            None => list.append(py.None())?,
        }
    }
    Ok(())
}

/// The rows of one table as lists with the values of `columns`, in that order: None for a row
/// that was not found and for a column that its row does not hold.
fn py_values<'py>(
    py: Python<'py>,
    replies: Vec<Found>,
    columns: &[String],
) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    let none = || py.None().into_bound(py);
    for found in replies {
        let (text, rows) = match found {
            Found::Quick(text, rows) => (text, rows),
            Found::Cells(rows) => {
                for row in rows {
                    let Some(cells) = row else {
                        list.append(none())?;
                        continue;
                    };
                    let mut values = vec![none(); columns.len()];
                    for (name, cell) in cells {
                        if let Some(at) = columns.iter().position(|column| *column == name) {
                            values[at] = py_cell(py, cell)?;
                        }
                    }
                    list.append(PyList::new(py, values)?)?;
                }
                continue;
            }
        };
        let width = rows.names.len();
        let mut fields = rows.fields.into_iter();
        // The server gives the columns in the order they were asked for.
        let places: Option<Vec<Option<usize>>> = (rows.names != columns).then(|| {
            let place = |name| columns.iter().position(|column| column == name);
            rows.names.iter().map(place).collect()
        });
        let mut values = Vec::with_capacity(columns.len());
        for found in rows.found {
            if !found {
                list.append(none())?;
                continue;
            }
            match &places {
                None => {
                    for field in fields.by_ref().take(width) {
                        values.push(py_field(py, &text, field)?);
                    }
                }
                Some(places) => {
                    values.resize(columns.len(), none());
                    for (place, field) in places.iter().zip(fields.by_ref()) {
                        if let Some(at) = place {
                            values[*at] = py_field(py, &text, field)?;
                        }
                    }
                }
            }
            list.append(PyList::new(py, values.drain(..))?)?;
        }
    }
    Ok(list)
}

/// The keys given as tuples, as the columns `primary_key` of `table`, which are integers or text.
fn key_batch(table: &ops::Table, keys: &[Bound<'_, PyTuple>]) -> PyResult<RecordBatch> {
    let mut arrays: Vec<(&str, ArrayRef)> = Vec::with_capacity(table.primary_key.len());
    for (at, name) in table.primary_key.iter().enumerate() {
        let values = keys.iter().map(|key| key.get_item(at));
        let array: ArrayRef = match table.kind(name) {
            Some(Kind::Integer {
                bits: 64,
                unsigned: true,
            }) => Arc::new(UInt64Array::from(
                values
                    .map(|value| value?.extract::<u64>())
                    .collect::<PyResult<Vec<_>>>()?,
            )),
            Some(Kind::Integer { .. }) => Arc::new(Int64Array::from(
                values
                    .map(|value| value?.extract::<i64>())
                    .collect::<PyResult<Vec<_>>>()?,
            )),
            Some(Kind::Text | Kind::ForeignText { .. }) => Arc::new(LargeStringArray::from(
                values
                    .map(|value| value?.extract::<String>())
                    .collect::<PyResult<Vec<_>>>()?,
            )),
            _ => {
                return Err(PyValueError::new_err(format!(
                    "the key column '{name}' is neither an integer nor a string"
                )));
            }
        };
        arrays.push((name, array));
    }
    RecordBatch::try_from_iter(arrays).map_err(|error| PyValueError::new_err(error.to_string()))
}

/// `cells` as a dict. `names` has the column names of the row before it as Python strings, by
/// position: the rows of a reply have the same columns, and a string that is used again keeps
/// its hash.
fn py_row<'py>(
    py: Python<'py>,
    cells: Cells,
    names: &mut Vec<(String, Bound<'py, PyString>)>,
) -> PyResult<Bound<'py, PyDict>> {
    let row = PyDict::new(py);
    for (at, (name, cell)) in cells.into_iter().enumerate() {
        if names.get(at).is_none_or(|(known, _)| *known != name) {
            let text = PyString::new(py, &name);
            names.truncate(at);
            names.push((name, text));
        }
        row.set_item(&names[at].1, py_cell(py, cell)?)?;
    }
    Ok(row)
}

/// `micros` after 1970-01-01 00:00:00 as a `datetime`: aware and in UTC, or naive.
fn py_datetime(py: Python<'_>, micros: i64, utc: bool) -> PyResult<Bound<'_, PyAny>> {
    let time = convert::time_of(micros).ok_or_else(no_date)?;
    let zone = match utc {
        true => Some(PyTzInfo::utc(py)?.to_owned()),
        false => None,
    };
    let datetime = PyDateTime::new(
        py,
        time.year(),
        time.month() as u8,
        time.day() as u8,
        time.hour() as u8,
        time.minute() as u8,
        time.second() as u8,
        time.nanosecond() / 1000,
        zone.as_ref(),
    )?;
    Ok(datetime.into_any())
}

/// `field` of the reply `text`.
fn py_field<'py>(py: Python<'py>, text: &str, field: Field) -> PyResult<Bound<'py, PyAny>> {
    let part = |place: Range<u32>| &text[place.start as usize..place.end as usize];
    Ok(match field {
        Field::Null => py.None().into_bound(py),
        Field::Int(value) => value.into_pyobject(py)?.into_any(),
        Field::Float(value) => PyFloat::new(py, value).into_any(),
        Field::Text(place) => PyString::new(py, part(place)).into_any(),
        // Python reads the text faster than it takes the parts of a time.
        Field::Datetime(place) => from_iso(py)?.call1((part(place),))?,
        Field::Timestamp(place) => from_iso(py)?.call1((format!("{}+00:00", part(place)),))?,
        Field::Cell(cell) => py_cell(py, cell)?,
    })
}

fn from_iso(py: Python<'_>) -> PyResult<&Bound<'_, PyAny>> {
    static READ: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
    READ.get_or_try_init(py, || {
        let datetime = py.import("datetime")?.getattr("datetime")?;
        Ok(datetime.getattr("fromisoformat")?.unbind())
    })
    .map(|read| read.bind(py))
}

fn no_date() -> PyErr {
    PyValueError::new_err("a date outside the years 1 to 9999")
}

fn py_cell(py: Python<'_>, cell: Cell) -> PyResult<Bound<'_, PyAny>> {
    Ok(match cell {
        Cell::Null => py.None().into_bound(py),
        Cell::Int(value) => value.into_pyobject(py)?.into_any(),
        Cell::UInt(value) => value.into_pyobject(py)?.into_any(),
        Cell::BigInt(digits) => py.get_type::<PyInt>().call1((digits,))?,
        Cell::Float(value) => PyFloat::new(py, value).into_any(),
        Cell::Bool(value) => PyBool::new(py, value).to_owned().into_any(),
        Cell::Text(text) => PyString::new(py, &text).into_any(),
        Cell::Bytes(bytes) => PyBytes::new(py, &bytes).into_any(),
        Cell::Decimal(text) => DECIMAL.import(py, "decimal", "Decimal")?.call1((text,))?,
        Cell::Date(day) => {
            let date = convert::date_of(day).ok_or_else(no_date)?;
            PyDate::new(py, date.year(), date.month() as u8, date.day() as u8)?.into_any()
        }
        Cell::Datetime(micros) => py_datetime(py, micros, false)?,
        Cell::Timestamp(micros) => py_datetime(py, micros, true)?,
        Cell::Json(Value::Array(items)) => {
            let list = PyList::empty(py);
            for item in items {
                list.append(py_cell(py, Cell::Json(item))?)?;
            }
            list.into_any()
        }
        Cell::Json(Value::Object(fields)) => {
            let dict = PyDict::new(py);
            for (name, value) in fields {
                dict.set_item(name, py_cell(py, Cell::Json(value))?)?;
            }
            dict.into_any()
        }
        Cell::Json(scalar) => {
            let cell = convert::decode(None, scalar).map_err(PyValueError::new_err)?;
            py_cell(py, cell)?
        }
    })
}

#[pymodule]
#[pyo3(name = "_native")]
fn hops_native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyClient>()?;
    module.add_class::<PyTable>()?;
    Ok(())
}
