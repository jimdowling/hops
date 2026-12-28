// Copyright 2026 Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

//! Conversion between Arrow and the REST server's JSON, by column type.
//!
//! Written values: the server takes the text of each JSON value and parses it for the column's
//! type, so an integer may be sent bare and a decimal, a date or a binary (as base64) is sent as
//! a string. It refuses a JSON null: a null cell is left out of its row, see `ops`.
//!
//! Read values differ by call. A primary key read prints a DECIMAL as a bare number and a FLOAT
//! as MySQL does, with six significant digits; a scan prints a DECIMAL as a string and a FLOAT as
//! the double nearest to it. A whole-number FLOAT or DOUBLE arrives as a JSON integer from a
//! primary key read. `decode` takes all of these.

use std::borrow::Cow;
use std::collections::HashMap;
use std::fmt;
use std::io::Write as _;
use std::marker::PhantomData;
use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, AsArray, BinaryArray, BooleanArray, Date32Array, Float32Array, Float64Array,
    Int64Array, LargeBinaryArray, LargeStringArray, NullArray, PrimitiveArray, RecordBatch,
    RecordBatchOptions, StringArray, TimestampMicrosecondArray, UInt64Array,
};
use arrow::compute::{CastOptions, cast_with_options};
use arrow::datatypes::{
    ArrowPrimitiveType, DataType, Date32Type, Field, Float64Type, Int8Type, Int16Type, Int32Type,
    Int64Type, Schema, TimeUnit, UInt8Type, UInt16Type, UInt32Type, UInt64Type,
};
use base64::Engine as _;
use chrono::{DateTime, Datelike, NaiveDate, Timelike, Utc};
use serde::de::value::MapAccessDeserializer;
use serde::de::{MapAccess, Visitor};
use serde::{Deserialize, Deserializer};
use serde_json::Value;
use serde_json::value::RawValue;

/// One row of a reply: column name to value, in the order the server wrote them.
pub type Row = serde_json::Map<String, Value>;

/// 1970-01-01 as chrono counts days.
const EPOCH_DAY: i32 = 719_163;
const MICROS_PER_DAY: i64 = 86_400_000_000;

/// How the values of a column travel, from the column's type in RonDB.
#[derive(Clone, Debug, PartialEq)]
pub enum Kind {
    /// TINYINT to BIGINT.
    Integer {
        bits: u8,
        unsigned: bool,
    },
    Year,
    Float,
    Double,
    Decimal {
        precision: u8,
        scale: u8,
        unsigned: bool,
    },
    /// CHAR, VARCHAR and TEXT in a character set that stores a text as its UTF-8 bytes, or in
    /// one that is not known.
    Text,
    /// The same in another character set. The server stores the UTF-8 bytes it is sent as if
    /// they were in the column's character set, so only text whose bytes are the same in both
    /// can be written: ASCII when the set is `ascii_based`, none otherwise. Reads convert.
    ForeignText {
        charset: String,
        ascii_based: bool,
    },
    /// BINARY, VARBINARY and BLOB, as base64.
    Bytes,
    /// BIT: read as the bytes of the value, as base64; the server has no write for it.
    Bit,
    Date,
    /// TIME, as the text `HH:MM:SS[.ffffff]`: its range, 838 hours either way, is no time of day.
    Time,
    /// DATETIME: a wall clock without a zone.
    Datetime,
    /// TIMESTAMP: an instant, which the server reads and writes as UTC.
    Timestamp,
    /// A TINYINT declared to hold a truth value, stored as 1 and 0.
    Boolean,
    /// A type this library has no conversion for: read as text when the server sends text.
    Other,
}

impl Kind {
    /// From a column type of `hops.schema`: its kind name and the attributes that kind carries.
    pub fn new(
        kind: &str,
        bits: u8,
        unsigned: bool,
        precision: u8,
        scale: u8,
        charset: &str,
    ) -> Result<Kind, String> {
        Ok(match kind {
            "integer" if matches!(bits, 8 | 16 | 24 | 32 | 64) => Kind::Integer { bits, unsigned },
            "year" => Kind::Year,
            "float" => Kind::Float,
            "double" => Kind::Double,
            // 76 digits is the most an Arrow decimal holds; MySQL stops at 65.
            "decimal" if (1..=76).contains(&precision) && scale <= precision => Kind::Decimal {
                precision,
                scale,
                unsigned,
            },
            "string" | "text" => match charset {
                "" | "utf8mb4" | "utf8mb3" | "utf8" => Kind::Text,
                // The sets MySQL has whose characters are two or four bytes each.
                "ucs2" | "utf16" | "utf16le" | "utf32" => Kind::ForeignText {
                    charset: charset.to_string(),
                    ascii_based: false,
                },
                _ => Kind::ForeignText {
                    charset: charset.to_string(),
                    ascii_based: true,
                },
            },
            "binary" | "blob" => Kind::Bytes,
            "bit" => Kind::Bit,
            "date" => Kind::Date,
            "time" => Kind::Time,
            "datetime" => Kind::Datetime,
            "timestamp" => Kind::Timestamp,
            "boolean" => Kind::Boolean,
            "other" => Kind::Other,
            _ => {
                return Err(format!(
                    "no conversion for a column of kind {kind:?} with {bits} bits, precision \
                     {precision} and scale {scale}"
                ));
            }
        })
    }

    /// The Arrow type a column of this kind is read as.
    pub fn arrow_type(&self) -> DataType {
        match *self {
            Kind::Integer { bits, unsigned } => match (bits, unsigned) {
                (8, false) => DataType::Int8,
                (8, true) => DataType::UInt8,
                (16, false) => DataType::Int16,
                (16, true) => DataType::UInt16,
                (24 | 32, false) => DataType::Int32,
                (24 | 32, true) => DataType::UInt32,
                (_, false) => DataType::Int64,
                (_, true) => DataType::UInt64,
            },
            Kind::Year => DataType::UInt16,
            Kind::Float => DataType::Float32,
            Kind::Double => DataType::Float64,
            Kind::Decimal {
                precision, scale, ..
            } if precision <= 38 => DataType::Decimal128(precision, scale as i8),
            Kind::Decimal {
                precision, scale, ..
            } => DataType::Decimal256(precision, scale as i8),
            Kind::Text | Kind::ForeignText { .. } | Kind::Time | Kind::Other => DataType::Utf8,
            Kind::Bytes | Kind::Bit => DataType::Binary,
            Kind::Date => DataType::Date32,
            Kind::Datetime => DataType::Timestamp(TimeUnit::Microsecond, None),
            Kind::Timestamp => DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
            Kind::Boolean => DataType::Boolean,
        }
    }

    fn name(&self) -> String {
        match *self {
            Kind::Integer { bits, unsigned } => {
                format!(
                    "a {bits}-bit {}integer",
                    if unsigned { "unsigned " } else { "" }
                )
            }
            Kind::Year => "a year".to_string(),
            Kind::Float => "a float".to_string(),
            Kind::Double => "a double".to_string(),
            Kind::Decimal {
                precision, scale, ..
            } => format!("a decimal({precision},{scale})"),
            Kind::Text | Kind::ForeignText { .. } => "a string".to_string(),
            Kind::Bytes => "a binary".to_string(),
            Kind::Bit => "a bit value".to_string(),
            Kind::Date => "a date".to_string(),
            Kind::Time => "a time".to_string(),
            Kind::Datetime => "a datetime".to_string(),
            Kind::Timestamp => "a timestamp".to_string(),
            Kind::Boolean => "a boolean".to_string(),
            Kind::Other => "a value of a type without a conversion".to_string(),
        }
    }

    /// Smallest and largest value of an integer column.
    fn range(bits: u8, unsigned: bool) -> (i64, u64) {
        if unsigned {
            (0, u64::MAX >> (64 - u32::from(bits)))
        } else {
            (i64::MIN >> (64 - u32::from(bits)), (1u64 << (bits - 1)) - 1)
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Column {
    pub name: String,
    pub kind: Kind,
}

// region Arrow to JSON

/// The values of one Arrow column, ready to be written as the JSON the server takes for a
/// column of one kind.
pub struct Encoder {
    values: Values,
    /// The column is a TIMESTAMP, which holds fewer times than a DATETIME.
    timestamp: bool,
}

enum Values {
    /// A column of Arrow's null type: no row has a value.
    Absent,
    Int {
        values: Int64Array,
        min: i64,
        max: u64,
    },
    UInt(UInt64Array),
    /// Floats on their way into an integer column, which takes the whole numbers among them.
    Whole {
        values: Float64Array,
        min: i64,
        max: u64,
    },
    Float(Float32Array),
    Double(Float64Array),
    /// Numbers as text, to be written with exactly the digits the column has.
    Decimal {
        values: LargeStringArray,
        precision: u8,
        scale: u8,
        unsigned: bool,
    },
    /// Sent as a JSON string as it is.
    Text(LargeStringArray),
    /// Text for a column in `charset`, which stores only ASCII as it is sent.
    Ascii {
        values: LargeStringArray,
        charset: String,
    },
    /// Dates given as text.
    DateText(LargeStringArray),
    /// Times of a TIME column given as text.
    DurationText(LargeStringArray),
    /// Dates and times given as text, with or without an offset from UTC.
    MicrosText(LargeStringArray),
    Bytes(LargeBinaryArray),
    Date(Date32Array),
    /// Microseconds since 1970-01-01 00:00:00.
    Micros(Int64Array),
    /// Microseconds since midnight.
    TimeOfDay(Int64Array),
    Bool(BooleanArray),
}

impl Encoder {
    /// Fails when a column of this kind cannot take values of the array's Arrow type, or when
    /// the server has no write for the kind.
    pub fn new(column: &Column, array: &ArrayRef) -> Result<Encoder, String> {
        let from = array.data_type();
        if from == &DataType::Null {
            return Ok(Encoder {
                values: Values::Absent,
                timestamp: false,
            });
        }
        let refused = || {
            format!(
                "column '{}' is {}: it cannot take Arrow {from}",
                column.name,
                column.kind.name()
            )
        };
        // An error instead of a null for a value the target type cannot hold.
        let strict = CastOptions {
            safe: false,
            ..Default::default()
        };
        let cast = |to: &DataType| {
            cast_with_options(array, to, &strict)
                .map_err(|error| format!("column '{}': {error}", column.name))
        };
        let text = || -> Result<LargeStringArray, String> {
            Ok(cast(&DataType::LargeUtf8)?.as_string().clone())
        };
        let whole = |min: i64, max: u64| -> Result<Values, String> {
            Ok(if from.is_floating() {
                let values = cast(&DataType::Float64)?.as_primitive().clone();
                Values::Whole { values, min, max }
            } else if !from.is_integer() && from != &DataType::Boolean {
                return Err(refused());
            } else if max == u64::MAX {
                Values::UInt(cast(&DataType::UInt64)?.as_primitive().clone())
            } else {
                let values = cast(&DataType::Int64)?.as_primitive().clone();
                Values::Int { values, min, max }
            })
        };
        let integer = |bits: u8, unsigned: bool| {
            let (min, max) = Kind::range(bits, unsigned);
            whole(min, max)
        };
        let values = match &column.kind {
            Kind::Integer { bits, unsigned } => integer(*bits, *unsigned)?,
            Kind::Year => whole(1901, 2155)?,
            Kind::Boolean if from == &DataType::Boolean => Values::Bool(array.as_boolean().clone()),
            Kind::Boolean => integer(8, false)?,
            Kind::Float if from.is_numeric() => {
                Values::Float(cast(&DataType::Float32)?.as_primitive().clone())
            }
            Kind::Double if from.is_numeric() => {
                Values::Double(cast(&DataType::Float64)?.as_primitive().clone())
            }
            Kind::Decimal {
                precision,
                scale,
                unsigned,
            } if from.is_numeric() || is_text(from) => Values::Decimal {
                values: text()?,
                precision: *precision,
                scale: *scale,
                unsigned: *unsigned,
            },
            Kind::Text if is_text(from) => Values::Text(text()?),
            Kind::ForeignText {
                charset,
                ascii_based,
            } if is_text(from) => {
                if !ascii_based {
                    return Err(format!(
                        "column '{}' is in the character set {charset}, which the REST server \
                         cannot write: it stores the UTF-8 bytes it is sent as they are",
                        column.name
                    ));
                }
                Values::Ascii {
                    values: text()?,
                    charset: charset.clone(),
                }
            }
            Kind::Bytes if is_binary(from) => {
                Values::Bytes(cast(&DataType::LargeBinary)?.as_binary().clone())
            }
            Kind::Date if matches!(from, DataType::Date32 | DataType::Date64) => {
                Values::Date(cast(&DataType::Date32)?.as_primitive().clone())
            }
            Kind::Datetime | Kind::Timestamp
                if matches!(from, DataType::Date32 | DataType::Date64) =>
            {
                let days = cast(&DataType::Date32)?;
                let days = days.as_primitive::<Date32Type>();
                Values::Micros(days.unary(|day| i64::from(day) * MICROS_PER_DAY))
            }
            Kind::Datetime | Kind::Timestamp => match from {
                // The stored number counts from the epoch in UTC whatever zone the type names,
                // so reading it as a number leaves the zone out of it.
                DataType::Timestamp(unit, _) => {
                    let counts = cast(&DataType::Int64)?;
                    Values::Micros(micros(counts.as_primitive(), *unit, &column.name)?)
                }
                _ if is_text(from) => Values::MicrosText(text()?),
                _ => return Err(refused()),
            },
            Kind::Time if matches!(from, DataType::Time32(_) | DataType::Time64(_)) => {
                let time = cast(&DataType::Time64(TimeUnit::Microsecond))?;
                let micros = cast_with_options(&time, &DataType::Int64, &strict)
                    .map_err(|error| format!("column '{}': {error}", column.name))?;
                Values::TimeOfDay(micros.as_primitive().clone())
            }
            Kind::Date if is_text(from) => Values::DateText(text()?),
            Kind::Time if is_text(from) => Values::DurationText(text()?),
            Kind::Bit | Kind::Other => {
                return Err(format!(
                    "column '{}' is {}, which the REST server cannot write",
                    column.name,
                    column.kind.name()
                ));
            }
            _ => return Err(refused()),
        };
        Ok(Encoder {
            values,
            timestamp: column.kind == Kind::Timestamp,
        })
    }

    pub fn is_null(&self, row: usize) -> bool {
        match &self.values {
            Values::Absent => true,
            Values::Int { values, .. } => values.is_null(row),
            Values::UInt(values) => values.is_null(row),
            Values::Whole { values, .. } => values.is_null(row),
            Values::Float(values) => values.is_null(row),
            Values::Double(values) => values.is_null(row),
            Values::Decimal { values, .. } | Values::Ascii { values, .. } => values.is_null(row),
            Values::Text(values)
            | Values::DateText(values)
            | Values::DurationText(values)
            | Values::MicrosText(values) => values.is_null(row),
            Values::Bytes(values) => values.is_null(row),
            Values::Date(values) => values.is_null(row),
            Values::Micros(values) | Values::TimeOfDay(values) => values.is_null(row),
            Values::Bool(values) => values.is_null(row),
        }
    }

    /// Appends the JSON of the value in `row`, which is not null. Fails for a value the column
    /// cannot hold; the server would refuse it too, with the whole request.
    pub fn write(&self, row: usize, out: &mut Vec<u8>) -> Result<(), String> {
        match &self.values {
            Values::Absent => return Err("no value".to_string()),
            Values::Int { values, min, max } => {
                let value = values.value(row);
                if value < *min || (value > 0 && value as u64 > *max) {
                    return Err(format!("{value} is outside {min} to {max}"));
                }
                let _ = write!(out, "{value}");
            }
            Values::UInt(values) => {
                let _ = write!(out, "{}", values.value(row));
            }
            Values::Whole { values, min, max } => {
                let value = values.value(row);
                // The first number above the range is a float exactly, which the largest of a
                // 64-bit range is not: as a float it is that first number above.
                let above = (u128::from(*max) + 1) as f64;
                if value.fract() != 0.0 || value < *min as f64 || value >= above {
                    return Err(format!("{value} is not a whole number from {min} to {max}"));
                }
                if value < 0.0 {
                    let _ = write!(out, "{}", value as i64);
                } else {
                    let _ = write!(out, "{}", value as u64);
                }
            }
            Values::Float(values) => {
                let value = values.value(row);
                if !value.is_finite() {
                    return Err(format!("{value} cannot be stored"));
                }
                let _ = write!(out, "{value:?}");
            }
            Values::Double(values) => {
                let value = values.value(row);
                if !value.is_finite() {
                    return Err(format!("{value} cannot be stored"));
                }
                let _ = write!(out, "{value:?}");
            }
            Values::Decimal {
                values,
                precision,
                scale,
                unsigned,
            } => {
                let digits = decimal_text(values.value(row), *precision, *scale, *unsigned)?;
                json_string(&digits, out);
            }
            Values::Text(values) => json_string(values.value(row), out),
            Values::Ascii { values, charset } => {
                let text = values.value(row);
                if !text.is_ascii() {
                    return Err(format!(
                        "{text:?} is not ASCII, and the REST server would store its UTF-8 \
                         bytes as text in {charset}"
                    ));
                }
                json_string(text, out);
            }
            Values::DateText(values) => {
                let text = values.value(row);
                if parse_date(text).is_none() {
                    return Err(format!("{text:?} is not a date as YYYY-MM-DD"));
                }
                json_string(text, out);
            }
            Values::DurationText(values) => {
                let text = values.value(row);
                if !is_duration(text) {
                    return Err(format!(
                        "{text:?} is not a time as HH:MM[:SS[.ffffff]] from -838:59:59 to \
                         838:59:59"
                    ));
                }
                json_string(text, out);
            }
            Values::MicrosText(values) => {
                let text = values.value(row);
                let micros = parse_given_time(text).ok_or_else(|| {
                    format!(
                        "{text:?} is not a date and time as YYYY-MM-DD HH:MM:SS[.ffffff] with \
                         an optional offset from UTC"
                    )
                })?;
                write_time(micros, self.timestamp, out)?;
            }
            Values::Bytes(values) => {
                out.push(b'"');
                let encoded = base64::engine::general_purpose::STANDARD.encode(values.value(row));
                out.extend_from_slice(encoded.as_bytes());
                out.push(b'"');
            }
            Values::Date(values) => {
                let day = values.value(row);
                let date = date_of(day).ok_or_else(|| format!("day {day} is no date"))?;
                let _ = write!(
                    out,
                    "\"{:04}-{:02}-{:02}\"",
                    date.year(),
                    date.month(),
                    date.day()
                );
            }
            Values::Micros(values) => write_time(values.value(row), self.timestamp, out)?,
            Values::TimeOfDay(values) => {
                let micros = values.value(row);
                let seconds = micros / 1_000_000;
                let _ = write!(
                    out,
                    "\"{:02}:{:02}:{:02}.{:06}\"",
                    seconds / 3600,
                    seconds / 60 % 60,
                    seconds % 60,
                    micros % 1_000_000
                );
            }
            Values::Bool(values) => out.push(if values.value(row) { b'1' } else { b'0' }),
        }
        Ok(())
    }
}

/// Appends the time `micros` microseconds after 1970-01-01 00:00:00 as the server reads one.
fn write_time(micros: i64, timestamp: bool, out: &mut Vec<u8>) -> Result<(), String> {
    let time =
        time_of(micros).ok_or_else(|| format!("{micros} microseconds from 1970 is no time"))?;
    let seconds = micros.div_euclid(1_000_000);
    if timestamp && !(1..=i64::from(i32::MAX)).contains(&seconds) {
        return Err(format!(
            "{time} is outside 1970-01-01 00:00:01 to 2038-01-19 03:14:07 UTC, the times a \
             TIMESTAMP holds"
        ));
    }
    let _ = write!(
        out,
        "\"{:04}-{:02}-{:02} {:02}:{:02}:{:02}.{:06}\"",
        time.year(),
        time.month(),
        time.day(),
        time.hour(),
        time.minute(),
        time.second(),
        time.nanosecond() / 1000
    );
    Ok(())
}

/// Whether the text is `[-]H:MM[:SS[.ffffff]]` with at most 838:59:59, the times a TIME column
/// holds. The server's own reading takes text of many other forms, not always for the time a
/// reader would.
fn is_duration(text: &str) -> bool {
    let clock = text.strip_prefix('-').unwrap_or(text);
    let (clock, fraction) = match clock.split_once('.') {
        Some((clock, fraction)) => (clock, Some(fraction)),
        None => (clock, None),
    };
    let parts: Vec<&[u8]> = clock.split(':').map(str::as_bytes).collect();
    let (hours, minutes, seconds) = match (parts.as_slice(), fraction) {
        ([hours, minutes], None) => (*hours, *minutes, &b"00"[..]),
        ([hours, minutes, seconds], _) => (*hours, *minutes, *seconds),
        _ => return false,
    };
    if !(1..=3).contains(&hours.len()) || minutes.len() != 2 || seconds.len() != 2 {
        return false;
    }
    let (Some(hours), Some(minutes), Some(seconds)) =
        (digits(hours), digits(minutes), digits(seconds))
    else {
        return false;
    };
    let fraction = fraction.map_or(&b"0"[..], str::as_bytes);
    if minutes > 59 || seconds > 59 || fraction.is_empty() {
        return false;
    }
    if !fraction.iter().all(u8::is_ascii_digit) {
        return false;
    }
    let whole = fraction.iter().all(|digit| *digit == b'0');
    let total = hours * 3600 + minutes * 60 + seconds;
    let most = 838 * 3600 + 59 * 60 + 59;
    total < most || (total == most && whole)
}

/// A number given as text, as the digits of a DECIMAL column of `precision` and `scale`:
/// the whole part, and after a point exactly `scale` decimals.
///
/// The server's own reading of a decimal is not to be relied on for anything else: it takes
/// what follows a number in the text for nothing, and a text with more decimals than the
/// column has is refused or stored as another value, depending on the count.
fn decimal_text(text: &str, precision: u8, scale: u8, unsigned: bool) -> Result<String, String> {
    let malformed = || format!("{text:?} is not a decimal number");
    let trimmed = text.trim();
    let (negative, magnitude) = match trimmed.as_bytes().first() {
        Some(b'-') => (true, &trimmed[1..]),
        Some(b'+') => (false, &trimmed[1..]),
        _ => (false, trimmed),
    };
    let (mantissa, exponent) = match magnitude.split_once(['e', 'E']) {
        Some((mantissa, exponent)) => (mantissa, exponent.parse().map_err(|_| malformed())?),
        None => (magnitude, 0i32),
    };
    let (whole, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let numeric = |part: &str| part.bytes().all(|byte| byte.is_ascii_digit());
    if whole.len() + fraction.len() == 0 || !numeric(whole) || !numeric(fraction) {
        return Err(malformed());
    }
    let digits = format!("{whole}{fraction}");
    let significant = digits.trim_start_matches('0');
    // The value is 0.`significant` times ten to the power of `point`.
    let point =
        whole.len() as i64 + i64::from(exponent) - (digits.len() - significant.len()) as i64;
    let significant = significant.trim_end_matches('0');
    let (scale, room) = (usize::from(scale), i64::from(precision - scale));
    let mut out = String::new();
    if significant.is_empty() {
        out.push('0');
    } else {
        if point > room {
            return Err(format!(
                "{text:?} has more than the {room} digits before the point that the column \
                 has room for"
            ));
        }
        if significant.len() as i64 - point > scale as i64 {
            return Err(format!(
                "{text:?} has more than the {scale} decimals of the column"
            ));
        }
        if negative && unsigned {
            return Err(format!("{text:?} is negative, and the column is unsigned"));
        }
        if negative {
            out.push('-');
        }
        let before = point.max(0) as usize;
        match before {
            0 => out.push('0'),
            _ => {
                out.push_str(&significant[..before.min(significant.len())]);
                out.extend(std::iter::repeat_n(
                    '0',
                    before.saturating_sub(significant.len()),
                ));
            }
        }
    }
    if scale > 0 {
        out.push('.');
        let written = out.len();
        if !significant.is_empty() {
            out.extend(std::iter::repeat_n('0', (-point).max(0) as usize));
            out.push_str(significant.get(point.max(0) as usize..).unwrap_or(""));
        }
        out.extend(std::iter::repeat_n('0', scale - (out.len() - written)));
    }
    Ok(out)
}

fn is_text(data_type: &DataType) -> bool {
    match data_type {
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => true,
        DataType::Dictionary(_, values) => is_text(values),
        _ => false,
    }
}

fn is_binary(data_type: &DataType) -> bool {
    matches!(
        data_type,
        DataType::Binary
            | DataType::LargeBinary
            | DataType::BinaryView
            | DataType::FixedSizeBinary(_)
    )
}

/// Timestamp counts in `unit` as microseconds. What a nanosecond count holds below a
/// microsecond is dropped: MySQL keeps six digits.
fn micros(counts: &Int64Array, unit: TimeUnit, column: &str) -> Result<Int64Array, String> {
    let scale = |factor: i64| {
        counts.try_unary(|count| {
            count
                .checked_mul(factor)
                .ok_or_else(|| format!("column '{column}': {count} {unit:?}s is no time"))
        })
    };
    match unit {
        TimeUnit::Second => scale(1_000_000),
        TimeUnit::Millisecond => scale(1000),
        TimeUnit::Microsecond => Ok(counts.clone()),
        TimeUnit::Nanosecond => Ok(counts.unary(|count| count.div_euclid(1000))),
    }
}

/// Appends `text` as a JSON string.
pub fn json_string(text: &str, out: &mut Vec<u8>) {
    out.push(b'"');
    let bytes = text.as_bytes();
    let mut copied = 0;
    for (at, &byte) in bytes.iter().enumerate() {
        if byte >= 0x20 && byte != b'"' && byte != b'\\' {
            continue;
        }
        out.extend_from_slice(&bytes[copied..at]);
        copied = at + 1;
        match byte {
            b'"' => out.extend_from_slice(b"\\\""),
            b'\\' => out.extend_from_slice(b"\\\\"),
            b'\n' => out.extend_from_slice(b"\\n"),
            b'\r' => out.extend_from_slice(b"\\r"),
            b'\t' => out.extend_from_slice(b"\\t"),
            _ => {
                let _ = write!(out, "\\u{byte:04x}");
            }
        }
    }
    out.extend_from_slice(&bytes[copied..]);
    out.push(b'"');
}

// endregion

// region JSON to cells

/// One value of a reply, read for its column's kind.
#[derive(Clone, Debug, PartialEq)]
pub enum Cell {
    Null,
    Int(i64),
    /// An integer above the signed 64-bit range.
    UInt(u64),
    /// An integer beyond 64 bits, as its digits: only a column read without a kind gives one.
    BigInt(String),
    Float(f64),
    Bool(bool),
    Text(String),
    Bytes(Vec<u8>),
    /// A decimal as the server printed it, with every digit of its scale.
    Decimal(String),
    /// Days since 1970-01-01.
    Date(i32),
    /// Microseconds since 1970-01-01 00:00:00 on a wall clock without a zone.
    Datetime(i64),
    /// Microseconds since 1970-01-01 00:00:00 UTC.
    Timestamp(i64),
    /// An array or an object, which only a column read without a kind gives.
    Json(Value),
}

/// Reads one value for a column of `kind`, or by the shape of its JSON without a kind: an
/// integer, a number with a fraction or an exponent as a float, text, a truth value.
pub fn decode(kind: Option<&Kind>, value: Value) -> Result<Cell, String> {
    if value.is_null() {
        return Ok(Cell::Null);
    }
    let Some(kind) = kind else {
        return Ok(match value {
            Value::Number(number) => integer(&number).unwrap_or_else(|| {
                let text = number.as_str();
                if text.contains(['.', 'e', 'E']) {
                    Cell::Float(text.parse().unwrap_or(f64::NAN))
                } else {
                    Cell::BigInt(text.to_string())
                }
            }),
            Value::Bool(truth) => Cell::Bool(truth),
            Value::String(text) => Cell::Text(text),
            other => Cell::Json(other),
        });
    };
    let cell = match (kind, &value) {
        (Kind::Integer { .. } | Kind::Year, Value::Number(number)) => integer(number),
        (Kind::Boolean, Value::Number(number)) => match integer(number) {
            Some(Cell::Int(0)) => Some(Cell::Bool(false)),
            Some(_) => Some(Cell::Bool(true)),
            None => None,
        },
        (Kind::Boolean, Value::Bool(truth)) => Some(Cell::Bool(*truth)),
        // Through the shortest text of the 32-bit value, so that 1.1 reads as 1.1 whether the
        // server printed "1.1" or the double nearest to the stored float.
        (Kind::Float, Value::Number(number)) => number
            .as_str()
            .parse::<f32>()
            .ok()
            .and_then(|float| float.to_string().parse().ok())
            .map(Cell::Float),
        (Kind::Double, Value::Number(number)) => number.as_str().parse().ok().map(Cell::Float),
        (Kind::Decimal { .. }, Value::Number(number)) => decimal(number.as_str()),
        (Kind::Decimal { .. }, Value::String(text)) => decimal(text),
        (Kind::Bytes | Kind::Bit, Value::String(text)) => base64::engine::general_purpose::STANDARD
            .decode(text)
            .ok()
            .map(Cell::Bytes),
        (Kind::Date, Value::String(text)) => parse_date(text).map(Cell::Date),
        (Kind::Datetime, Value::String(text)) => parse_datetime(text).map(Cell::Datetime),
        (Kind::Timestamp, Value::String(text)) => parse_datetime(text).map(Cell::Timestamp),
        (Kind::Other, Value::Number(number)) => Some(Cell::Text(number.as_str().to_string())),
        (Kind::Text | Kind::ForeignText { .. } | Kind::Time | Kind::Other, Value::String(_)) => {
            match value {
                Value::String(text) => return Ok(Cell::Text(text)),
                _ => None,
            }
        }
        _ => None,
    };
    cell.ok_or_else(|| format!("{value} is not {}", kind.name()))
}

fn integer(number: &serde_json::Number) -> Option<Cell> {
    number
        .as_i64()
        .map(Cell::Int)
        .or_else(|| number.as_u64().map(Cell::UInt))
}

fn decimal(text: &str) -> Option<Cell> {
    let digits = text.strip_prefix('-').unwrap_or(text);
    let (whole, fraction) = digits.split_once('.').unwrap_or((digits, "0"));
    let numeric = |part: &str| !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit());
    (numeric(whole) && numeric(fraction)).then(|| Cell::Decimal(text.to_string()))
}

/// The years MySQL and Python both have dates for.
const YEARS: std::ops::RangeInclusive<i32> = 1..=9999;

/// The date `day` days after 1970-01-01, if it is one that MySQL and Python have.
pub fn date_of(day: i32) -> Option<NaiveDate> {
    NaiveDate::from_num_days_from_ce_opt(day.checked_add(EPOCH_DAY)?)
        .filter(|date| YEARS.contains(&date.year()))
}

/// The date and time `micros` microseconds after 1970-01-01 00:00:00, under the same condition.
pub fn time_of(micros: i64) -> Option<DateTime<Utc>> {
    DateTime::from_timestamp_micros(micros).filter(|time| YEARS.contains(&time.year()))
}

/// `YYYY-MM-DD` as days since 1970-01-01.
fn parse_date(text: &str) -> Option<i32> {
    let bytes = text.as_bytes();
    if bytes.len() != 10 || bytes[4] != b'-' || bytes[7] != b'-' {
        return None;
    }
    let year = digits(&bytes[0..4])? as i32;
    let date = NaiveDate::from_ymd_opt(year, digits(&bytes[5..7])?, digits(&bytes[8..10])?)?;
    YEARS
        .contains(&year)
        .then(|| date.num_days_from_ce() - EPOCH_DAY)
}

/// `YYYY-MM-DD HH:MM:SS` with up to six fractional digits, as microseconds since 1970.
fn parse_datetime(text: &str) -> Option<i64> {
    let bytes = text.as_bytes();
    if bytes.len() < 19 || bytes[10] != b' ' || bytes[13] != b':' || bytes[16] != b':' {
        return None;
    }
    let micros = match &bytes[19..] {
        [] => 0,
        [b'.', fraction @ ..] if (1..=6).contains(&fraction.len()) => {
            digits(fraction)? * 10u32.pow(6 - fraction.len() as u32)
        }
        _ => return None,
    };
    let (hour, minute, second) = (
        digits(&bytes[11..13])?,
        digits(&bytes[14..16])?,
        digits(&bytes[17..19])?,
    );
    if hour > 23 || minute > 59 || second > 59 {
        return None;
    }
    let day = i64::from(parse_date(&text[..10])?);
    let seconds = i64::from(hour * 3600 + minute * 60 + second);
    Some(day * MICROS_PER_DAY + seconds * 1_000_000 + i64::from(micros))
}

/// A date and time as a caller may write it, as microseconds since 1970 in UTC: `YYYY-MM-DD`,
/// then optionally a space or `T` and `HH:MM[:SS[.fraction]]`, then optionally `Z` or an
/// offset from UTC as `+HH`, `+HHMM` or `+HH:MM`. Without an offset the time is taken as it
/// stands. Digits of the fraction below a microsecond are dropped, as the server drops the
/// digits a column does not keep.
fn parse_given_time(text: &str) -> Option<i64> {
    let text = text.trim();
    let day = i64::from(parse_date(text.get(..10)?)?) * MICROS_PER_DAY;
    let Some(rest) = text[10..].strip_prefix([' ', 'T']) else {
        return text[10..].is_empty().then_some(day);
    };
    let (clock, offset) = match rest.strip_suffix('Z') {
        Some(clock) => (clock, 0),
        // The clock itself holds neither sign.
        None => match rest.rfind(['+', '-']) {
            Some(at) => {
                let (hours, minutes) = match &rest.as_bytes()[at + 1..] {
                    [h1, h2] => (digits(&[*h1, *h2])?, 0),
                    [h1, h2, m1, m2] | [h1, h2, b':', m1, m2] => {
                        (digits(&[*h1, *h2])?, digits(&[*m1, *m2])?)
                    }
                    _ => return None,
                };
                // No place on earth is further from UTC than fourteen hours.
                if hours > 14 || minutes > 59 {
                    return None;
                }
                let seconds = i64::from(hours * 3600 + minutes * 60);
                let east = rest.as_bytes()[at] == b'+';
                (&rest[..at], if east { seconds } else { -seconds })
            }
            None => (rest, 0),
        },
    };
    let clock = clock.as_bytes();
    if clock.len() < 5 || clock[2] != b':' {
        return None;
    }
    let (hour, minute) = (digits(&clock[0..2])?, digits(&clock[3..5])?);
    let (second, micros) = match &clock[5..] {
        [] => (0, 0),
        [b':', s1, s2] => (digits(&[*s1, *s2])?, 0),
        [b':', s1, s2, b'.', fraction @ ..] if !fraction.is_empty() => {
            if !fraction.iter().all(u8::is_ascii_digit) {
                return None;
            }
            let kept = &fraction[..fraction.len().min(6)];
            let micros = digits(kept)? * 10u32.pow(6 - kept.len() as u32);
            (digits(&[*s1, *s2])?, micros)
        }
        _ => return None,
    };
    if hour > 23 || minute > 59 || second > 59 {
        return None;
    }
    let seconds = i64::from(hour * 3600 + minute * 60 + second) - offset;
    Some(day + seconds * 1_000_000 + i64::from(micros))
}

fn digits(bytes: &[u8]) -> Option<u32> {
    bytes.iter().try_fold(0u32, |number, byte| {
        byte.is_ascii_digit()
            .then(|| number * 10 + u32::from(byte - b'0'))
    })
}

/// A row that was read: column names and cells, in the order the server sent the columns.
pub type Cells = Vec<(String, Cell)>;

/// Reads the rows of one table from the text of their JSON, without a tree of values between.
pub struct RowReader<'k> {
    kinds: HashMap<&'k str, &'k Kind>,
    /// The columns of the row before, by position: the rows of a reply have the same.
    seen: Vec<(String, Option<&'k Kind>)>,
}

impl<'k> RowReader<'k> {
    pub fn new(columns: &'k [Column]) -> RowReader<'k> {
        RowReader {
            kinds: columns
                .iter()
                .map(|column| (column.name.as_str(), &column.kind))
                .collect(),
            seen: Vec::new(),
        }
    }

    /// The cells of `{"data": {column: value, ...}}`, as `rows` gives them. `None` for a body
    /// that is not that or has a value its column cannot hold, for `rows` to say what is wrong.
    pub fn read(&mut self, body: &str) -> Option<Cells> {
        #[derive(Deserialize)]
        struct Body<'a> {
            #[serde(borrow)]
            data: Fields<'a>,
        }
        let fields = serde_json::from_str::<Object<Body>>(body).ok()?.0.data.0;
        let mut cells = Vec::with_capacity(fields.len());
        for (at, (name, value)) in fields.into_iter().enumerate() {
            if self.seen.get(at).is_none_or(|(known, _)| *known != name) {
                let kind = self.kinds.get(name.as_ref()).copied();
                self.seen.truncate(at);
                self.seen.push((name.to_string(), kind));
            }
            cells.push((name.into_owned(), cell(self.seen[at].1, value.get())?));
        }
        Some(cells)
    }
}

/// A `T` read from a JSON object only: a derived struct also takes an array of its fields.
pub struct Object<T>(pub T);

impl<'de, T: Deserialize<'de>> Deserialize<'de> for Object<T> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Members<T>(PhantomData<T>);
        impl<'de, T: Deserialize<'de>> Visitor<'de> for Members<T> {
            type Value = T;

            fn expecting(&self, out: &mut fmt::Formatter) -> fmt::Result {
                out.write_str("an object")
            }

            fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<T, A::Error> {
                T::deserialize(MapAccessDeserializer::new(map))
            }
        }
        deserializer
            .deserialize_map(Members(PhantomData))
            .map(Object)
    }
}

/// The members of a JSON object in their order, each with the text of its value.
struct Fields<'a>(Vec<(Cow<'a, str>, &'a RawValue)>);

impl<'de: 'a, 'a> Deserialize<'de> for Fields<'a> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Members;
        impl<'de> Visitor<'de> for Members {
            type Value = Vec<(Cow<'de, str>, &'de RawValue)>;

            fn expecting(&self, out: &mut fmt::Formatter) -> fmt::Result {
                out.write_str("an object")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut members = Vec::new();
                while let Some(Name(name)) = map.next_key()? {
                    members.push((name, map.next_value()?));
                }
                Ok(members)
            }
        }
        #[derive(Deserialize)]
        struct Name<'a>(#[serde(borrow)] Cow<'a, str>);
        deserializer.deserialize_map(Members).map(Fields)
    }
}

/// Reads the JSON `text` of one value, as `decode` does.
fn cell(kind: Option<&Kind>, text: &str) -> Option<Cell> {
    let quick = match kind {
        _ if text == "null" => Some(Cell::Null),
        Some(Kind::Integer { .. } | Kind::Year) => text.parse().ok().map(Cell::Int),
        // JSON has no other text that starts like a number, such as "inf" and "nan".
        Some(Kind::Double) if text.starts_with(|c: char| c == '-' || c.is_ascii_digit()) => {
            text.parse().ok().map(Cell::Float)
        }
        Some(Kind::Text) => text
            .strip_prefix('"')
            .and_then(|text| text.strip_suffix('"'))
            .filter(|text| !text.contains('\\'))
            .map(|text| Cell::Text(text.to_string())),
        _ => None,
    };
    quick.or_else(|| decode(kind, serde_json::from_str(text).ok()?).ok())
}

/// Reads rows cell by cell. A column that `columns` does not name is read without a kind. A
/// missing row stays missing.
pub fn rows(rows: Vec<Option<Row>>, columns: &[Column]) -> Result<Vec<Option<Cells>>, String> {
    let kinds: HashMap<&str, &Kind> = columns
        .iter()
        .map(|column| (column.name.as_str(), &column.kind))
        .collect();
    rows.into_iter()
        .map(|row| {
            let Some(row) = row else { return Ok(None) };
            row.into_iter()
                .map(|(name, value)| {
                    let kind = kinds.get(name.as_str()).copied();
                    let cell = decode(kind, value).map_err(|e| format!("column '{name}': {e}"))?;
                    Ok((name, cell))
                })
                .collect::<Result<Vec<_>, String>>()
                .map(Some)
        })
        .collect()
}

// endregion

// region cells to Arrow

/// One Arrow column per entry of `columns`, which gives its name and, when known, its kind; a
/// column without a kind gets the type its values have. One row per entry of `rows`: a missing
/// row is a row of nulls, and a column a row does not hold is null in it.
pub fn batch(
    rows: Vec<Option<Row>>,
    columns: &[(String, Option<Kind>)],
) -> Result<RecordBatch, String> {
    let count = rows.len();
    let mut cells: Vec<Vec<Cell>> = columns.iter().map(|_| Vec::with_capacity(count)).collect();
    let places: HashMap<&str, usize> = columns
        .iter()
        .enumerate()
        .map(|(index, (name, _))| (name.as_str(), index))
        .collect();
    for (at, row) in rows.into_iter().enumerate() {
        for (name, value) in row.into_iter().flatten() {
            let Some(&index) = places.get(name.as_str()) else {
                continue;
            };
            if cells[index].len() == at {
                let cell = decode(columns[index].1.as_ref(), value)
                    .map_err(|e| format!("column '{name}': {e}"))?;
                cells[index].push(cell);
            }
        }
        for column in &mut cells {
            if column.len() == at {
                column.push(Cell::Null);
            }
        }
    }
    let mut fields = Vec::with_capacity(columns.len());
    let mut arrays = Vec::with_capacity(columns.len());
    for ((name, kind), cells) in columns.iter().zip(cells) {
        let in_column = |error: String| format!("column '{name}': {error}");
        let data_type = match kind {
            Some(kind) => kind.arrow_type(),
            None => inferred(&cells).map_err(in_column)?,
        };
        arrays.push(array(&data_type, cells).map_err(in_column)?);
        fields.push(Field::new(name, data_type, true));
    }
    let options = RecordBatchOptions::new().with_row_count(Some(count));
    RecordBatch::try_new_with_options(Arc::new(Schema::new(fields)), arrays, &options)
        .map_err(|error| error.to_string())
}

/// The Arrow type of a column read without a kind.
fn inferred(cells: &[Cell]) -> Result<DataType, String> {
    let (mut integer, mut negative, mut large) = (false, false, false);
    let (mut float, mut text, mut truth, mut other) = (false, false, false, false);
    for cell in cells {
        match cell {
            Cell::Null => {}
            Cell::Int(value) => {
                integer = true;
                negative |= *value < 0;
            }
            Cell::UInt(_) => (integer, large) = (true, true),
            Cell::Float(_) => float = true,
            Cell::Text(_) => text = true,
            Cell::Bool(_) => truth = true,
            _ => other = true,
        }
    }
    let shapes = [integer || float, text, truth];
    if other || shapes.iter().filter(|&&seen| seen).count() > 1 || (large && negative && !float) {
        return Err("its values have no single Arrow type: name the column's type".to_string());
    }
    Ok(match (text, truth, float, large, integer) {
        (true, ..) => DataType::Utf8,
        (_, true, ..) => DataType::Boolean,
        (_, _, true, ..) => DataType::Float64,
        (_, _, _, true, _) => DataType::UInt64,
        (_, _, _, _, true) => DataType::Int64,
        _ => DataType::Null,
    })
}

/// Fails for more bytes than the 32-bit offsets of one Arrow string or binary array address.
fn check_bytes(lengths: impl Iterator<Item = usize>) -> Result<(), String> {
    let bytes: usize = lengths.sum();
    match i32::try_from(bytes) {
        Ok(_) => Ok(()),
        Err(_) => Err(format!(
            "its values have {bytes} bytes, more than one Arrow array holds: read fewer rows at \
             a time"
        )),
    }
}

fn array(data_type: &DataType, cells: Vec<Cell>) -> Result<ArrayRef, String> {
    check_bytes(cells.iter().map(|cell| match cell {
        Cell::Text(text) => text.len(),
        Cell::Bytes(bytes) => bytes.len(),
        _ => 0,
    }))?;
    let misplaced = |cell: &Cell| format!("{cell:?} does not fit Arrow {data_type}");
    Ok(match data_type {
        DataType::Null => Arc::new(NullArray::new(cells.len())),
        DataType::Int8 => integers::<Int8Type>(&cells)?,
        DataType::Int16 => integers::<Int16Type>(&cells)?,
        DataType::Int32 => integers::<Int32Type>(&cells)?,
        DataType::Int64 => integers::<Int64Type>(&cells)?,
        DataType::UInt8 => integers::<UInt8Type>(&cells)?,
        DataType::UInt16 => integers::<UInt16Type>(&cells)?,
        DataType::UInt32 => integers::<UInt32Type>(&cells)?,
        DataType::UInt64 => integers::<UInt64Type>(&cells)?,
        DataType::Float32 | DataType::Float64 => {
            let floats = cells
                .iter()
                .map(|cell| match cell {
                    Cell::Null => Ok(None),
                    Cell::Float(value) => Ok(Some(*value)),
                    Cell::Int(value) => Ok(Some(*value as f64)),
                    Cell::UInt(value) => Ok(Some(*value as f64)),
                    other => Err(misplaced(other)),
                })
                .collect::<Result<PrimitiveArray<Float64Type>, String>>()?;
            if data_type == &DataType::Float32 {
                Arc::new(floats.unary::<_, arrow::datatypes::Float32Type>(|value| value as f32))
            } else {
                Arc::new(floats)
            }
        }
        DataType::Decimal128(..) | DataType::Decimal256(..) => {
            let texts = cells
                .iter()
                .map(|cell| match cell {
                    Cell::Null => Ok(None),
                    Cell::Decimal(text) => Ok(Some(text.as_str())),
                    other => Err(misplaced(other)),
                })
                .collect::<Result<StringArray, String>>()?;
            let strict = CastOptions {
                safe: false,
                ..Default::default()
            };
            cast_with_options(&texts, data_type, &strict).map_err(|error| error.to_string())?
        }
        DataType::Utf8 => Arc::new(
            cells
                .iter()
                .map(|cell| match cell {
                    Cell::Null => Ok(None),
                    Cell::Text(text) => Ok(Some(text.as_str())),
                    other => Err(misplaced(other)),
                })
                .collect::<Result<StringArray, String>>()?,
        ),
        DataType::Binary => Arc::new(
            cells
                .iter()
                .map(|cell| match cell {
                    Cell::Null => Ok(None),
                    Cell::Bytes(bytes) => Ok(Some(bytes.as_slice())),
                    other => Err(misplaced(other)),
                })
                .collect::<Result<BinaryArray, String>>()?,
        ),
        DataType::Date32 => Arc::new(
            cells
                .iter()
                .map(|cell| match cell {
                    Cell::Null => Ok(None),
                    Cell::Date(day) => Ok(Some(*day)),
                    other => Err(misplaced(other)),
                })
                .collect::<Result<Date32Array, String>>()?,
        ),
        DataType::Timestamp(TimeUnit::Microsecond, zone) => {
            let micros = cells
                .iter()
                .map(|cell| match cell {
                    Cell::Null => Ok(None),
                    Cell::Datetime(micros) | Cell::Timestamp(micros) => Ok(Some(*micros)),
                    other => Err(misplaced(other)),
                })
                .collect::<Result<TimestampMicrosecondArray, String>>()?;
            Arc::new(match zone {
                Some(zone) => micros.with_timezone(zone.clone()),
                None => micros,
            })
        }
        DataType::Boolean => Arc::new(
            cells
                .iter()
                .map(|cell| match cell {
                    Cell::Null => Ok(None),
                    Cell::Bool(truth) => Ok(Some(*truth)),
                    other => Err(misplaced(other)),
                })
                .collect::<Result<BooleanArray, String>>()?,
        ),
        other => return Err(format!("no reading into Arrow {other}")),
    })
}

fn integers<T>(cells: &[Cell]) -> Result<ArrayRef, String>
where
    T: ArrowPrimitiveType,
    T::Native: TryFrom<i64> + TryFrom<u64>,
{
    let outside = |value: &dyn std::fmt::Display| format!("{value} does not fit {}", T::DATA_TYPE);
    let values = cells
        .iter()
        .map(|cell| match cell {
            Cell::Null => Ok(None),
            Cell::Int(value) => T::Native::try_from(*value)
                .map(Some)
                .map_err(|_| outside(value)),
            Cell::UInt(value) => T::Native::try_from(*value)
                .map(Some)
                .map_err(|_| outside(value)),
            other => Err(format!("{other:?} is not an integer")),
        })
        .collect::<Result<PrimitiveArray<T>, String>>()?;
    Ok(Arc::new(values))
}

// endregion

#[cfg(test)]
mod tests {
    use arrow::array::{
        Date64Array, Decimal128Array, DictionaryArray, FixedSizeBinaryArray, Int8Array, Int32Array,
        Time64MicrosecondArray, TimestampMillisecondArray, TimestampNanosecondArray,
        TimestampSecondArray,
    };
    use arrow::datatypes::Int32Type as Keys;
    use serde_json::json;

    use super::*;

    fn column(kind: Kind) -> Column {
        Column {
            name: "c".to_string(),
            kind,
        }
    }

    /// The JSON written for each row of `array` into a column of `kind`; `None` for a null.
    fn written(kind: Kind, array: ArrayRef) -> Vec<Option<String>> {
        let encoder = Encoder::new(&column(kind), &array).unwrap();
        (0..array.len())
            .map(|row| {
                (!encoder.is_null(row)).then(|| {
                    let mut out = Vec::new();
                    encoder.write(row, &mut out).unwrap();
                    String::from_utf8(out).unwrap()
                })
            })
            .collect()
    }

    fn one(kind: Kind, array: ArrayRef) -> String {
        written(kind, array)[0].clone().unwrap()
    }

    fn refused(kind: Kind, array: ArrayRef) -> String {
        match Encoder::new(&column(kind), &array) {
            Err(error) => error,
            Ok(encoder) => {
                let mut out = Vec::new();
                encoder.write(0, &mut out).unwrap_err()
            }
        }
    }

    const INT: Kind = Kind::Integer {
        bits: 32,
        unsigned: false,
    };

    fn integer_kind(bits: u8, unsigned: bool) -> Kind {
        Kind::Integer { bits, unsigned }
    }

    #[test]
    fn integers_are_written_bare_and_checked_against_the_column() {
        let values: ArrayRef = Arc::new(Int64Array::from(vec![Some(-5), None, Some(7)]));
        assert_eq!(
            written(INT, values),
            [Some("-5".to_string()), None, Some("7".to_string())]
        );
        let narrow: ArrayRef = Arc::new(Int8Array::from(vec![-128]));
        assert_eq!(one(integer_kind(8, false), narrow), "-128");
        let most: ArrayRef = Arc::new(UInt64Array::from(vec![u64::MAX]));
        assert_eq!(
            one(integer_kind(64, true), most.clone()),
            "18446744073709551615"
        );
        assert!(refused(integer_kind(64, false), most).contains("Int64"));
        let least: ArrayRef = Arc::new(Int64Array::from(vec![i64::MIN]));
        assert_eq!(one(integer_kind(64, false), least), "-9223372036854775808");
        for (bits, unsigned, value) in [
            (8, false, 128),
            (8, false, -129),
            (8, true, 256),
            (8, true, -1),
            (16, false, 32768),
            (24, false, 8388608),
            (24, true, 16777216),
            (32, false, 2147483648),
            (32, true, 4294967296),
        ] {
            let values: ArrayRef = Arc::new(Int64Array::from(vec![value]));
            let error = refused(integer_kind(bits, unsigned), values);
            assert!(
                error.contains("outside"),
                "{bits} {unsigned} {value}: {error}"
            );
        }
        let edge: ArrayRef = Arc::new(Int64Array::from(vec![16777215]));
        assert_eq!(one(integer_kind(24, true), edge), "16777215");
    }

    #[test]
    fn a_float_column_goes_into_an_integer_column_when_its_values_are_whole() {
        // What pandas makes of an integer column with a missing value.
        let values: ArrayRef = Arc::new(Float64Array::from(vec![Some(3.0), None, Some(-2.0)]));
        assert_eq!(
            written(INT, values),
            [Some("3".to_string()), None, Some("-2".to_string())]
        );
        let half: ArrayRef = Arc::new(Float64Array::from(vec![1.5]));
        assert!(refused(INT, half).contains("not a whole number"));
        let large: ArrayRef = Arc::new(Float64Array::from(vec![3e9]));
        assert!(refused(INT, large).contains("not a whole number"));
    }

    #[test]
    fn floats_are_written_as_the_shortest_text_that_reads_back() {
        let doubles: ArrayRef = Arc::new(Float64Array::from(vec![0.1, 10.0, 1e300, -2.5e-7]));
        let texts = written(Kind::Double, doubles);
        for (text, value) in texts.iter().zip([0.1, 10.0, 1e300, -2.5e-7]) {
            let text = text.as_ref().unwrap();
            assert_eq!(text.parse::<f64>().unwrap(), value, "{text}");
            assert!(text.len() < 12, "{text}");
        }
        let floats: ArrayRef = Arc::new(Float32Array::from(vec![1.1f32]));
        assert_eq!(one(Kind::Float, floats), "1.1");
        let from_double: ArrayRef = Arc::new(Float64Array::from(vec![1.1f64]));
        assert_eq!(one(Kind::Float, from_double), "1.1");
        let whole: ArrayRef = Arc::new(Int64Array::from(vec![4]));
        assert_eq!(one(Kind::Double, whole), "4.0");
        for value in [f64::NAN, f64::INFINITY] {
            let values: ArrayRef = Arc::new(Float64Array::from(vec![value]));
            assert!(refused(Kind::Double, values).contains("cannot be stored"));
        }
    }

    #[test]
    fn decimals_are_written_as_strings_with_every_digit() {
        let kind = Kind::Decimal {
            precision: 10,
            scale: 2,
            unsigned: false,
        };
        let exact: ArrayRef = Arc::new(
            Decimal128Array::from(vec![1250, -5, 1234567812])
                .with_precision_and_scale(12, 2)
                .unwrap(),
        );
        assert_eq!(
            written(kind.clone(), exact),
            [
                Some("\"12.50\"".to_string()),
                Some("\"-0.05\"".to_string()),
                Some("\"12345678.12\"".to_string())
            ]
        );
        let too_wide: ArrayRef = Arc::new(
            Decimal128Array::from(vec![123456789012])
                .with_precision_and_scale(12, 2)
                .unwrap(),
        );
        assert!(refused(kind.clone(), too_wide).contains("before the point"));
        let text: ArrayRef = Arc::new(StringArray::from(vec!["99999999.99"]));
        assert_eq!(one(kind.clone(), text), "\"99999999.99\"");
        let whole: ArrayRef = Arc::new(Int64Array::from(vec![12]));
        assert_eq!(one(kind.clone(), whole), "\"12.00\"");
        let float: ArrayRef = Arc::new(Float64Array::from(vec![12.5]));
        assert_eq!(one(kind.clone(), float), "\"12.50\"");
        let tiny: ArrayRef = Arc::new(Float64Array::from(vec![1e-7]));
        assert!(refused(kind.clone(), tiny).contains("decimals"));
        // More digits than the column, with nothing but zeros in the places it lacks.
        let wider: ArrayRef = Arc::new(
            Decimal128Array::from(vec![125000])
                .with_precision_and_scale(12, 4)
                .unwrap(),
        );
        assert_eq!(one(kind, wider), "\"12.50\"");
    }

    #[test]
    fn a_decimal_given_as_text_gets_the_digits_of_its_column() {
        let digits = |text: &str| decimal_text(text, 10, 2, false);
        for (text, sent) in [
            ("12.5", "12.50"),
            ("12.5000", "12.50"),
            ("1.25e1", "12.50"),
            ("125E-1", "12.50"),
            (" +12.5 ", "12.50"),
            (".5", "0.50"),
            ("12.", "12.00"),
            ("-0.05", "-0.05"),
            ("-0.000", "0.00"),
            ("0012.5", "12.50"),
            ("1200", "1200.00"),
            ("99999999.99", "99999999.99"),
            ("0", "0.00"),
        ] {
            assert_eq!(digits(text).as_deref(), Ok(sent), "{text}");
        }
        for text in ["12.505", "1.005", "0.30000000000000004", "1e-7"] {
            assert!(digits(text).unwrap_err().contains("decimals"), "{text}");
        }
        for text in ["123456789.1", "1e9", "100000000"] {
            assert!(
                digits(text).unwrap_err().contains("before the point"),
                "{text}"
            );
        }
        for text in [
            "12.50xyz", "", "-", ".", "1e", "1e1.5", "1,5", "NaN", "0x10", "1 2",
        ] {
            assert!(
                digits(text).unwrap_err().contains("not a decimal"),
                "{text}"
            );
        }
        assert_eq!(
            decimal_text("12.4", 5, 0, false).unwrap_err(),
            "\"12.4\" has more than the 0 decimals of the column"
        );
        assert_eq!(decimal_text("-12", 5, 0, false).as_deref(), Ok("-12"));
        assert!(
            decimal_text("-0.01", 6, 2, true)
                .unwrap_err()
                .contains("is negative")
        );
        assert_eq!(decimal_text("-0", 6, 2, true).as_deref(), Ok("0.00"));
        assert_eq!(decimal_text("1e-30", 65, 30, false).unwrap().len(), 32);
    }

    #[test]
    fn a_float_for_an_integer_column_is_held_to_the_columns_range() {
        let largest = 18_446_744_073_709_551_616.0; // 2 to the power of 64
        for (bits, unsigned, value) in [
            (64, true, largest),
            (64, false, largest / 2.0),
            (64, false, -largest),
            (32, true, 4_294_967_296.0),
            (8, false, 128.0),
            (8, true, -1.0),
        ] {
            let values: ArrayRef = Arc::new(Float64Array::from(vec![value]));
            let error = refused(integer_kind(bits, unsigned), values);
            assert!(
                error.contains("not a whole number"),
                "{bits} {unsigned} {value}: {error}"
            );
        }
        let edges: ArrayRef = Arc::new(Float64Array::from(vec![largest / 2.0]));
        assert_eq!(one(integer_kind(64, true), edges), "9223372036854775808");
        let least: ArrayRef = Arc::new(Float64Array::from(vec![-largest / 2.0]));
        assert_eq!(one(integer_kind(64, false), least), "-9223372036854775808");
        let small: ArrayRef = Arc::new(Float64Array::from(vec![127.0]));
        assert_eq!(one(integer_kind(8, false), small), "127");
    }

    #[test]
    fn text_goes_to_a_column_of_another_character_set_only_as_ascii() {
        let latin = Kind::new("string", 0, false, 0, 0, "latin1").unwrap();
        let values: ArrayRef = Arc::new(StringArray::from(vec!["plain", "sn\u{f6}"]));
        let encoder = Encoder::new(&column(latin.clone()), &values).unwrap();
        let mut out = Vec::new();
        encoder.write(0, &mut out).unwrap();
        assert_eq!(out, b"\"plain\"");
        let error = encoder.write(1, &mut out).unwrap_err();
        assert!(
            error.contains("is not ASCII") && error.contains("latin1"),
            "{error}"
        );
        let wide = Kind::new("string", 0, false, 0, 0, "utf16").unwrap();
        assert!(refused(wide, values.clone()).contains("character set utf16"));
        for charset in ["", "utf8mb4", "utf8mb3", "utf8"] {
            assert_eq!(
                Kind::new("text", 0, false, 0, 0, charset).unwrap(),
                Kind::Text
            );
        }
        // Reading converts on the server, so every character set reads as text.
        assert_eq!(
            cell(latin, json!("sn\u{f6}")),
            Cell::Text("sn\u{f6}".to_string())
        );
    }

    #[test]
    fn a_time_given_as_text_is_written_as_the_utc_time_it_names() {
        let sent = |text: &str| {
            let values: ArrayRef = Arc::new(StringArray::from(vec![text]));
            let encoder = Encoder::new(&column(Kind::Timestamp), &values).unwrap();
            let mut out = Vec::new();
            encoder
                .write(0, &mut out)
                .map(|_| String::from_utf8(out).unwrap())
        };
        for (text, written) in [
            ("2026-01-02 12:00:00", "2026-01-02 12:00:00.000000"),
            ("2026-01-02 12:00:00+02:00", "2026-01-02 10:00:00.000000"),
            ("2026-01-02T12:00:00Z", "2026-01-02 12:00:00.000000"),
            ("2026-01-02 12:00:00.5-0130", "2026-01-02 13:30:00.500000"),
            ("2026-01-02 00:30+01", "2026-01-01 23:30:00.000000"),
            ("2026-01-02 12:00", "2026-01-02 12:00:00.000000"),
            ("2026-01-02", "2026-01-02 00:00:00.000000"),
            (
                " 2026-01-02 12:00:00.1234567891234 ",
                "2026-01-02 12:00:00.123456",
            ),
        ] {
            assert_eq!(sent(text), Ok(format!("\"{written}\"")), "{text}");
        }
        for text in [
            "yesterday",
            "2026-13-01 00:00:00",
            "2026-01-02 25:00:00",
            "2026-01-02 12:60:00",
            "20260102120000",
            "2026-01-02 12:00:00+25:00",
            "2026-01-02 12:00:00+0a",
            "2026-01-02 12:00:00 UTC",
            "2026-01-02 12:00:00.",
            "2026-01-02 12:00:00.5x",
            "2026-01-02X12:00:00",
            "2026-01-02 1:00",
        ] {
            assert!(
                sent(text).unwrap_err().contains("is not a date and time"),
                "{text}"
            );
        }
        let day: ArrayRef = Arc::new(StringArray::from(vec!["2026-01-02", "2026-1-2"]));
        let encoder = Encoder::new(&column(Kind::Date), &day).unwrap();
        let mut out = Vec::new();
        encoder.write(0, &mut out).unwrap();
        assert_eq!(out, b"\"2026-01-02\"");
        assert!(
            encoder
                .write(1, &mut out)
                .unwrap_err()
                .contains("is not a date as")
        );
    }

    #[test]
    fn strings_are_escaped_for_json() {
        let values: ArrayRef = Arc::new(StringArray::from(vec![
            "plain",
            "say \"hi\" \\ there",
            "line\nbreak\ttab\u{1}",
            "snö ✓",
            "",
        ]));
        let texts = written(Kind::Text, values);
        let read: Vec<String> = texts
            .iter()
            .map(|text| serde_json::from_str(text.as_ref().unwrap()).unwrap())
            .collect();
        assert_eq!(
            read,
            [
                "plain",
                "say \"hi\" \\ there",
                "line\nbreak\ttab\u{1}",
                "snö ✓",
                ""
            ]
        );
        assert_eq!(texts[2].as_deref(), Some("\"line\\nbreak\\ttab\\u0001\""));
        let dictionary: DictionaryArray<Keys> = vec!["a", "b", "a"].into_iter().collect();
        assert_eq!(
            written(Kind::Text, Arc::new(dictionary))[2].as_deref(),
            Some("\"a\"")
        );
        let number: ArrayRef = Arc::new(Int64Array::from(vec![1]));
        assert!(refused(Kind::Text, number).contains("cannot take Arrow Int64"));
    }

    #[test]
    fn binaries_are_written_as_base64() {
        let values: ArrayRef = Arc::new(BinaryArray::from(vec![&[0u8, 255, 16][..], &[][..]]));
        assert_eq!(
            written(Kind::Bytes, values),
            [Some("\"AP8Q\"".to_string()), Some("\"\"".to_string())]
        );
        let fixed: ArrayRef =
            Arc::new(FixedSizeBinaryArray::try_from_iter(vec![[1u8, 2]].into_iter()).unwrap());
        assert_eq!(one(Kind::Bytes, fixed), "\"AQI=\"");
        let text: ArrayRef = Arc::new(StringArray::from(vec!["AQI="]));
        assert!(refused(Kind::Bytes, text).contains("cannot take Arrow Utf8"));
    }

    #[test]
    fn dates_and_times_are_written_as_mysql_reads_them() {
        let day: ArrayRef = Arc::new(Date32Array::from(vec![0, 20_454, -1]));
        assert_eq!(
            written(Kind::Date, day),
            [
                Some("\"1970-01-01\"".to_string()),
                Some("\"2026-01-01\"".to_string()),
                Some("\"1969-12-31\"".to_string())
            ]
        );
        let millis: ArrayRef = Arc::new(Date64Array::from(vec![86_400_000]));
        assert_eq!(one(Kind::Date, millis), "\"1970-01-02\"");
        let micros = 1_767_323_045_123_456; // 2026-01-02 03:04:05.123456 UTC
        let naive: ArrayRef = Arc::new(TimestampMicrosecondArray::from(vec![micros]));
        assert_eq!(
            one(Kind::Datetime, naive.clone()),
            "\"2026-01-02 03:04:05.123456\""
        );
        assert_eq!(
            one(Kind::Timestamp, naive),
            "\"2026-01-02 03:04:05.123456\""
        );
        let zoned: ArrayRef = Arc::new(
            TimestampMicrosecondArray::from(vec![micros]).with_timezone("Europe/Stockholm"),
        );
        assert_eq!(
            one(Kind::Timestamp, zoned),
            "\"2026-01-02 03:04:05.123456\""
        );
        let nanos: ArrayRef = Arc::new(TimestampNanosecondArray::from(vec![
            micros * 1000 + 999,
            -1,
        ]));
        assert_eq!(
            written(Kind::Datetime, nanos),
            [
                Some("\"2026-01-02 03:04:05.123456\"".to_string()),
                Some("\"1969-12-31 23:59:59.999999\"".to_string())
            ]
        );
        let millis: ArrayRef = Arc::new(TimestampMillisecondArray::from(vec![1500]));
        assert_eq!(
            one(Kind::Datetime, millis),
            "\"1970-01-01 00:00:01.500000\""
        );
        let seconds: ArrayRef = Arc::new(TimestampSecondArray::from(vec![60]));
        assert_eq!(
            one(Kind::Datetime, seconds),
            "\"1970-01-01 00:01:00.000000\""
        );
        let day: ArrayRef = Arc::new(Date32Array::from(vec![1]));
        assert_eq!(one(Kind::Datetime, day), "\"1970-01-02 00:00:00.000000\"");
        let text: ArrayRef = Arc::new(StringArray::from(vec!["2026-01-02 03:04:05"]));
        assert_eq!(one(Kind::Datetime, text), "\"2026-01-02 03:04:05.000000\"");
        let time: ArrayRef = Arc::new(Time64MicrosecondArray::from(vec![3_723_000_004]));
        assert_eq!(one(Kind::Time, time), "\"01:02:03.000004\"");
        for text in [
            "838:59:59",
            "-838:59:59.000",
            "838:59:58.999999",
            "0:00",
            "10:11:12.5",
        ] {
            let time: ArrayRef = Arc::new(StringArray::from(vec![text]));
            assert_eq!(one(Kind::Time, time), format!("{text:?}"));
        }
        for text in [
            "839:00:00",
            "-839:00:00",
            "838:59:59.1",
            "1000:00:00",
            "10:60:00",
            "10:00:60",
            "101112",
            "1 10:00:00",
            "10:00:00 ",
            "10:00:00.",
            "10:0:0",
            "",
        ] {
            let time: ArrayRef = Arc::new(StringArray::from(vec![text]));
            assert!(
                refused(Kind::Time, time).contains("is not a time"),
                "{text}"
            );
        }
        let edges = [1, i64::from(i32::MAX)];
        let seen: ArrayRef = Arc::new(TimestampSecondArray::from(edges.to_vec()));
        assert_eq!(
            written(Kind::Timestamp, seen),
            [
                Some("\"1970-01-01 00:00:01.000000\"".to_string()),
                Some("\"2038-01-19 03:14:07.000000\"".to_string())
            ]
        );
        for seconds in [0, -1, edges[1] + 1] {
            let seen: ArrayRef = Arc::new(TimestampSecondArray::from(vec![seconds]));
            assert!(refused(Kind::Timestamp, seen.clone()).contains("is outside"));
            one(Kind::Datetime, seen);
        }
        let years: ArrayRef = Arc::new(Int64Array::from(vec![1901, 2155]));
        assert_eq!(
            written(Kind::Year, years),
            [Some("1901".to_string()), Some("2155".to_string())]
        );
        for year in [0, 1900, 2156] {
            let years: ArrayRef = Arc::new(Int64Array::from(vec![year]));
            assert!(refused(Kind::Year, years).contains("is outside 1901 to 2155"));
        }
        let far: ArrayRef = Arc::new(TimestampSecondArray::from(vec![i64::MAX]));
        assert!(refused(Kind::Datetime, far).contains("is no time"));
        let number: ArrayRef = Arc::new(Int64Array::from(vec![1]));
        assert!(refused(Kind::Date, number).contains("cannot take Arrow Int64"));
    }

    #[test]
    fn booleans_are_written_as_one_and_zero() {
        let truths: ArrayRef = Arc::new(BooleanArray::from(vec![Some(true), Some(false), None]));
        let expected = [Some("1".to_string()), Some("0".to_string()), None];
        assert_eq!(written(Kind::Boolean, truths.clone()), expected);
        assert_eq!(written(integer_kind(8, false), truths), expected);
        let number: ArrayRef = Arc::new(Int32Array::from(vec![1]));
        assert_eq!(one(Kind::Boolean, number), "1");
    }

    #[test]
    fn a_column_of_the_null_type_has_no_value_for_any_kind() {
        let nothing: ArrayRef = Arc::new(NullArray::new(2));
        for kind in [INT, Kind::Text, Kind::Date, Kind::Bytes] {
            assert_eq!(written(kind, nothing.clone()), [None, None]);
        }
    }

    #[test]
    fn a_kind_the_server_cannot_write_is_refused() {
        let values: ArrayRef = Arc::new(BinaryArray::from(vec![&[1u8][..]]));
        assert!(refused(Kind::Bit, values.clone()).contains("cannot write"));
        assert!(refused(Kind::Other, values).contains("cannot write"));
    }

    fn cell(kind: Kind, value: Value) -> Cell {
        decode(Some(&kind), value).unwrap()
    }

    /// A value as it is in a reply: parsed from text, so that a number keeps its digits.
    fn parsed(text: &str) -> Value {
        serde_json::from_str(text).unwrap()
    }

    #[test]
    fn integers_are_read_up_to_unsigned_64_bits() {
        assert_eq!(cell(INT, json!(-7)), Cell::Int(-7));
        assert_eq!(
            cell(integer_kind(64, true), parsed("18446744073709551615")),
            Cell::UInt(u64::MAX)
        );
        assert_eq!(
            cell(integer_kind(64, false), parsed("-9223372036854775808")),
            Cell::Int(i64::MIN)
        );
        assert!(decode(Some(&INT), parsed("1.5")).is_err());
        assert!(decode(Some(&INT), json!("7")).is_err());
        assert_eq!(cell(INT, Value::Null), Cell::Null);
    }

    #[test]
    fn a_whole_number_float_arrives_as_an_integer_and_is_read_as_a_float() {
        assert_eq!(cell(Kind::Double, parsed("10")), Cell::Float(10.0));
        assert_eq!(cell(Kind::Float, parsed("10")), Cell::Float(10.0));
        assert_eq!(cell(Kind::Double, parsed("1e30")), Cell::Float(1e30));
        assert_eq!(cell(Kind::Double, parsed("0.1")), Cell::Float(0.1));
    }

    #[test]
    fn a_float_reads_the_same_from_a_key_read_and_from_a_scan() {
        // A key read prints the FLOAT 1.1 as 1.1, a scan as the double nearest to the float.
        assert_eq!(cell(Kind::Float, parsed("1.1")), Cell::Float(1.1));
        assert_eq!(
            cell(Kind::Float, parsed("1.100000023841858")),
            Cell::Float(1.1)
        );
    }

    #[test]
    fn a_decimal_keeps_its_digits_as_a_number_or_a_string() {
        let kind = Kind::Decimal {
            precision: 10,
            scale: 2,
            unsigned: false,
        };
        assert_eq!(
            cell(kind.clone(), parsed("12.50")),
            Cell::Decimal("12.50".to_string())
        );
        assert_eq!(
            cell(kind.clone(), json!("-0.05")),
            Cell::Decimal("-0.05".to_string())
        );
        assert_eq!(
            cell(kind.clone(), parsed("7")),
            Cell::Decimal("7".to_string())
        );
        assert!(decode(Some(&kind), json!("1e5")).is_err());
        assert!(decode(Some(&kind), json!("abc")).is_err());
    }

    #[test]
    fn text_binary_and_boolean_values_are_read() {
        assert_eq!(
            cell(Kind::Text, json!("snö")),
            Cell::Text("snö".to_string())
        );
        assert_eq!(
            cell(Kind::Time, json!("-12:00:01")),
            Cell::Text("-12:00:01".to_string())
        );
        assert_eq!(
            cell(Kind::Bytes, json!("AP8Q")),
            Cell::Bytes(vec![0, 255, 16])
        );
        assert_eq!(cell(Kind::Bit, json!("AQ==")), Cell::Bytes(vec![1]));
        assert!(decode(Some(&Kind::Bytes), json!("not base64!")).is_err());
        assert_eq!(cell(Kind::Boolean, json!(1)), Cell::Bool(true));
        assert_eq!(cell(Kind::Boolean, json!(0)), Cell::Bool(false));
        assert_eq!(cell(Kind::Boolean, json!(true)), Cell::Bool(true));
        assert!(decode(Some(&Kind::Text), json!(5)).is_err());
        assert_eq!(cell(Kind::Other, json!(5)), Cell::Text("5".to_string()));
    }

    #[test]
    fn dates_and_times_are_read_with_their_fraction() {
        assert_eq!(cell(Kind::Date, json!("2026-01-01")), Cell::Date(20_454));
        assert_eq!(cell(Kind::Date, json!("1969-12-31")), Cell::Date(-1));
        let micros = 1_767_323_045_123_456;
        assert_eq!(
            cell(Kind::Datetime, json!("2026-01-02 03:04:05.123456")),
            Cell::Datetime(micros)
        );
        assert_eq!(
            cell(Kind::Timestamp, json!("2026-01-02 03:04:05.1234")),
            Cell::Timestamp(micros - 56)
        );
        assert_eq!(
            cell(Kind::Datetime, json!("2026-01-02 03:04:05")),
            Cell::Datetime(micros - 123_456)
        );
        for text in [
            "0000-00-00",
            "2026-02-30",
            "2026-01-02T03:04:05",
            "2026-01-02 24:00:00",
            "2026-01-02 03:04:05.1234567",
        ] {
            assert!(
                decode(Some(&Kind::Datetime), json!(text)).is_err(),
                "{text}"
            );
        }
        assert!(decode(Some(&Kind::Date), json!("0000-00-00")).is_err());
    }

    #[test]
    fn a_value_without_a_kind_is_read_by_its_shape() {
        assert_eq!(decode(None, parsed("21")).unwrap(), Cell::Int(21));
        assert_eq!(decode(None, parsed("10.5000")).unwrap(), Cell::Float(10.5));
        assert_eq!(
            decode(None, parsed("18446744073709551615")).unwrap(),
            Cell::UInt(u64::MAX)
        );
        assert_eq!(
            decode(None, parsed("123456789012345678901234567890")).unwrap(),
            Cell::BigInt("123456789012345678901234567890".to_string())
        );
        assert_eq!(
            decode(None, json!("a")).unwrap(),
            Cell::Text("a".to_string())
        );
        assert_eq!(decode(None, json!(true)).unwrap(), Cell::Bool(true));
        assert_eq!(decode(None, json!([1])).unwrap(), Cell::Json(json!([1])));
    }

    #[test]
    fn more_bytes_than_an_arrow_array_addresses_are_refused() {
        let most = i32::MAX as usize;
        assert_eq!(check_bytes([most - 1, 1].into_iter()), Ok(()));
        let error = check_bytes([most, 1].into_iter()).unwrap_err();
        assert!(error.contains("read fewer rows"), "{error}");
    }

    fn row(text: &str) -> Option<Row> {
        Some(serde_json::from_str(text).unwrap())
    }

    #[test]
    fn rows_keep_the_servers_column_order_and_unknown_columns() {
        let columns = [Column {
            name: "day".to_string(),
            kind: Kind::Date,
        }];
        let read = rows(
            vec![row(r#"{"extra": 10, "day": "1970-01-02"}"#), None],
            &columns,
        )
        .unwrap();
        assert_eq!(
            read,
            [
                Some(vec![
                    ("extra".to_string(), Cell::Int(10)),
                    ("day".to_string(), Cell::Date(1))
                ]),
                None
            ]
        );
        let error = rows(vec![row(r#"{"day": 5}"#)], &columns).unwrap_err();
        assert_eq!(error, "column 'day': 5 is not a date");
    }

    #[test]
    fn a_row_reads_the_same_with_and_without_a_tree_of_values() {
        let kinds = [
            integer_kind(64, false),
            integer_kind(64, true),
            Kind::Double,
            Kind::Float,
            Kind::Text,
            Kind::Boolean,
            Kind::Decimal {
                precision: 10,
                scale: 2,
                unsigned: false,
            },
            Kind::Date,
            Kind::Datetime,
            Kind::Bytes,
            Kind::Other,
        ];
        let values = [
            "null",
            "0",
            "-0",
            "-7",
            "9223372036854775807",
            "9223372036854775808",
            "18446744073709551616",
            "1.0",
            "-1.5e3",
            "1e999",
            "0.1",
            "true",
            r#""""#,
            r#""plain""#,
            r#""å 数""#,
            r#""a \"quoted\" \u00e5\n""#,
            r#""null""#,
            r#""12.50""#,
            r#""nan""#,
            r#""2026-12-26""#,
            r#""2026-12-26 01:02:03.5""#,
            r#""AAE=""#,
            "[1, 2]",
            r#"{"a": 1}"#,
        ];
        for kind in kinds.iter().map(Some).chain([None]) {
            let columns: Vec<Column> = kind.cloned().map(column).into_iter().collect();
            for value in values {
                let row = format!(r#"{{"c": {value}, "other": 1}}"#);
                let slow = rows(vec![Some(serde_json::from_str(&row).unwrap())], &columns);
                let mut reader = RowReader::new(&columns);
                for _ in 0..2 {
                    let quick = reader.read(&format!(r#"{{"data": {row}}}"#));
                    assert_eq!(
                        quick,
                        slow.clone().ok().map(|mut rows| rows.remove(0).unwrap()),
                        "{value} as {kind:?}"
                    );
                }
            }
        }
        let mut reader = RowReader::new(&[]);
        for (body, first) in [
            (r#"{"data": {"a": 1, "b": 2}}"#, "a"),
            (r#"{"data": {"b": 1}}"#, "b"),
        ] {
            assert_eq!(reader.read(body).unwrap()[0].0, first);
        }
        for body in ["null", "{}", r#"{"data": null}"#, r#"{"data": [1]}"#] {
            assert_eq!(reader.read(body), None);
        }
    }

    #[test]
    fn a_batch_has_the_arrow_type_of_each_column() {
        let kinds = [
            ("id", integer_kind(64, true)),
            ("small", integer_kind(8, false)),
            (
                "price",
                Kind::Decimal {
                    precision: 10,
                    scale: 2,
                    unsigned: false,
                },
            ),
            ("ratio", Kind::Float),
            ("name", Kind::Text),
            ("raw", Kind::Bytes),
            ("day", Kind::Date),
            ("at", Kind::Datetime),
            ("seen", Kind::Timestamp),
            ("ok", Kind::Boolean),
        ];
        let columns: Vec<(String, Option<Kind>)> = kinds
            .iter()
            .map(|(name, kind)| (name.to_string(), Some(kind.clone())))
            .collect();
        let rows = vec![
            row(
                r#"{"id": 18446744073709551615, "small": -3, "price": 12.50, "ratio": 1.1,
                    "name": "a", "raw": "AP8Q", "day": "1970-01-02",
                    "at": "1970-01-01 00:00:01.5", "seen": "1970-01-01 00:00:02", "ok": 1}"#,
            ),
            None,
            row(r#"{"id": 1, "price": "-0.05", "name": null}"#),
        ];
        let batch = batch(rows, &columns).unwrap();
        assert_eq!(batch.num_rows(), 3);
        let schema = batch.schema();
        let types: Vec<&DataType> = schema.fields().iter().map(|f| f.data_type()).collect();
        assert_eq!(
            types,
            [
                &DataType::UInt64,
                &DataType::Int8,
                &DataType::Decimal128(10, 2),
                &DataType::Float32,
                &DataType::Utf8,
                &DataType::Binary,
                &DataType::Date32,
                &DataType::Timestamp(TimeUnit::Microsecond, None),
                &DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
                &DataType::Boolean
            ]
        );
        let ids = batch.column(0).as_primitive::<UInt64Type>();
        assert_eq!(ids.value(0), u64::MAX);
        assert!(ids.is_null(1));
        assert_eq!(ids.value(2), 1);
        let prices = batch
            .column(2)
            .as_primitive::<arrow::datatypes::Decimal128Type>();
        assert_eq!((prices.value(0), prices.value(2)), (1250, -5));
        let ratios = batch
            .column(3)
            .as_primitive::<arrow::datatypes::Float32Type>();
        assert_eq!(ratios.value(0), 1.1f32);
        assert!(batch.column(4).is_null(2));
        assert_eq!(batch.column(5).as_binary::<i32>().value(0), [0, 255, 16]);
        let at = batch
            .column(7)
            .as_primitive::<arrow::datatypes::TimestampMicrosecondType>();
        assert_eq!(at.value(0), 1_500_000);
        assert!(batch.column(9).as_boolean().value(0));
        assert_eq!(batch.column(9).null_count(), 2);
    }

    #[test]
    fn a_value_too_large_for_its_arrow_type_is_an_error() {
        let columns = [("small".to_string(), Some(integer_kind(8, false)))];
        let error = batch(vec![row(r#"{"small": 300}"#)], &columns).unwrap_err();
        assert_eq!(error, "column 'small': 300 does not fit Int8");
    }

    #[test]
    fn a_column_without_a_kind_gets_the_type_of_its_values() {
        let columns: Vec<(String, Option<Kind>)> = ["n", "big", "avg", "mixed", "name", "none"]
            .iter()
            .map(|name| (name.to_string(), None))
            .collect();
        let rows = vec![
            row(
                r#"{"n": 2, "big": 18446744073709551615, "avg": 10.5000, "mixed": 1,
                    "name": "a", "none": null}"#,
            ),
            row(r#"{"n": -1, "big": 3, "avg": 2, "mixed": 0.5, "name": null, "none": null}"#),
        ];
        let batch = batch(rows, &columns).unwrap();
        let schema = batch.schema();
        let types: Vec<&DataType> = schema.fields().iter().map(|f| f.data_type()).collect();
        assert_eq!(
            types,
            [
                &DataType::Int64,
                &DataType::UInt64,
                &DataType::Float64,
                &DataType::Float64,
                &DataType::Utf8,
                &DataType::Null
            ]
        );
        assert_eq!(batch.column(2).as_primitive::<Float64Type>().value(1), 2.0);
        let clash = [("x".to_string(), None)];
        let error = batch_error(vec![row(r#"{"x": 1}"#), row(r#"{"x": "a"}"#)], &clash);
        assert!(error.contains("name the column's type"), "{error}");
    }

    fn batch_error(rows: Vec<Option<Row>>, columns: &[(String, Option<Kind>)]) -> String {
        batch(rows, columns).unwrap_err()
    }

    #[test]
    fn kinds_come_from_schema_types() {
        assert_eq!(
            Kind::new("integer", 24, true, 0, 0, "").unwrap(),
            integer_kind(24, true)
        );
        assert_eq!(Kind::new("year", 0, false, 0, 0, "").unwrap(), Kind::Year);
        assert_eq!(
            Kind::new("decimal", 0, false, 65, 30, "")
                .unwrap()
                .arrow_type(),
            DataType::Decimal256(65, 30)
        );
        assert_eq!(Kind::new("blob", 0, false, 0, 0, "").unwrap(), Kind::Bytes);
        assert_eq!(Kind::new("text", 0, false, 0, 0, "").unwrap(), Kind::Text);
        assert!(Kind::new("integer", 12, false, 0, 0, "").is_err());
        assert!(Kind::new("decimal", 0, false, 0, 0, "").is_err());
        assert!(Kind::new("geometry", 0, false, 0, 0, "").is_err());
    }
}
