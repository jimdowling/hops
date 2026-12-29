// Copyright 2026 Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

//! The rows of a reply in one pass over its text.
//!
//! This reads the form the server writes: every row of a table has the same columns in the same
//! order, and strings seldom hold an escape. Text stays in the reply and a value is read for its
//! column's kind where it stands. For anything else the functions return `None`, and the caller
//! reads the reply again with `serde_json`, which also says what is wrong with it.

use std::ops::Range;

use crate::convert::{self, Cell, Kind};

/// What gives the kind of a column by its name, `None` for a column that is read without one.
pub type KindOf<'a, 'k> = &'a dyn Fn(&str) -> Option<&'k Kind>;

/// One value of a row.
#[derive(Debug, PartialEq)]
pub enum Field {
    Null,
    Int(i64),
    Float(f64),
    /// A string without escapes, by its place in the reply.
    Text(Range<u32>),
    /// The text of a date and time that exists, with no, three or six digits of fraction.
    Datetime(Range<u32>),
    /// The same for a time in UTC.
    Timestamp(Range<u32>),
    Cell(Cell),
}

/// Rows with the same columns.
#[derive(Debug, Default)]
pub struct Rows {
    pub names: Vec<String>,
    /// For each row, whether it was found. Only those that were have fields.
    pub found: Vec<bool>,
    /// The fields of the rows found, row after row.
    pub fields: Vec<Field>,
}

struct Reader<'a> {
    text: &'a str,
    bytes: &'a [u8],
    at: usize,
}

/// Reads the reply to a batch read, whose operations are of `parts`: for each the number of
/// reads and what gives a column's kind. Returns the rows of each part.
pub fn batch(text: &str, parts: &[(usize, KindOf)]) -> Option<Vec<Rows>> {
    let mut reader = Reader::new(text)?;
    reader.token(b'{')?;
    reader.name("result")?;
    reader.token(b'[')?;
    let mut first = true;
    let mut read = Vec::with_capacity(parts.len());
    for (count, kind_of) in parts {
        let mut rows = Rows::default();
        let mut kinds = Vec::new();
        for _ in 0..*count {
            if !first {
                reader.token(b',')?;
            }
            first = false;
            reader.token(b'{')?;
            reader.name("code")?;
            let found = match reader.scalar()? {
                "200" => true,
                "404" => false,
                _ => return None,
            };
            reader.token(b',')?;
            reader.name("body")?;
            reader.token(b'{')?;
            if reader.name("operationId").is_some() {
                reader.string()?;
                reader.token(b',')?;
            }
            reader.name("data")?;
            if found {
                reader.row(&mut rows, &mut kinds, kind_of, *count)?;
            } else {
                reader.token(b'{')?;
                reader.token(b'}')?;
            }
            rows.found.push(found);
            reader.token(b'}')?;
            reader.token(b'}')?;
        }
        read.push(rows);
    }
    reader.token(b']')?;
    reader.token(b'}')?;
    reader.end()?;
    Some(read)
}

/// Reads `{"data": [{column: value, ...}, ...]}`, the reply to a RonSQL statement.
pub fn data(text: &str, kind_of: KindOf) -> Option<Rows> {
    let mut reader = Reader::new(text)?;
    let mut rows = Rows::default();
    let mut kinds = Vec::new();
    reader.token(b'{')?;
    reader.name("data")?;
    reader.token(b'[')?;
    if reader.token(b']').is_none() {
        loop {
            reader.row(&mut rows, &mut kinds, kind_of, 0)?;
            rows.found.push(true);
            if reader.token(b',').is_none() {
                break;
            }
        }
        reader.token(b']')?;
    }
    reader.token(b'}')?;
    reader.end()?;
    Some(rows)
}

impl<'a> Reader<'a> {
    fn new(text: &'a str) -> Option<Reader<'a>> {
        u32::try_from(text.len()).ok()?;
        Some(Reader {
            text,
            bytes: text.as_bytes(),
            at: 0,
        })
    }

    fn space(&mut self) {
        while matches!(self.bytes.get(self.at), Some(b' ' | b'\n' | b'\r' | b'\t')) {
            self.at += 1;
        }
    }

    /// Passes `byte`, or stays where it is.
    fn token(&mut self, byte: u8) -> Option<()> {
        self.space();
        (self.bytes.get(self.at) == Some(&byte)).then(|| self.at += 1)
    }

    fn end(&mut self) -> Option<()> {
        self.space();
        (self.at == self.bytes.len()).then_some(())
    }

    /// Passes `"name":`, or stays before the name.
    fn name(&mut self, name: &str) -> Option<()> {
        self.space();
        let start = self.at;
        let end = start + 1 + name.len();
        if self.bytes.get(start) == Some(&b'"')
            && self.bytes.get(start + 1..end) == Some(name.as_bytes())
            && self.bytes.get(end) == Some(&b'"')
        {
            self.at = end + 1;
            if self.token(b':').is_some() {
                return Some(());
            }
            self.at = start;
        }
        None
    }

    /// The content of a string without escapes.
    fn string(&mut self) -> Option<Range<usize>> {
        self.token(b'"')?;
        let start = self.at;
        let length = self.bytes[start..]
            .iter()
            .position(|byte| matches!(byte, b'"' | b'\\' | 0..0x20))?;
        self.at = start + length;
        // The closing quote itself: after white space a control character came first.
        if self.bytes[self.at] != b'"' {
            return None;
        }
        self.at += 1;
        Some(start..start + length)
    }

    /// The text of a number, a truth value or null.
    fn scalar(&mut self) -> Option<&'a str> {
        self.space();
        let start = self.at;
        let length = self.bytes[start..]
            .iter()
            .position(|byte| matches!(byte, b',' | b'}' | b']' | b' ' | b'\n' | b'\r' | b'\t'))?;
        self.at += length;
        self.text.get(start..self.at)
    }

    /// Reads one row. The first of `rows` gives the names; the others have to have the same.
    fn row<'k>(
        &mut self,
        rows: &mut Rows,
        kinds: &mut Vec<Option<&'k Kind>>,
        kind_of: KindOf<'_, 'k>,
        expected: usize,
    ) -> Option<()> {
        let first = rows.names.is_empty();
        self.token(b'{')?;
        let mut column = 0;
        loop {
            if first {
                let name = self.string()?;
                self.token(b':')?;
                let name = &self.text[name];
                rows.names.push(name.to_string());
                kinds.push(kind_of(name));
            } else {
                self.name(rows.names.get(column)?)?;
            }
            let field = self.field(kinds[column])?;
            rows.fields.push(field);
            column += 1;
            if self.token(b',').is_none() {
                break;
            }
        }
        self.token(b'}')?;
        if first {
            rows.fields.reserve(expected.saturating_sub(1) * column);
        }
        (column == rows.names.len()).then_some(())
    }

    fn field(&mut self, kind: Option<&Kind>) -> Option<Field> {
        self.space();
        if self.bytes.get(self.at) == Some(&b'"') {
            let content = self.string()?;
            let text = &self.text[content.clone()];
            let place = content.start as u32..content.end as u32;
            // What Python reads a fraction of in every version.
            let plain = matches!(text.len(), 19 | 23 | 26);
            return match kind {
                None | Some(Kind::Text | Kind::ForeignText { .. } | Kind::Time | Kind::Other) => {
                    Some(Field::Text(place))
                }
                Some(Kind::Datetime) if plain => {
                    convert::parse_datetime(text).map(|_| Field::Datetime(place))
                }
                Some(Kind::Timestamp) if plain => {
                    convert::parse_datetime(text).map(|_| Field::Timestamp(place))
                }
                // With its quotes, which a string without escapes needs nothing beside.
                _ => decoded(kind, &self.text[content.start - 1..self.at]),
            };
        }
        let start = self.at;
        // An older server prints these for a FLOAT or DOUBLE that holds no number.
        if matches!(kind, Some(Kind::Float | Kind::Double))
            && matches!(
                self.bytes.get(start..start + 2),
                Some(b"na" | b"in" | b"-i" | b"-n")
            )
        {
            let value = match self.scalar()? {
                "nan" | "-nan" => f64::NAN,
                "inf" => f64::INFINITY,
                "-inf" => f64::NEG_INFINITY,
                _ => return None,
            };
            return Some(Field::Float(value));
        }
        if matches!(self.bytes.get(start), Some(b'-' | b'0'..=b'9')) {
            return self.number(kind);
        }
        // An array or an object is left to the other reader.
        match self.scalar()? {
            "null" => Some(Field::Null),
            text @ ("true" | "false") => decoded(kind, text),
            _ => None,
        }
    }

    fn number(&mut self, kind: Option<&Kind>) -> Option<Field> {
        /// Powers of ten, all of which a double holds exactly.
        const POWERS: [f64; 19] = [
            1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15,
            1e16, 1e17, 1e18,
        ];
        let start = self.at;
        let negative = self.bytes[start] == b'-';
        self.at += usize::from(negative);
        let first = self.at;
        let mut digits: i64 = 0;
        let whole = self.digits(&mut digits)?;
        if whole > 1 && self.bytes[first] == b'0' {
            return None;
        }
        let mut fraction = 0;
        if self.bytes.get(self.at) == Some(&b'.') {
            self.at += 1;
            fraction = self.digits(&mut digits)?;
        }
        let exponent = matches!(self.bytes.get(self.at), Some(b'e' | b'E'));
        if exponent {
            self.at += 1;
            if matches!(self.bytes.get(self.at), Some(b'+' | b'-')) {
                self.at += 1;
            }
            self.digits(&mut 0)?;
        }
        let text = &self.text[start..self.at];
        let integer = fraction == 0 && !exponent;
        let exact = whole + fraction <= 18 && !exponent;
        match kind {
            None | Some(Kind::Integer { .. } | Kind::Year) if integer && exact => {
                Some(Field::Int(if negative { -digits } else { digits }))
            }
            // Both operands are exact, so the one division rounds as reading the text does.
            None | Some(Kind::Double) if !(kind.is_none() && integer) => {
                let value = if exact && digits <= 1 << 53 {
                    let value = digits as f64 / POWERS[fraction];
                    if negative { -value } else { value }
                } else {
                    text.parse().ok()?
                };
                Some(Field::Float(value))
            }
            _ => decoded(kind, text),
        }
    }

    /// Passes one digit or more, adds them to `value` and returns how many they are. More than
    /// 18 do not fit in it.
    fn digits(&mut self, value: &mut i64) -> Option<usize> {
        let start = self.at;
        while let Some(digit) = self.bytes.get(self.at).filter(|byte| byte.is_ascii_digit()) {
            *value = value.wrapping_mul(10).wrapping_add(i64::from(digit - b'0'));
            self.at += 1;
        }
        (self.at > start).then(|| self.at - start)
    }
}

/// The value of a JSON text, as every other reply is read.
/// A field of the reply `text` as the cell that `convert::decode` gives for its value.
pub fn cell(text: &str, field: Field) -> Result<Cell, String> {
    let part = |place: &Range<u32>| &text[place.start as usize..place.end as usize];
    let time = |place: &Range<u32>| {
        convert::parse_datetime(part(place))
            .ok_or_else(|| format!("{:?} is not a date and time", part(place)))
    };
    Ok(match field {
        Field::Null => Cell::Null,
        Field::Int(value) => Cell::Int(value),
        Field::Float(value) => Cell::Float(value),
        Field::Text(place) => Cell::Text(part(&place).to_string()),
        Field::Datetime(place) => Cell::Datetime(time(&place)?),
        Field::Timestamp(place) => Cell::Timestamp(time(&place)?),
        Field::Cell(cell) => cell,
    })
}

fn decoded(kind: Option<&Kind>, text: &str) -> Option<Field> {
    convert::decode(kind, serde_json::from_str(text).ok()?)
        .ok()
        .map(Field::Cell)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::convert::{Column, rows};

    fn cell(text: &str, field: &Field) -> Cell {
        let field = match field {
            Field::Null => Field::Null,
            Field::Int(value) => Field::Int(*value),
            Field::Float(value) => Field::Float(*value),
            Field::Text(place) => Field::Text(place.clone()),
            Field::Datetime(place) => Field::Datetime(place.clone()),
            Field::Timestamp(place) => Field::Timestamp(place.clone()),
            Field::Cell(cell) => Field::Cell(cell.clone()),
        };
        super::cell(text, field).unwrap()
    }

    fn none(_: &str) -> Option<&'static Kind> {
        None
    }

    #[test]
    fn a_value_reads_as_the_other_reader_reads_it_or_is_left_to_it() {
        let decimal = Kind::Decimal {
            precision: 10,
            scale: 2,
            unsigned: false,
        };
        let integer = |unsigned| Kind::Integer { bits: 64, unsigned };
        let kinds = [
            integer(false),
            integer(true),
            Kind::Year,
            Kind::Double,
            Kind::Float,
            Kind::Text,
            Kind::Boolean,
            decimal,
            Kind::Date,
            Kind::Time,
            Kind::Datetime,
            Kind::Timestamp,
            Kind::Bytes,
            Kind::Other,
        ];
        // The last ones are not JSON.
        let values = r#"null 0 -0 -7 9223372036854775807 9223372036854775808 1.10 -0.0 100 1e22
            18446744073709551616 1.0 -1.5e3 1E+2 1e999 0.1 -123.456 12345678901234567.5
            0.30000000000000004 9007199254740993 9007199254740993.0 123456789012345678
            1234567890123456789 0.000000000000000001 2.2250738585072014e-308 true false ""
            "plain" "\u00e5\n" "null" "12.50" "nan" "2026-12-26" "2026-12-26T01:02:03" "AAE="
            "2026-12-26|01:02:03" "2026-12-26|01:02:03.5" "2026-12-26|01:02:03.500"
            "2026-12-26|01:02:03.123456" "2026-02-30|01:02:03" "0000-00-00|00:00:00" [1,2] {"a":1}
            01 1. .5 +5 -  1e 1.5e+ nul truth 0x1 "a"b"#;
        let mut quick = 0;
        for kind in kinds.iter().map(Some).chain([None]) {
            let columns: Vec<Column> = kind
                .map(|kind| Column {
                    name: "c".to_string(),
                    kind: kind.clone(),
                })
                .into_iter()
                .collect();
            for value in values.split_whitespace() {
                let row = format!(r#"{{"c": {}}}"#, value.replace('|', " "));
                let text = format!(r#"{{"data": [{row}]}}"#);
                let Some(found) = data(&text, &|name| convert::kind_of(&columns, name)) else {
                    continue;
                };
                quick += 1;
                let slow = rows(vec![Some(serde_json::from_str(&row).unwrap())], &columns).unwrap();
                let slow = &slow[0].as_ref().unwrap()[0].1;
                let read = cell(&text, &found.fields[0]);
                assert_eq!(read, *slow, "{value} as {kind:?}");
                if let (Cell::Float(read), Cell::Float(slow)) = (read, slow) {
                    assert_eq!(read.to_bits(), slow.to_bits(), "{value} as {kind:?}");
                }
            }
        }
        assert!(quick > 200, "only {quick} values were read in one pass");
    }

    #[test]
    fn what_an_older_server_prints_for_no_number_reads_as_a_float() {
        for kind in [Kind::Double, Kind::Float] {
            let columns = vec![Column {
                name: "c".to_string(),
                kind,
            }];
            let read = |value: &str| {
                let text = format!(r#"{{"data": [{{"c": {value}, "d": 1}}]}}"#);
                data(&text, &|name| convert::kind_of(&columns, name)).map(|rows| {
                    match rows.fields[0] {
                        Field::Float(value) => value,
                        ref other => panic!("{value}: {other:?}"),
                    }
                })
            };
            assert!(read("nan").unwrap().is_nan());
            assert!(read("-nan").unwrap().is_nan());
            assert_eq!(read("inf"), Some(f64::INFINITY));
            assert_eq!(read("-inf"), Some(f64::NEG_INFINITY));
            for other in ["nano", "infinity", "-in", "-infx", "na"] {
                assert_eq!(read(other), None, "{other}");
            }
        }
        // Of another kind, or of none, it is left to the other reader, which refuses it.
        assert!(data(r#"{"data": [{"c": nan}]}"#, &none).is_none());
        assert!(data(r#"{"data": [{"c": inf}]}"#, &none).is_none());
    }

    #[test]
    fn doubles_read_to_the_last_bit() {
        // A fixed sequence that covers every count of digits.
        let mut state = 1u64;
        for step in 0..200_000u32 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let mut text = (state >> (step % 60)).to_string();
            let point = 1 + step as usize % text.len();
            if point < text.len() {
                text.insert(point, '.');
            }
            if text.starts_with('0') && !text.starts_with("0.") && text.len() > 1 {
                continue;
            }
            let reply = format!(r#"{{"data":[{{"c":-{text}}}]}}"#);
            let read = data(&reply, &|_| Some(&Kind::Double)).unwrap();
            let Field::Float(value) = read.fields[0] else {
                panic!("{read:?}");
            };
            assert_eq!(
                value.to_bits(),
                (-text.parse::<f64>().unwrap()).to_bits(),
                "{text}"
            );
        }
    }

    #[test]
    fn a_batch_gives_the_rows_of_each_part() {
        let text = "{\"result\":[\n{\"code\":200,\"body\":{\"operationId\":\"\",\"data\":{\n\"a\":1,\n\
            \"b\":\"x\"\n}}},\n{\"code\":404,\"body\":{\"operationId\":\"\",\"data\":{\n}}},\n{\"code\":200,\
            \"body\":{\"data\":{\"a\":2,\"b\":null}}},{\"code\":200,\"body\":{\"data\":{\"z\":3}}}\n]}\n";
        let read = batch(text, &[(3, &none), (1, &none)]).unwrap();
        assert_eq!(read[0].names, ["a", "b"]);
        assert_eq!(read[0].found, [true, false, true]);
        let cells: Vec<_> = read[0].fields.iter().map(|f| cell(text, f)).collect();
        let x = Cell::Text("x".to_string());
        assert_eq!(cells, [Cell::Int(1), x, Cell::Int(2), Cell::Null]);
        assert_eq!(
            (&read[1].names[..], &read[1].fields[..]),
            (&["z".to_string()][..], &[Field::Int(3)][..])
        );
        // More or fewer results than reads.
        assert!(batch(text, &[(3, &none)]).is_none());
        assert!(batch(text, &[(5, &none)]).is_none());
    }

    #[test]
    fn another_form_is_left_to_the_other_reader() {
        for text in [
            "",
            "[]",
            "null",
            r#"{"result":[]"#,
            r#"{"result":[]} x"#,
            r#"{"result":[null]}"#,
            r#"{"result":[{"code":500,"body":{"data":{"a":1}}}]}"#,
            r#"{"result":[{"code":404,"message":"no","body":{"data":{}}}]}"#,
            r#"{"result":[{"code":404,"body":{"data":{"a":1}}}]}"#,
            r#"{"result":[{"code":200,"body":{"data":{}}}]}"#,
            r#"{"result":[{"code":200,"body":{"data":{"a\n":1}}}]}"#,
            r#"{"result":[{"code":200,"body":{"data":{"a":1,}}}]}"#,
        ] {
            assert!(batch(text, &[(1, &none)]).is_none(), "{text}");
        }
        for text in [
            r#"{"data":[{"a":1},{"b":1}]}"#,
            r#"{"data":[{"a":1},{"a":1,"b":1}]}"#,
            r#"{"data":[{"a":1,"b":1},{"a":1}]}"#,
            r#"{"data":[{"a":1},{}]}"#,
            r#"{"data":[{"a":1},]}"#,
            // A control character inside a string, with white space before the quote.
            "{\"data\":[{\"a\":\"ab\n  \"}]}",
            r#"{"data":[{"a":1}],"rows":1}"#,
        ] {
            assert!(data(text, &none).is_none(), "{text}");
        }
        assert!(data(r#"{"data": [ ] }"#, &none).unwrap().found.is_empty());
    }
}
