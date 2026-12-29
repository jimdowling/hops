# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""Literals and identifiers, for every statement the library prints.

No value is printed as it was given. `coerce_value` turns it into the Python
value of the column's type or refuses it, and `render_literal` prints that value
in the form the dialect reads. Types are Hopsworks feature type strings, as
`ColumnType.feature_type` gives them.

Timestamps are printed as UTC without a zone. The session that runs a DuckDB or
Spark statement has to have UTC as its time zone, or a comparison with a
column that carries a zone is shifted.
"""

from __future__ import annotations

import math
import re
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal, InvalidOperation
from typing import TYPE_CHECKING, Any

from hops.errors import IdentifierError, LiteralError

if TYPE_CHECKING:
    from hops.schema import ColumnType

RONSQL = "ronsql"
DUCKDB = "duckdb"
SPARK = "spark"
DIALECTS = (RONSQL, DUCKDB, SPARK)

# Characters. Longer strings are refused: a key or a filter value of that size
# is a mistake, and the statement is sent whole on every read.
MAX_STRING_LENGTH = 1024
# Bytes of UTF-8, the limit of RonSQL's lexer and of MySQL identifiers.
MAX_IDENTIFIER_BYTES = 64

_INTEGER_RANGES = {
    "tinyint": (-(2**7), 2**7 - 1),
    "smallint": (-(2**15), 2**15 - 1),
    "int": (-(2**31), 2**31 - 1),
    "integer": (-(2**31), 2**31 - 1),
    "bigint": (-(2**63), 2**63 - 1),
    "long": (-(2**63), 2**63 - 1),
}
# RonSQL's lexer takes an integer literal of at most this value; the sign is a
# token of its own, so the bound holds for the magnitude (RonSQLLexer.l).
_RONSQL_MAX_INTEGER = 2**63 - 1
_FLOAT32_MAX = 3.4028234663852886e38
# Spark reads a number without an exponent as a decimal, of at most this many digits.
_MAX_DECIMAL_DIGITS = 38

_INTEGER_TEXT = re.compile(r"[+-]?\d+")
_DATETIME_TEXT = re.compile(
    r"(\d{4})-(\d{2})-(\d{2})"
    r"(?:[ T](\d{2}):(\d{2})(?::(\d{2})(?:\.(\d{1,6}))?)?)?"
    r"\s*([Zz]|[+-]\d{2}:?\d{2})?"
)
_DECIMAL_TYPE = re.compile(r"decimal\s*\(\s*(\d+)\s*(?:,\s*(\d+)\s*)?\)")


def base_type(feature_type: str | None) -> str:
    """`decimal(10,2)` gives `decimal`; the name in lower case otherwise."""
    return (feature_type or "").lower().split("(")[0].split("<")[0].strip()


def decimal_precision_scale(feature_type: str) -> tuple[int, int]:
    """Precision and scale of a decimal type. A bare `decimal` is (10, 0), as
    in Hive and Spark."""
    match = _DECIMAL_TYPE.fullmatch(feature_type.lower().strip())
    if not match:
        return 10, 0
    return int(match.group(1)), int(match.group(2) or 0)


def coerce_value(value: Any, feature_type: str, literal: bool = True) -> Any:
    """`value` as the Python value of a column of `feature_type`.

    Gives an int for the integer types, a `Decimal` for decimal, a float for
    float and double, a str for string, a bool for boolean, a `date` for date,
    and for timestamp a `datetime` without time zone in UTC (a datetime given
    without a zone is taken as UTC). numpy scalars and pandas timestamps are
    accepted as their Python counterparts, and text is parsed.

    Raises `LiteralError` when the value is None, is not of a kind the type
    takes, or does not fit it: out of range, too many digits, not a number, a
    string with a control character or a backslash or longer than
    `MAX_STRING_LENGTH`. Binary and nested types take no literal.

    Without `literal` the value is not going to be printed in a statement, and
    a string may hold any character and be of any length.
    """
    if value is None:
        raise LiteralError("NULL is not a literal: compare with `== None` for IS NULL")
    value = plain_value(value)
    base = base_type(feature_type)
    if base in _INTEGER_RANGES:
        return _integer(value, feature_type, base)
    if base == "decimal":
        return _decimal(value, feature_type)
    if base in ("float", "double"):
        return _float(value, feature_type, base)
    if base == "string":
        return _string(value, literal)
    if base == "boolean":
        return _boolean(value)
    if base == "date":
        return _date(value)
    if base == "timestamp":
        return _timestamp(value)
    raise LiteralError(f"a column of type {feature_type} cannot be compared with a value")


def render_literal(value: Any, feature_type: str, dialect: str) -> str:
    """The literal of `value` for a column of `feature_type`, as `dialect` reads it.

    The value goes through `coerce_value` first, so every refusal of that
    function applies. In addition RonSQL takes no integer literal whose
    magnitude is above 2**63 - 1.

    Booleans print as 1 and 0 in every dialect: RonDB stores them as tinyint and
    so does the offline copy of the table.
    """
    _check_dialect(dialect)
    typed = coerce_value(value, feature_type)
    if isinstance(typed, bool):
        return "1" if typed else "0"
    if isinstance(typed, int):
        return _integer_text(typed, dialect)
    if isinstance(typed, Decimal):
        text = format(typed, "f")
        if "." not in text:
            return _integer_text(int(typed), dialect)
        return text
    if isinstance(typed, float):
        return _float_text(typed, dialect)
    if isinstance(typed, str):
        # Spark before 4.1 reads '' inside a literal as the end of one literal and the
        # start of the next, and joins the two without the quote.
        return "'" + typed.replace("'", "\\'" if dialect == SPARK else "''") + "'"
    if isinstance(typed, datetime):
        return _timestamp_text(typed, dialect)
    return _date_text(typed, dialect)


def check_column_range(value: Any, column_type: ColumnType) -> None:
    """Checks a value that `coerce_value` gave against the column itself, whose
    feature type is wider: a tinyint and an int unsigned are both integers of
    more bits there, and a decimal has no sign.

    Raises `LiteralError` for an integer outside the width and sign of an
    integer column, and for a negative number in an unsigned decimal column.
    RonSQL refuses a statement with such a literal
    (RonSQLPreparer::encode_constant), so it is refused in every dialect.
    """
    if isinstance(value, bool) or not isinstance(value, (int, Decimal)):
        return
    if column_type.kind == "integer" and column_type.bits > 0:
        bits = column_type.bits
        if column_type.unsigned:
            low, high = 0, 2**bits - 1
        else:
            low, high = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
        kind = f"{bits}-bit integer"
    elif column_type.kind == "decimal" and column_type.unsigned:
        low, high, kind = 0, None, "decimal"
    else:
        return
    if value < low or (high is not None and value > high):
        sign = "unsigned " if column_type.unsigned else ""
        raise LiteralError(f"{value} is outside the range of the {sign}{kind} column")


def quote_identifier(name: str, dialect: str) -> str:
    """One part of a name, quoted: backticks for RonSQL and Spark, double quotes
    for DuckDB. A qualified name is quoted part by part and joined with dots by
    the caller.

    Raises `IdentifierError` for a name that is empty, longer than
    `MAX_IDENTIFIER_BYTES`, or holds a backtick, a double quote, a control
    character or a character outside the Basic Multilingual Plane, which
    neither MySQL nor RonSQL's lexer takes in a name. All of them are refused
    in every dialect, so that a name that prints in one prints in all.
    """
    _check_dialect(dialect)
    if not isinstance(name, str) or not name:
        raise IdentifierError(f"{name!r} is not a name")
    if len(name.encode("utf-8")) > MAX_IDENTIFIER_BYTES:
        raise IdentifierError(f"the name {name!r} is longer than {MAX_IDENTIFIER_BYTES} bytes")
    for char in name:
        if char in '`"' or _is_control(char):
            raise IdentifierError(
                f"the name {name!r} holds a quote or a control character, which is not supported"
            )
        if char > "\uffff":
            raise IdentifierError(
                f"the name {name!r} holds a character outside the Basic Multilingual Plane"
            )
    quote = '"' if dialect == DUCKDB else "`"
    return quote + name + quote


def _check_dialect(dialect: str) -> None:
    if dialect not in DIALECTS:
        raise ValueError(f"unknown dialect {dialect!r}; expected one of {', '.join(DIALECTS)}")


def _is_control(char: str) -> bool:
    return char < " " or char == "\x7f"


def plain_value(value: Any) -> Any:
    """A numpy scalar or a pandas timestamp as the Python value it stands for."""
    kind = type(value)
    if kind.__module__ == "numpy" and getattr(value, "ndim", None) == 0:
        if kind.__name__ == "datetime64":
            # Nanosecond values would come out of item() as an integer.
            value = value.astype("datetime64[us]")
        return value.item()
    if kind.__name__ == "NaTType":
        raise LiteralError("a missing timestamp (NaT) is not a value")
    to_pydatetime = getattr(value, "to_pydatetime", None)
    if to_pydatetime is not None:
        return to_pydatetime()
    return value


def _refuse(value: Any, feature_type: str, reason: str = "") -> LiteralError:
    detail = f": {reason}" if reason else ""
    return LiteralError(f"{value!r} is not a value of a {feature_type} column{detail}")


def _integer(value: Any, feature_type: str, base: str) -> int:
    whole_decimal = (
        isinstance(value, Decimal) and value.is_finite() and value == value.to_integral_value()
    )
    if isinstance(value, int) or whole_decimal or isinstance(value, float) and value.is_integer():
        number = int(value)
    elif isinstance(value, str) and _INTEGER_TEXT.fullmatch(value.strip()):
        number = int(value.strip())
    else:
        raise _refuse(value, feature_type)
    low, high = _INTEGER_RANGES[base]
    if not low <= number <= high:
        raise _refuse(value, feature_type, "out of range")
    return number


def _decimal(value: Any, feature_type: str) -> Decimal:
    if isinstance(value, bool):
        raise _refuse(value, feature_type)
    if isinstance(value, Decimal):
        number = value
    elif isinstance(value, int):
        number = Decimal(value)
    elif isinstance(value, float):
        # Through the shortest text that reads back as the same float, so that
        # 0.1 is 0.1 and not the binary fraction nearest to it.
        number = Decimal(repr(value)) if math.isfinite(value) else Decimal("NaN")
    elif isinstance(value, str):
        try:
            number = Decimal(value.strip())
        except InvalidOperation:
            raise _refuse(value, feature_type) from None
    else:
        raise _refuse(value, feature_type)
    if not number.is_finite():
        raise _refuse(value, feature_type, "not a finite number")
    precision, scale = decimal_precision_scale(feature_type)
    sign, digits, exponent = number.as_tuple()
    digits = list(digits)
    exponent = int(exponent)
    if exponent >= -scale:
        trimmed = number
    else:
        # RonSQL refuses a literal with more digits after the point than the
        # column has, zeros too (decimal2bin, E_DEC_TRUNCATED), so the zeros
        # after the scale go. A zero has no other digits.
        while exponent < -scale and digits[-1] == 0 and len(digits) > 1:
            digits.pop()
            exponent += 1
        if not any(digits):
            exponent = -scale
        elif exponent < -scale:
            raise _refuse(value, feature_type, f"more than {scale} digits after the point")
        trimmed = Decimal((sign, tuple(digits), exponent))
    if any(digits) and len(digits) + exponent > precision - scale:
        raise _refuse(value, feature_type, "out of range")
    return trimmed


def _float(value: Any, feature_type: str, base: str) -> float:
    if isinstance(value, bool):
        raise _refuse(value, feature_type)
    if isinstance(value, (int, float, Decimal)):
        try:
            number = float(value)
        except OverflowError:
            raise _refuse(value, feature_type, "out of range") from None
    elif isinstance(value, str):
        try:
            number = float(value.strip())
        except ValueError:
            raise _refuse(value, feature_type) from None
    else:
        raise _refuse(value, feature_type)
    if not math.isfinite(number):
        raise _refuse(value, feature_type, "not a finite number")
    if base == "float" and abs(number) > _FLOAT32_MAX:
        raise _refuse(value, feature_type, "out of range")
    return number


def _string(value: Any, literal: bool = True) -> str:
    if isinstance(value, str):
        text = value
    elif isinstance(value, Decimal) and value.is_finite():
        text = format(value, "f")
    elif isinstance(value, int) and not isinstance(value, bool):
        text = str(value)
    else:
        raise _refuse(value, "string")
    if not literal:
        return text
    if len(text) > MAX_STRING_LENGTH:
        raise LiteralError(f"a string of {len(text)} characters is longer than {MAX_STRING_LENGTH}")
    for char in text:
        # A backslash starts an escape in RonSQL and Spark and is an ordinary
        # character in DuckDB; refusing it keeps one meaning in all three.
        if _is_control(char) or char == "\\":
            raise LiteralError(
                "a string with a control character or a backslash cannot be a literal"
            )
    return text


def _boolean(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    raise _refuse(value, "boolean")


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value
    return value.astimezone(timezone.utc).replace(tzinfo=None)


def _parse_datetime(text: str) -> datetime | None:
    """Reads `YYYY-MM-DD`, optionally followed by a space or T and `HH:MM`,
    seconds, up to six fractional digits, and `Z` or an offset. Parsed here
    because `datetime.fromisoformat` accepts different texts in different
    Python versions."""
    match = _DATETIME_TEXT.fullmatch(text.strip())
    if not match:
        return None
    year, month, day, hour, minute, second, fraction, zone = match.groups()
    try:
        moment = datetime(
            int(year),
            int(month),
            int(day),
            int(hour or 0),
            int(minute or 0),
            int(second or 0),
            int((fraction or "").ljust(6, "0")),
        )
    except ValueError:
        return None
    if zone and zone not in ("Z", "z"):
        sign = -1 if zone[0] == "-" else 1
        digits = zone[1:].replace(":", "")
        moment -= sign * timedelta(hours=int(digits[:2]), minutes=int(digits[2:]))
    return moment


def _date(value: Any) -> date:
    if isinstance(value, str):
        parsed = _parse_datetime(value)
        if parsed is None:
            raise _refuse(value, "date")
        value = parsed
    if isinstance(value, datetime):
        moment = _utc(value)
        if moment.time() != time(0):
            raise _refuse(value, "date", "it has a time of day")
        return moment.date()
    if isinstance(value, date):
        return value
    raise _refuse(value, "date")


def _timestamp(value: Any) -> datetime:
    if isinstance(value, str):
        parsed = _parse_datetime(value)
        if parsed is None:
            raise _refuse(value, "timestamp")
        return parsed
    if isinstance(value, datetime):
        return _utc(value)
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day)
    raise _refuse(value, "timestamp")


def _integer_text(number: int, dialect: str) -> str:
    if dialect == RONSQL and abs(number) > _RONSQL_MAX_INTEGER:
        raise LiteralError(
            f"RonSQL takes no integer literal beyond {_RONSQL_MAX_INTEGER}: {number}"
        )
    return str(number)


def _float_text(number: float, dialect: str) -> str:
    # RonSQL's lexer reads digits, a point, digits, and nothing else as a
    # floating point number: no exponent, and an integer without the point.
    text = format(Decimal(repr(number)), "f")
    if "." not in text:
        text += ".0"
    if dialect != RONSQL and sum(char.isdigit() for char in text) > _MAX_DECIMAL_DIGITS:
        return repr(number)
    return text


def _date_text(value: date, dialect: str) -> str:
    text = f"{value.year:04d}-{value.month:02d}-{value.day:02d}"
    return f"'{text}'" if dialect == RONSQL else f"DATE '{text}'"


def _timestamp_text(value: datetime, dialect: str) -> str:
    text = (
        f"{value.year:04d}-{value.month:02d}-{value.day:02d} "
        f"{value.hour:02d}:{value.minute:02d}:{value.second:02d}"
    )
    if dialect == RONSQL:
        # As hopsworks-api's vector server writes it: the fraction only when there is one.
        if value.microsecond:
            text += f".{value.microsecond:06d}"
        return f"'{text}'"
    # Milliseconds always, as the backend prints a timestamp; microseconds when
    # the value has them, which the backend cannot express.
    if value.microsecond % 1000:
        text += f".{value.microsecond:06d}"
    else:
        text += f".{value.microsecond // 1000:03d}"
    return f"TIMESTAMP '{text}'"
