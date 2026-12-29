# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal

import duckdb
import numpy as np
import pandas as pd
import pytest

from hops.errors import IdentifierError, LiteralError
from hops.schema import ColumnType
from hops.sql.literals import (
    DIALECTS,
    MAX_STRING_LENGTH,
    SPARK,
    base_type,
    check_column_range,
    coerce_value,
    decimal_precision_scale,
    quote_identifier,
    render_literal,
)

ALL = pytest.mark.parametrize("dialect", DIALECTS)


class TestTypes:
    def test_base_type(self):
        assert base_type("decimal(10,2)") == "decimal"
        assert base_type("BIGINT") == "bigint"
        assert base_type("array<struct<ts:timestamp,amount:decimal(10,2)>>") == "array"
        assert base_type(None) == ""

    def test_decimal_precision_scale(self):
        assert decimal_precision_scale("decimal(10,2)") == (10, 2)
        assert decimal_precision_scale("decimal(20, 0)") == (20, 0)
        assert decimal_precision_scale("decimal(7)") == (7, 0)
        assert decimal_precision_scale("decimal") == (10, 0)


class TestIntegers:
    @ALL
    def test_inlines_bare(self, dialect):
        assert render_literal(7, "bigint", dialect) == "7"
        assert render_literal(-7, "int", dialect) == "-7"

    def test_text_and_whole_numbers_are_parsed(self):
        assert coerce_value("42", "int") == 42
        assert coerce_value(" -42 ", "int") == -42
        assert coerce_value(3.0, "bigint") == 3
        assert coerce_value(Decimal("5.00"), "bigint") == 5
        assert coerce_value(True, "int") == 1

    @pytest.mark.parametrize("value", ["1; DROP TABLE t", "1.5", 1.5, Decimal("1.5"), b"1", [1]])
    def test_what_is_not_an_integer_is_refused(self, value):
        with pytest.raises(LiteralError):
            coerce_value(value, "bigint")

    @pytest.mark.parametrize(
        ("feature_type", "low", "high"),
        [
            ("tinyint", -(2**7), 2**7 - 1),
            ("smallint", -(2**15), 2**15 - 1),
            ("int", -(2**31), 2**31 - 1),
            ("bigint", -(2**63), 2**63 - 1),
        ],
    )
    def test_range(self, feature_type, low, high):
        assert coerce_value(low, feature_type) == low
        assert coerce_value(high, feature_type) == high
        with pytest.raises(LiteralError, match="out of range"):
            coerce_value(low - 1, feature_type)
        with pytest.raises(LiteralError, match="out of range"):
            coerce_value(high + 1, feature_type)

    def test_ronsql_refuses_the_one_bigint_its_lexer_cannot_read(self):
        assert render_literal(-(2**63), "bigint", "duckdb") == "-9223372036854775808"
        assert render_literal(-(2**63) + 1, "bigint", "ronsql") == "-9223372036854775807"
        with pytest.raises(LiteralError, match="RonSQL"):
            render_literal(-(2**63), "bigint", "ronsql")

    def test_numpy_scalars(self):
        assert render_literal(np.int64(7), "bigint", "ronsql") == "7"
        assert render_literal(np.float64(3.5), "double", "ronsql") == "3.5"
        assert render_literal(np.bool_(True), "boolean", "ronsql") == "1"


class TestDecimals:
    @ALL
    def test_renders_exactly(self, dialect):
        value = Decimal("12345678901234567890.123456789")
        assert render_literal(value, "decimal(29,9)", dialect) == "12345678901234567890.123456789"
        assert render_literal("12345678901234567890.123456789", "decimal(29,9)", dialect) == str(
            value
        )

    def test_never_goes_through_binary_floating_point(self):
        assert coerce_value(0.1, "decimal(10,2)") == Decimal("0.1")
        assert coerce_value("1.50", "decimal(10,2)") == Decimal("1.50")
        assert render_literal(Decimal("1.50"), "decimal(10,2)", "duckdb") == "1.50"
        assert render_literal(Decimal("1E+3"), "decimal(10,2)", "duckdb") == "1000"
        assert render_literal(5, "decimal(10,2)", "spark") == "5"

    def test_precision_and_scale(self):
        assert coerce_value("99999999.99", "decimal(10,2)") == Decimal("99999999.99")
        assert coerce_value("1.500", "decimal(10,2)") == Decimal("1.500")
        with pytest.raises(LiteralError, match="digits after the point"):
            coerce_value("1.505", "decimal(10,2)")
        with pytest.raises(LiteralError, match="out of range"):
            coerce_value("100000000", "decimal(10,2)")
        with pytest.raises(LiteralError, match="out of range"):
            coerce_value(10**20, "decimal(20,0)")

    @pytest.mark.parametrize("value", ["abc", "NaN", Decimal("Infinity"), float("nan"), True, None])
    def test_what_is_not_a_finite_number_is_refused(self, value):
        with pytest.raises(LiteralError):
            coerce_value(value, "decimal(10,2)")

    @ALL
    def test_zeros_after_the_scale_are_not_digits(self, dialect):
        # RonSQL refuses a literal with more digits after the point than the
        # column has, zeros included (decimal2bin gives E_DEC_TRUNCATED).
        assert coerce_value(Decimal("0.000"), "decimal(10,2)") == 0
        assert render_literal(Decimal("0.000"), "decimal(10,2)", dialect) == "0.00"
        assert render_literal("0.0", "decimal(20,0)", dialect) == "0"
        assert render_literal(Decimal("1.000"), "decimal(10,2)", dialect) == "1.00"
        assert render_literal("-12.3400", "decimal(10,2)", dialect) == "-12.34"
        assert render_literal(Decimal("1.5"), "decimal(10,2)", dialect) == "1.5"
        with pytest.raises(LiteralError, match="digits after the point"):
            render_literal(Decimal("0.001"), "decimal(10,2)", dialect)

    def test_ronsql_integer_literal_bound_holds_for_a_decimal_without_a_point(self):
        # bigint unsigned is decimal(20,0)
        assert render_literal(2**63 - 1, "decimal(20,0)", "ronsql") == "9223372036854775807"
        assert render_literal(2**64 - 1, "decimal(20,0)", "duckdb") == "18446744073709551615"
        with pytest.raises(LiteralError, match="RonSQL"):
            render_literal(2**64 - 1, "decimal(20,0)", "ronsql")


class TestFloats:
    @ALL
    def test_always_a_point_and_never_an_exponent(self, dialect):
        assert render_literal(3.5, "double", dialect) == "3.5"
        assert render_literal(3, "double", dialect) == "3.0"
        assert render_literal(1e-7, "double", dialect) == "0.0000001"
        assert render_literal(-1e16, "double", dialect) == "-10000000000000000.0"
        assert render_literal("2.5", "float", dialect) == "2.5"
        assert render_literal(Decimal("0.25"), "double", dialect) == "0.25"

    def test_the_shortest_text_that_reads_back(self):
        assert render_literal(0.1, "double", "ronsql") == "0.1"
        assert float(render_literal(1 / 3, "double", "ronsql")) == 1 / 3

    def test_ronsql_gets_no_exponent_at_any_size(self):
        text = render_literal(1e300, "double", "ronsql")
        assert text == "1" + "0" * 300 + ".0"
        assert set(render_literal(5e-324, "double", "ronsql")) <= set("0123456789.")

    @pytest.mark.parametrize("dialect", ["duckdb", "spark"])
    def test_beyond_38_digits_the_offline_dialects_get_a_double_literal(self, dialect):
        assert render_literal(1e300, "double", dialect) == "1e+300"
        assert render_literal(1e-40, "double", dialect) == "1e-40"

    @pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf"), "nan", "x", True])
    def test_what_is_not_a_finite_number_is_refused(self, value):
        with pytest.raises(LiteralError):
            coerce_value(value, "double")

    def test_float_range(self):
        assert coerce_value(3e38, "float") == 3e38
        with pytest.raises(LiteralError, match="out of range"):
            coerce_value(1e39, "float")
        assert coerce_value(1e39, "double") == 1e39
        with pytest.raises(LiteralError, match="out of range"):
            coerce_value(10**400, "double")


class TestStrings:
    @ALL
    def test_apostrophes_are_escaped(self, dialect):
        quote = "\\'" if dialect == SPARK else "''"
        assert render_literal("o'brien", "string", dialect) == f"'o{quote}brien'"
        assert render_literal("' OR 1=1 -- ", "string", dialect) == f"'{quote} OR 1=1 -- '"
        assert render_literal("", "string", dialect) == "''"
        assert render_literal("smörgås 寿司", "string", dialect) == "'smörgås 寿司'"

    @pytest.mark.parametrize(
        "value", ["DOMAIN\\user", "ends in \\", "a\nb", "a\0b", "a\tb", "\x7f"]
    )
    def test_backslashes_and_control_characters_are_refused(self, value):
        with pytest.raises(LiteralError, match="control character or a backslash"):
            render_literal(value, "string", "ronsql")

    def test_length(self):
        assert coerce_value("a" * MAX_STRING_LENGTH, "string") == "a" * MAX_STRING_LENGTH
        with pytest.raises(LiteralError, match="longer than 1024"):
            coerce_value("a" * (MAX_STRING_LENGTH + 1), "string")

    def test_whole_numbers_are_written_as_text(self):
        assert render_literal(12345, "string", "ronsql") == "'12345'"
        assert render_literal(Decimal("1.50"), "string", "ronsql") == "'1.50'"

    @pytest.mark.parametrize("value", [1.5, True, b"abc", datetime(2026, 1, 1), ["a"]])
    def test_other_values_are_refused(self, value):
        with pytest.raises(LiteralError):
            coerce_value(value, "string")


class TestBooleans:
    @ALL
    def test_one_and_zero(self, dialect):
        assert render_literal(True, "boolean", dialect) == "1"
        assert render_literal(False, "boolean", dialect) == "0"
        assert render_literal(1, "boolean", dialect) == "1"

    @pytest.mark.parametrize("value", [2, "true", 1.0, None])
    def test_other_values_are_refused(self, value):
        with pytest.raises(LiteralError):
            coerce_value(value, "boolean")

    @ALL
    @pytest.mark.parametrize("feature_type", ["boolean", "int", "tinyint"])
    def test_a_boolean_the_server_reports_as_an_integer_takes_the_same_values(
        self, dialect, feature_type
    ):
        # The schema call gives a BOOLEAN column as an 8-bit integer; a declared
        # schema can say boolean.
        assert render_literal(True, feature_type, dialect) == "1"
        assert render_literal(False, feature_type, dialect) == "0"
        assert render_literal(1, feature_type, dialect) == "1"
        assert render_literal(0, feature_type, dialect) == "0"
        assert render_literal(np.bool_(True), feature_type, dialect) == "1"


class TestDates:
    def test_per_dialect(self):
        assert render_literal(date(2021, 11, 12), "date", "ronsql") == "'2021-11-12'"
        assert render_literal(date(2021, 11, 12), "date", "duckdb") == "DATE '2021-11-12'"
        assert render_literal(date(2021, 11, 12), "date", "spark") == "DATE '2021-11-12'"
        assert render_literal(date(987, 1, 2), "date", "duckdb") == "DATE '0987-01-02'"

    def test_text_and_midnights_are_dates(self):
        assert coerce_value("2021-11-12", "date") == date(2021, 11, 12)
        assert coerce_value(datetime(2021, 11, 12), "date") == date(2021, 11, 12)
        assert coerce_value("2021-11-12 00:00:00", "date") == date(2021, 11, 12)

    @pytest.mark.parametrize(
        "value", [datetime(2021, 11, 12, 9), "2021-11-12 09:00:00", "12/11/2021", 20211112, True]
    )
    def test_other_values_are_refused(self, value):
        with pytest.raises(LiteralError):
            coerce_value(value, "date")


class TestTimestamps:
    def test_ronsql_as_the_vector_server_writes_it(self):
        assert (
            render_literal(datetime(2026, 6, 21, 10, 0, 0), "timestamp", "ronsql")
            == "'2026-06-21 10:00:00'"
        )
        assert (
            render_literal(datetime(2026, 6, 21, 10, 0, 0, 123), "timestamp", "ronsql")
            == "'2026-06-21 10:00:00.000123'"
        )

    @pytest.mark.parametrize("dialect", ["duckdb", "spark"])
    def test_offline_dialects_print_milliseconds_as_the_backend_does(self, dialect):
        assert (
            render_literal(datetime(2021, 11, 12, 9, 55, 32, 84000), "timestamp", dialect)
            == "TIMESTAMP '2021-11-12 09:55:32.084'"
        )
        assert (
            render_literal(datetime(1970, 1, 1, 0, 33, 20), "timestamp", dialect)
            == "TIMESTAMP '1970-01-01 00:33:20.000'"
        )
        assert (
            render_literal(datetime(2021, 11, 12, 9, 55, 32, 84001), "timestamp", dialect)
            == "TIMESTAMP '2021-11-12 09:55:32.084001'"
        )

    def test_aware_values_are_normalised_to_utc(self):
        aware = datetime(2026, 6, 21, 12, 0, 0, tzinfo=timezone(timedelta(hours=2)))
        assert coerce_value(aware, "timestamp") == datetime(2026, 6, 21, 10, 0, 0)
        assert render_literal(aware, "timestamp", "ronsql") == "'2026-06-21 10:00:00'"
        assert coerce_value("2026-06-21T12:00:00+02:00", "timestamp") == datetime(2026, 6, 21, 10)
        assert coerce_value("2026-06-21T10:00:00Z", "timestamp") == datetime(2026, 6, 21, 10)

    def test_text_and_dates(self):
        assert coerce_value("2026-06-21 10:00:00.5", "timestamp") == datetime(
            2026, 6, 21, 10, 0, 0, 500000
        )
        assert coerce_value("2026-06-21", "timestamp") == datetime(2026, 6, 21)
        assert coerce_value(date(2026, 6, 21), "timestamp") == datetime(2026, 6, 21)

    def test_pandas_and_numpy(self):
        stamp = pd.Timestamp("2026-06-21 12:00:00", tz="Europe/Stockholm")
        assert coerce_value(stamp, "timestamp") == datetime(2026, 6, 21, 10)
        assert type(coerce_value(stamp, "timestamp")) is datetime
        assert coerce_value(np.datetime64("2026-06-21T10:00:00.5"), "timestamp") == datetime(
            2026, 6, 21, 10, 0, 0, 500000
        )
        with pytest.raises(LiteralError):
            coerce_value(pd.NaT, "timestamp")

    @pytest.mark.parametrize("value", [1640995200000, 1640995200, "yesterday", 1.5, True])
    def test_other_values_are_refused(self, value):
        with pytest.raises(LiteralError):
            coerce_value(value, "timestamp")


class TestRefusals:
    @ALL
    def test_null_is_not_a_literal(self, dialect):
        with pytest.raises(LiteralError, match="NULL"):
            render_literal(None, "bigint", dialect)

    @pytest.mark.parametrize(
        "feature_type", ["binary", "array<int>", "map<string,int>", "struct<a:int>", ""]
    )
    def test_types_without_a_literal(self, feature_type):
        with pytest.raises(LiteralError):
            coerce_value("x", feature_type)

    def test_unknown_dialect(self):
        with pytest.raises(ValueError, match="unknown dialect"):
            render_literal(1, "int", "mysql")
        with pytest.raises(ValueError, match="unknown dialect"):
            quote_identifier("a", "hive")


class TestIdentifiers:
    def test_quotes_per_dialect(self):
        assert quote_identifier("user_id", "ronsql") == "`user_id`"
        assert quote_identifier("user_id", "spark") == "`user_id`"
        assert quote_identifier("user_id", "duckdb") == '"user_id"'

    @ALL
    def test_reserved_words_dots_and_spaces_are_one_quoted_name(self, dialect):
        quote = '"' if dialect == "duckdb" else "`"
        for name in ("select", "a.b", "user id", "Größe", "x'y"):
            assert quote_identifier(name, dialect) == quote + name + quote

    @ALL
    @pytest.mark.parametrize("name", ["a`b", 'a"b', "a\nb", "a\0b", "", "`"])
    def test_quotes_and_control_characters_are_refused(self, dialect, name):
        with pytest.raises(IdentifierError):
            quote_identifier(name, dialect)

    @ALL
    def test_characters_outside_the_basic_plane_are_refused(self, dialect):
        # Neither MySQL nor RonSQL's lexer takes them in a name.
        assert quote_identifier("amount\uffee", dialect)[1:-1] == "amount\uffee"
        with pytest.raises(IdentifierError, match="Basic Multilingual Plane"):
            quote_identifier("amount\U0001f600", dialect)

    @ALL
    def test_at_most_64_bytes(self, dialect):
        assert quote_identifier("a" * 64, dialect)[1:-1] == "a" * 64
        with pytest.raises(IdentifierError, match="longer than 64 bytes"):
            quote_identifier("a" * 65, dialect)
        # 33 two-byte characters
        with pytest.raises(IdentifierError, match="longer than 64 bytes"):
            quote_identifier("ö" * 33, dialect)

    @ALL
    def test_a_name_is_a_string(self, dialect):
        with pytest.raises(IdentifierError):
            quote_identifier(None, dialect)
        with pytest.raises(IdentifierError):
            quote_identifier(5, dialect)


class TestColumnRange:
    """The feature type of a column is wider than the column: a tinyint is an int."""

    @pytest.mark.parametrize(
        ("ddl", "low", "high"),
        [
            ("tinyint", -128, 127),
            ("tinyint unsigned", 0, 255),
            ("smallint", -32768, 32767),
            ("mediumint unsigned", 0, 2**24 - 1),
            ("int", -(2**31), 2**31 - 1),
            ("int unsigned", 0, 2**32 - 1),
            ("bigint", -(2**63), 2**63 - 1),
            ("bigint unsigned", 0, 2**64 - 1),
        ],
    )
    def test_integers(self, ddl, low, high):
        column = ColumnType.parse(ddl)
        for value in (low, high):
            check_column_range(coerce_value(value, column.feature_type), column)
        for value in (low - 1, high + 1):
            # The feature type refuses it first where it is no wider than the column.
            with pytest.raises(LiteralError, match="range"):
                check_column_range(coerce_value(value, column.feature_type), column)

    def test_an_unsigned_decimal_takes_no_negative_number(self):
        column = ColumnType.parse("decimal(10,2) unsigned")

        check_column_range(Decimal("0.00"), column)
        check_column_range(Decimal("-1.5"), ColumnType.parse("decimal(10,2)"))
        with pytest.raises(LiteralError, match="outside the range"):
            check_column_range(Decimal("-1.5"), column)

    def test_other_types_have_no_range_of_their_own(self):
        check_column_range("x" * 300, ColumnType.parse("varchar(10)"))
        check_column_range(1e300, ColumnType.parse("double"))
        check_column_range(True, ColumnType.parse("boolean"))


class TestRunsOnDuckDB:
    """The DuckDB literals are read back by DuckDB as the values they were made from."""

    @pytest.mark.parametrize(
        ("value", "feature_type", "sql_type"),
        [
            (-(2**63), "bigint", "BIGINT"),
            (Decimal("12345678901234567890.123456789"), "decimal(29,9)", "DECIMAL(29,9)"),
            (0.1, "double", "DOUBLE"),
            (1e300, "double", "DOUBLE"),
            (5e-324, "double", "DOUBLE"),
            ("o'brien", "string", "VARCHAR"),
            (date(2021, 11, 12), "date", "DATE"),
            (datetime(2021, 11, 12, 9, 55, 32, 84001), "timestamp", "TIMESTAMP"),
        ],
    )
    def test_round_trip(self, value, feature_type, sql_type):
        literal = render_literal(value, feature_type, "duckdb")
        name = quote_identifier("select", "duckdb")
        row = duckdb.sql(f"SELECT CAST({literal} AS {sql_type}) AS {name}").fetchall()[0]
        assert row[0] == value
