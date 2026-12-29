# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""The statistics that model-dependent functions read: what is computed, from
which rows, and how a function gets them."""

from datetime import datetime
from decimal import Decimal

import pandas as pd
import polars as pl
import pyarrow as pa
import pyarrow.compute as pc
import pytest

from hops.transformation import (
    MAX_DISTINCT_VALUES,
    TransformationError,
    Transformations,
    TransformationStatistics,
    compute_statistics,
)
from hops.udf import udf

CALLS = []
OF_VALUE = TransformationStatistics("value")


@pytest.fixture(autouse=True)
def calls():
    CALLS.clear()
    return CALLS


class TestComputeStatistics:
    def test_integers(self):
        statistics = compute_statistics(pa.array([3, 1, None, 3, 5], pa.int32()))

        assert statistics == {
            "count": 4,
            "num_null_values": 1,
            "num_non_null_values": 4,
            "completeness": 0.8,
            "min": 1,
            "max": 5,
            "sum": 12.0,
            "mean": 3.0,
            "std_dev": pytest.approx(1.632993161855452),
            "percentiles": pytest.approx(
                pd.Series([3, 1, 3, 5]).quantile([n / 100 for n in range(1, 100)]).tolist()
            ),
            "exact_num_distinct_values": 3,
            "unique_values": [1, 3, 5],
            "histogram": [
                {"value": 3, "count": 2, "ratio": 0.4},
                {"value": 1, "count": 1, "ratio": 0.2},
                {"value": 5, "count": 1, "ratio": 0.2},
            ],
        }
        assert isinstance(statistics["min"], int) and isinstance(statistics["sum"], float)

    def test_floats_where_nan_is_missing(self):
        statistics = compute_statistics(pa.array([1.5, float("nan"), None, 2.5]))

        assert statistics == {
            "count": 2,
            "num_null_values": 2,
            "num_non_null_values": 2,
            "completeness": 0.5,
            "min": 1.5,
            "max": 2.5,
            "sum": 4.0,
            "mean": 2.0,
            "std_dev": pytest.approx(0.7071067811865476),
            "percentiles": pytest.approx([1.5 + n / 100 for n in range(1, 100)]),
        }

    def test_decimals_as_doubles(self):
        statistics = compute_statistics(
            pa.array([Decimal("12.50"), Decimal("0.75"), None], pa.decimal128(10, 2))
        )

        assert (statistics["min"], statistics["max"]) == (0.75, 12.5)
        assert (statistics["sum"], statistics["mean"]) == (13.25, 6.625)
        assert all(isinstance(statistics[name], float) for name in ("min", "max", "sum", "mean"))
        assert "unique_values" not in statistics

    def test_the_numbers_are_those_of_pandas(self):
        values = [0.5, 2.25, None, 7.0, 7.0, -3.5]
        described = pd.Series(values).describe()
        statistics = compute_statistics(pa.array(values))

        assert statistics["count"] == described["count"] == 5
        for ours, theirs in (("mean", "mean"), ("std_dev", "std"), ("min", "min"), ("max", "max")):
            assert statistics[ours] == pytest.approx(described[theirs])

    def test_strings(self):
        statistics = compute_statistics(pa.array(["se", "no", None, "se", "dk"]))

        assert statistics == {
            "count": 4,
            "num_null_values": 1,
            "num_non_null_values": 4,
            "completeness": 0.8,
            "exact_num_distinct_values": 3,
            "unique_values": ["dk", "no", "se"],
            "histogram": [
                {"value": "se", "count": 2, "ratio": 0.4},
                {"value": "dk", "count": 1, "ratio": 0.2},
                {"value": "no", "count": 1, "ratio": 0.2},
            ],
        }

    def test_booleans(self):
        statistics = compute_statistics(pa.array([True, None, True]))

        assert statistics["exact_num_distinct_values"] == 1
        assert statistics["unique_values"] == [True]
        assert "mean" not in statistics

    def test_other_types_have_the_counts(self):
        statistics = compute_statistics(pa.array([datetime(2026, 1, 1), None]))

        assert statistics == {
            "count": 1,
            "num_null_values": 1,
            "num_non_null_values": 1,
            "completeness": 0.5,
        }

    def test_no_values(self):
        empty = compute_statistics(pa.array([], pa.float64()))
        missing = compute_statistics(pa.array([None, None], pa.int64()))

        assert empty == {
            "count": 0,
            "num_null_values": 0,
            "num_non_null_values": 0,
            "completeness": 0.0,
        }
        assert missing == {
            "count": 0,
            "num_null_values": 2,
            "num_non_null_values": 0,
            "completeness": 0.0,
            "exact_num_distinct_values": 0,
            "unique_values": [],
            "histogram": [],
        }

    def test_one_value_has_no_standard_deviation(self):
        statistics = compute_statistics(pa.array([4.0]))

        assert statistics["mean"] == 4.0 and "std_dev" not in statistics

    def test_integers_above_the_exact_range_of_a_double(self):
        statistics = compute_statistics(pa.array([2**62 + 1, 2**62 + 3]))

        assert (statistics["min"], statistics["max"]) == (2**62 + 1, 2**62 + 3)
        assert statistics["mean"] == float(2**62)

    @pytest.mark.parametrize(
        ("values", "total", "mean", "deviation"),
        [
            ([2**53 + 1, -(2**53)], 1.0, 0.5, 2**53 * 2**0.5),
            ([2**53, 2**53 + 1], 2.0**54 + 1, 2.0**53, 0.5**0.5),
            ([-(2**63), 2**63 - 1, None], -1.0, -0.5, 2**64 * 0.5**0.5),
        ],
    )
    def test_integers_are_added_exactly(self, values, total, mean, deviation):
        statistics = compute_statistics(pa.array(values, pa.int64()))

        assert (statistics["sum"], statistics["mean"]) == (total, mean)
        assert statistics["std_dev"] == pytest.approx(deviation)

    def test_unsigned_and_narrow_integers_are_added_exactly(self):
        top = 2**64 - 1
        wide = compute_statistics(pa.array([top, top - 2], pa.uint64()))
        narrow = compute_statistics(pa.array([-128, 127, 127], pa.int8()))

        assert (wide["sum"], wide["std_dev"]) == (float(2 * top - 2), pytest.approx(2**0.5))
        assert (narrow["sum"], narrow["mean"]) == (126.0, 42.0)

    def test_more_distinct_values_than_are_listed(self):
        at_the_limit = compute_statistics(pa.array(range(MAX_DISTINCT_VALUES)))
        above = compute_statistics(pa.array([str(n) for n in range(MAX_DISTINCT_VALUES + 1)]))

        assert MAX_DISTINCT_VALUES == 1000
        assert len(at_the_limit["unique_values"]) == MAX_DISTINCT_VALUES
        assert above["exact_num_distinct_values"] == MAX_DISTINCT_VALUES + 1
        assert "unique_values" not in above

    def test_the_most_frequent_values_are_kept_above_the_limit(self):
        values = [str(n) for n in range(MAX_DISTINCT_VALUES + 5)] + ["7", "7", "9"]

        histogram = compute_statistics(pa.array(values))["histogram"]

        assert len(histogram) == MAX_DISTINCT_VALUES
        assert [(item["value"], item["count"]) for item in histogram[:3]] == [
            ("7", 3),
            ("9", 2),
            ("0", 1),
        ]

    def test_chunks_and_dictionaries(self):
        chunked = pa.chunked_array([pa.array(["a", "b"]), pa.array(["a", None])])
        encoded = pa.array(["a", "b", "a", None]).dictionary_encode()

        assert compute_statistics(chunked) == compute_statistics(encoded)
        assert compute_statistics(chunked)["unique_values"] == ["a", "b"]


@udf(float, mode="python")
def centred(value, statistics=OF_VALUE):
    return None if value is None else value - statistics.value.mean


@udf(float, mode="pandas")
def centred_pd(value, statistics=OF_VALUE):
    return value - statistics.value.mean


@udf(float, mode="arrow")
def centred_pa(value, statistics=OF_VALUE):
    return pc.subtract(pc.cast(value, pa.float64()), statistics.value.mean)


@udf(int, mode="python")
def inc(value):
    CALLS.append("inc")
    return value + 1


@udf(int, drop=["value"], mode="python")
def double(value):
    CALLS.append("double")
    return value * 2


@udf(int, mode="python")
def encoded(value, statistics=OF_VALUE):
    return None if value is None else statistics.value.unique_values.index(value)


@udf(int, mode="pandas")
def encoded_pd(value, statistics=OF_VALUE):
    return value.map({code: n for n, code in enumerate(statistics.value.unique_values)})


@udf(int, mode="arrow")
def encoded_pa(value, statistics=OF_VALUE):
    return pc.index_in(value, pa.array(statistics.value.unique_values))


XW = {"x": "bigint", "w": "bigint", "country": "string", "y": "bigint"}
TRAIN = pa.table({"x": [1, 3], "w": [5, 6], "country": ["se", "no"]})


class TestFit:
    def test_the_statistics_of_the_features_that_functions_read(self):
        functions = Transformations(XW, transformation_functions=[centred("x"), inc("w")])

        fitted = functions.fit(TRAIN)

        assert functions.statistics_features == ("x",)
        assert fitted == functions.statistics == {"x": compute_statistics(TRAIN.column("x"))}
        assert fitted["x"]["mean"] == 2.0
        # Nothing ran: no function reads statistics of an output.
        assert CALLS == []

    def test_what_is_returned_is_a_copy(self):
        functions = Transformations(XW, transformation_functions=[centred("x")])
        functions.fit(TRAIN)["x"]["mean"] = 100.0
        functions.statistics["x"]["mean"] = 100.0

        assert functions.statistics["x"]["mean"] == 2.0

    @pytest.mark.parametrize(
        "data",
        [
            TRAIN,
            TRAIN.to_batches()[0],
            TRAIN.to_pandas(),
            pl.from_arrow(TRAIN),
            TRAIN.to_pylist(),
        ],
        ids=["table", "batch", "pandas", "polars", "rows"],
    )
    def test_from_tables_frames_and_rows(self, data):
        functions = Transformations(
            XW, transformation_functions=[centred("x"), encoded("country").alias("code")]
        )
        fitted = functions.fit(data)

        assert fitted["x"]["mean"] == 2.0 and fitted["x"]["std_dev"] == pytest.approx(2**0.5)
        assert fitted["country"]["unique_values"] == ["no", "se"]

    def test_data_of_another_kind_is_refused(self):
        with pytest.raises(TransformationError, match="a pyarrow Table, a pandas or polars"):
            Transformations(XW, transformation_functions=[centred("x")]).fit(7)

    def test_a_feature_that_the_data_does_not_hold(self):
        functions = Transformations(XW, transformation_functions=[centred("x")])

        with pytest.raises(TransformationError, match="the data has no column 'x'"):
            functions.fit(pa.table({"w": [1]}))

    def test_statistics_of_an_output_that_another_function_drops(self):
        """From core/test_transformed_columns.py."""
        functions = Transformations(
            XW,
            transformation_functions=[
                inc("x").alias("a"),
                double("a").alias("b"),
                centred("a").alias("c"),
            ],
        )
        fitted = functions.fit(TRAIN)
        CALLS.clear()
        result = functions.apply_table(TRAIN)

        assert fitted["a"]["mean"] == 3.0 and list(fitted) == ["a"]
        assert result.column_names == ["x", "w", "country", "b", "c"]
        assert result.column("b").to_pylist() == [4, 8]
        assert result.column("c").to_pylist() == [-1.0, 1.0]
        assert sorted(CALLS) == ["double"] * 2 + ["inc"] * 2

    @pytest.mark.filterwarnings("ignore:.*is a column of the data and an output of")
    def test_statistics_after_a_function_replaced_the_feature(self):
        """From core/test_transformed_columns.py: the next stage reads the
        output, with the type its function returns."""

        @udf(float, mode="arrow")
        def halved(value):
            return pc.divide(pc.cast(value, pa.float64()), 2)

        functions = Transformations(
            XW, transformation_functions=[halved("x").alias("x"), centred_pa("x").alias("c")]
        )
        fitted = functions.fit(TRAIN)
        result = functions.apply_table(TRAIN)

        assert (fitted["x"]["min"], fitted["x"]["max"], fitted["x"]["mean"]) == (0.5, 1.5, 1.0)
        assert result.column("x").to_pylist() == [0.5, 1.5]
        assert result.column("c").to_pylist() == [-0.5, 0.5]

    @pytest.mark.filterwarnings("ignore:.*is a column of the data and an output of")
    def test_statistics_of_a_name_before_and_after_it_is_replaced_are_refused(self):
        """Statistics are kept by name: the mean of x cannot be 2 for the
        function that replaces x and 0 for the one that reads the result."""
        with pytest.raises(TransformationError, match="read the statistics of 'x'") as error:
            Transformations(
                XW,
                transformation_functions=[centred("x").alias("x"), centred("x").alias("c")],
            )
        assert "alias()" in str(error.value)
        # One of them alone, or both of the replaced column, are served.
        functions = Transformations(
            XW,
            transformation_functions=[
                centred("x").alias("x"),
                inc("x").alias("a"),
            ],
        )
        assert functions.fit(TRAIN)["x"]["mean"] == 2.0

    def test_statistics_in_two_stages(self):
        @udf(float, mode="python")
        def scaled(value, statistics=OF_VALUE):
            return value / statistics.value.max

        functions = Transformations(
            XW,
            transformation_functions=[
                centred("s").alias("c"),
                scaled("x").alias("s"),
                centred("c").alias("d"),
            ],
        )
        fitted = functions.fit(pa.table({"x": [1, 3, 4]}))

        # x, then s = x / 4, then c = s - mean(s).
        assert list(fitted) == ["x", "s", "c"]
        assert fitted["s"]["mean"] == pytest.approx(2 / 3)
        assert fitted["c"]["mean"] == pytest.approx(0.0)
        assert fitted["c"]["max"] == pytest.approx(1 / 3)

    def test_statistics_of_an_on_demand_feature(self):
        functions = Transformations(
            XW,
            on_demand_functions=[inc("x").alias("a")],
            transformation_functions=[centred("a").alias("c")],
        )

        # As a read without `transformed` returns the data: with the on-demand feature.
        assert functions.fit(pa.table({"x": [1, 3], "a": [10, 20]}))["a"]["mean"] == 15.0
        assert CALLS == []
        # As the data is read: the on-demand functions run first.
        assert functions.fit(TRAIN, raw=True)["a"]["mean"] == 3.0
        assert CALLS == ["inc", "inc"]
        with pytest.raises(TransformationError, match="the data has no column 'a'"):
            functions.fit(TRAIN)

    def test_statistics_of_a_label_need_the_labels(self):
        functions = Transformations(
            XW, labels=["y"], transformation_functions=[centred("x"), centred("y")]
        )
        labelled = TRAIN.append_column("y", pa.array([10, 30]))

        assert list(functions.fit(labelled)) == ["x", "y"]
        assert functions.apply_table(labelled).column("centred_y_").to_pylist() == [-10.0, 10.0]
        # Without the labels, the functions of a feature vector are fitted.
        assert list(functions.fit(TRAIN)) == ["x"]
        assert functions.apply_table(TRAIN).column_names == ["x", "w", "country", "centred_x_"]


class TestStatisticsAtARead:
    @pytest.mark.parametrize("function", [centred, centred_pd, centred_pa])
    def test_a_function_reads_them_by_the_name_of_its_argument(self, function):
        functions = Transformations(XW, transformation_functions=[function("x").alias("c")])
        functions.fit(pa.table({"x": [10, 20, 60]}))

        rows = functions.apply_rows([{"x": 1}, {"x": None}, {"x": 33}])
        table = functions.apply_table(pa.table({"x": [1, None, 33]}))

        assert [row["c"] for row in rows] == table.column("c").to_pylist() == [-29.0, None, 3.0]

    def test_the_statistics_name_the_feature(self):
        @udf(str, mode="python")
        def described(value, statistics=OF_VALUE):
            return f"{statistics.value.feature_name}: {statistics.value.count}"

        functions = Transformations(XW, transformation_functions=[described("w")])
        functions.fit(TRAIN)

        assert functions.apply_rows([{"w": 0}])[0]["described_w_"] == "w: 2"

    @pytest.mark.parametrize("function", [encoded, encoded_pd, encoded_pa])
    def test_the_distinct_values_encode_a_feature(self, function):
        functions = Transformations(
            XW, transformation_functions=[function("country").alias("code")]
        )
        functions.fit(pa.table({"country": ["se", "no", "se", None, "dk"]}))

        rows = functions.apply_rows([{"country": name} for name in ("se", None, "dk", "no")])
        table = functions.apply_table(pa.table({"country": ["se", None, "dk", "no"]}))

        assert [row["code"] for row in rows] == table.column("code").to_pylist() == [2, None, 0, 1]

    def test_statistics_that_are_not_fitted_are_an_error_at_the_read(self):
        functions = Transformations(XW, transformation_functions=[centred("x"), inc("w")])

        assert functions.statistics == {}
        for read in (
            lambda: functions.apply_rows([{"x": 1, "w": 1}]),
            lambda: functions.apply_table(TRAIN),
        ):
            with pytest.raises(TransformationError, match="which are not fitted") as error:
                read()
            assert "centred reads the statistics of ['x']" in str(error.value)
            assert "fit_statistics" in str(error.value)
        # Without the model-dependent functions none are needed.
        assert functions.apply_table(TRAIN, transform=False).equals(TRAIN)

    def test_set_from_a_dict(self):
        functions = Transformations(XW, transformation_functions=[centred("x")])
        given = {"x": {"mean": 10.0, "percentiles": [1, 2]}, "unused": {"mean": 0}}
        functions.statistics = given
        given["x"]["mean"] = 0.0

        assert functions.apply_rows([{"x": 12}])[0]["centred_x_"] == 2.0
        assert functions.statistics["x"] == {"mean": 10.0, "percentiles": [1, 2]}

    def test_statistics_set_by_name_can_be_any(self):
        @udf(float, mode="python")
        def clipped(value, statistics=OF_VALUE):
            low, high = statistics.value.percentiles
            return float(min(max(value, low), high))

        functions = Transformations(XW, transformation_functions=[clipped("x")])
        functions.statistics = {"x": {"percentiles": [2, 5]}}

        assert [row["clipped_x_"] for row in functions.apply_rows([{"x": 1}, {"x": 9}])] == [
            2.0,
            5.0,
        ]

    def test_some_statistics_of_a_function_are_missing(self):
        of_both = TransformationStatistics("value", "other")

        @udf(float, mode="python")
        def between(value, other, statistics=of_both):
            return statistics.value.mean - statistics.other.mean

        functions = Transformations(XW, transformation_functions=[between("x", "w")])
        functions.statistics = {"x": {"mean": 1.0}}

        with pytest.raises(TransformationError, match=r"statistics of \['w'\], which are not"):
            functions.apply_rows([{"x": 1, "w": 1}])

    def test_they_are_dicts_and_can_be_cleared(self):
        functions = Transformations(XW, transformation_functions=[centred("x")])

        with pytest.raises(TransformationError, match="statistics of 'x' have to be a dict"):
            functions.statistics = {"x": 3.0}
        functions.statistics = {"x": {"mean": 1.0}}
        functions.statistics = None
        assert functions.statistics == {}

    def test_a_function_gets_its_own_object(self):
        @udf(float, mode="python")
        def writing(value, statistics=OF_VALUE):
            mean = statistics.value.mean
            statistics.set_statistics("value", {"mean": 0.0})
            return mean

        functions = Transformations(XW, transformation_functions=[writing("x"), centred("x")])
        functions.statistics = {"x": {"mean": 4.0}}

        rows = functions.apply_rows([{"x": 5}]) + functions.apply_rows([{"x": 5}])

        assert [(row["writing_x_"], row["centred_x_"]) for row in rows] == [(4.0, 1.0)] * 2
        assert OF_VALUE.value.mean is None
