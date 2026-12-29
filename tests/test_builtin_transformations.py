# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""The built-in functions against what those of Hopsworks return for the same
training data and the same values (tests/fixtures/builtin_transformations.json)."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pytest

from hops import builtin_transformations as builtin
from hops.errors import TransformationError
from hops.transformation import MAX_DISTINCT_VALUES, Transformations
from hops.udf import Udf, udf

CASES = json.loads(
    (Path(__file__).parent / "fixtures" / "builtin_transformations.json").read_text("utf-8")
)
FUNCTIONS = {name: value for name, value in vars(builtin).items() if isinstance(value, Udf)}
TYPES = {"double": pa.float64(), "string": pa.string()}


def fitted(case):
    function = FUNCTIONS[case["function"]]("x")
    if case["context"]:
        function.transformation_context = case["context"]
    functions = Transformations({"x": case["type"]}, transformation_functions=[function])
    functions.fit(pa.table({"x": pa.array(case["train"], TYPES[case["type"]])}))
    return functions


def ids(case):
    return f"{case['function']}-{len(case['train'])}-{case['context']}"


def test_every_function_has_a_case():
    assert len(FUNCTIONS) == 18
    assert {case["function"] for case in CASES} == set(FUNCTIONS)
    assert all(function.dropped == ("feature",) for function in FUNCTIONS.values())


@pytest.mark.parametrize("case", CASES, ids=ids)
def test_a_table_gets_the_values_of_hopsworks(case):
    data = pa.table({"x": pa.array(case["data"], TYPES[case["type"]])})

    result = fitted(case).apply_table(data)

    assert result.num_columns == len(case["expected"])
    for column, expected in zip(result.columns, case["expected"]):
        assert column.to_pylist() == pytest.approx(expected)


@pytest.mark.parametrize("case", CASES, ids=ids)
def test_a_vector_gets_the_values_of_a_table(case):
    rows = fitted(case).apply_rows([{"x": value} for value in case["data"]])

    for at, row in enumerate(rows):
        expected = [column[at] for column in case["expected"]]
        assert list(row.values()) == pytest.approx(expected)


@pytest.mark.parametrize("name", FUNCTIONS)
def test_a_function_can_be_saved(name):
    loaded = Udf.from_dict(FUNCTIONS[name]("x").to_dict())

    assert (loaded.name, loaded.features) == (name, ("x",))


COLUMNS = {"country": "string", "age": "bigint"}


class TestOneHotEncoder:
    TRAIN = pa.table({"country": ["se", "no", "se", None, "dk"], "age": [1, 2, 3, 4, 5]})

    def functions(self, *more):
        return Transformations(
            COLUMNS, transformation_functions=[builtin.one_hot_encoder("country"), *more]
        )

    def test_it_has_an_output_for_each_category_of_the_training_data(self):
        functions = self.functions()
        functions.fit(self.TRAIN)

        assert functions.columns(["country", "age"]) == [
            "age",
            *(f"one_hot_encoder_country_{index}" for index in range(3)),
        ]
        assert [feature.type for feature in functions.features(["country", "age"])] == [
            "bigint",
            *["boolean"] * 3,
        ]
        [row] = functions.apply_rows([{"country": "no", "age": 7}])
        assert list(row.values()) == [7, False, True, False]

    def test_an_alias_starts_the_names(self):
        functions = Transformations(
            COLUMNS,
            transformation_functions=[builtin.one_hot_encoder("country").alias("lives_in")],
        )
        functions.fit(self.TRAIN)

        assert functions.columns(["country"]) == ["lives_in_0", "lives_in_1", "lives_in_2"]

    def test_its_columns_are_not_known_before_the_statistics(self):
        functions = self.functions()

        with pytest.raises(TransformationError, match="one for each distinct value"):
            functions.columns(["country", "age"])
        with pytest.raises(TransformationError, match="not fitted"):
            functions.apply_rows([{"country": "no", "age": 7}])
        assert functions.columns(["country", "age"], transform=False) == ["country", "age"]

    def test_statistics_bound_to_a_copy_do_not_reach_the_original(self):
        functions = self.functions()
        functions.fit(self.TRAIN)
        other = functions.bound({"country": {"unique_values": ["fi"]}})

        assert len(other.columns(["country"])) == 1
        assert len(functions.columns(["country"])) == 3

    def test_beside_a_function_whose_statistics_need_another_to_run_first(self):
        functions = self.functions(
            builtin.impute_mean("age").alias("age_filled"), builtin.standard_scaler("age_filled")
        )
        functions.fit(self.TRAIN)

        assert set(functions.statistics) == {"country", "age", "age_filled"}
        assert functions.apply_table(self.TRAIN).num_columns == 4

    def test_a_feature_with_too_many_values(self):
        functions = self.functions()

        with pytest.raises(TransformationError, match="at most 1000 values"):
            functions.fit(
                pa.table(
                    {
                        "country": [str(n) for n in range(MAX_DISTINCT_VALUES + 1)],
                        "age": range(MAX_DISTINCT_VALUES + 1),
                    }
                )
            )


class TestManyValues:
    """A feature with more distinct values than the statistics list."""

    MANY = pa.table({"shop": [str(n) for n in range(MAX_DISTINCT_VALUES + 1)] + ["7", "7", None]})

    def test_label_encoder_says_what_it_lacks(self):
        functions = Transformations(
            {"shop": "string"}, transformation_functions=[builtin.label_encoder("shop")]
        )

        with pytest.raises(TransformationError, match="label_encoder needs the distinct values"):
            functions.fit(self.MANY)

    def test_functions_that_go_by_frequency_have_the_most_frequent(self):
        functions = Transformations(
            {"shop": "string"}, transformation_functions=[builtin.impute_mode("shop")]
        )
        functions.fit(self.MANY)

        [filled] = functions.apply_table(self.MANY).columns

        assert filled.to_pylist()[-1] == "7"


class TestContext:
    def test_the_context_of_a_call_replaces_that_of_the_function(self):
        @udf(int, mode="python")
        def shifted(x, context):
            return x + context.get("by", 0) + context.get("more", 0)

        function = shifted("x").alias("y")
        function.transformation_context = {"by": 10, "more": 100}
        functions = Transformations({"x": "bigint"}, transformation_functions=[function])

        def value(context):
            return functions.apply_rows([{"x": 1}], context=context)[0]["y"]

        assert value(None) == value({}) == 111
        assert value({"by": 1}) == 2

    def test_it_is_part_of_the_saved_function(self):
        function = builtin.winsorize("x")
        function.transformation_context = {"p_low": 5}

        assert Udf.from_dict(function.to_dict()).transformation_context == {"p_low": 5}

    def test_it_is_a_dict(self):
        with pytest.raises(TransformationError, match="has to be a dict"):
            builtin.winsorize("x").transformation_context = [1]


@pytest.mark.parametrize("scaler", ["min_max_scaler", "standard_scaler", "robust_scaler"])
@pytest.mark.parametrize("low, high", [(-100, 100), (100, 100)])
def test_a_scaler_takes_the_whole_range_of_a_narrow_integer(scaler, low, high):
    functions = Transformations({"x": "tinyint"}, transformation_functions=[FUNCTIONS[scaler]("x")])
    functions.fit(pa.table({"x": pa.array([low, high] * 50, pa.int8())}))
    values = [-128, low, high, 127]

    [column] = functions.apply_table(pa.table({"x": pa.array(values, pa.int8())})).columns
    rows = functions.apply_rows([{"x": value} for value in values])

    assert column.to_pylist() == pytest.approx([next(iter(row.values())) for row in rows])
    assert column.to_pylist() == sorted(column.to_pylist())
