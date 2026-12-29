# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""The transformation functions of a feature view: output names, the order
they run in, the columns afterwards, what a set refuses, and the two drivers,
which give the same values for the same data in every mode.

Ported from hopsworks-api's tests/test_transformation_function.py,
core/test_transformation_execution_dag.py, core/test_transformed_columns.py,
core/test_arrow_udf.py and core/test_vector_server_batch.py where the rule is
the same."""

import copy
import logging
import subprocess
import sys
import warnings
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pytest

from hops.transformation import (
    MODEL_DEPENDENT,
    ON_DEMAND,
    TransformationError,
    TransformationFunction,
    TransformationGraph,
    Transformations,
    TransformationStatistics,
    TransformedFeature,
    default_output_names,
)
from hops.udf import udf

CALLS = []


@pytest.fixture(autouse=True)
def calls():
    CALLS.clear()
    return CALLS


def in_view(function, kind=MODEL_DEPENDENT):
    return TransformationFunction(
        function, kind, function.output_names or default_output_names(function, kind)
    )


@udf(int, mode="python")
def inc(value):
    return value + 1


@udf(int, drop=["value"], mode="python")
def double(value):
    return value * 2


@udf(int, mode="python")
def x(x):
    return x + 1


class TestOutputNames:
    """Ported from the test_generate_output_column_names tests."""

    def test_one_argument_one_output(self):
        @udf(int)
        def plus(col1):
            return col1 + 1

        assert default_output_names(plus, MODEL_DEPENDENT) == ("plus_col1_",)
        assert default_output_names(plus, ON_DEMAND) == ("plus",)

    def test_the_features_a_function_is_bound_to(self):
        @udf(int)
        def plus(col1):
            return col1 + 1

        assert default_output_names(plus("amount"), MODEL_DEPENDENT) == ("plus_amount_",)
        assert default_output_names(plus("amount"), ON_DEMAND) == ("plus",)

    def test_several_arguments_one_output(self):
        @udf(int)
        def total(col1, col2, col3):
            return col1 + col2 + col3

        assert default_output_names(total, MODEL_DEPENDENT) == ("total_col1_col2_col3_",)
        assert default_output_names(total, ON_DEMAND) == ("total",)

    def test_one_argument_several_outputs(self):
        @udf([int, float, int])
        def parts(col1):
            return col1, col1, col1

        assert default_output_names(parts, MODEL_DEPENDENT) == (
            "parts_col1_0",
            "parts_col1_1",
            "parts_col1_2",
        )
        assert default_output_names(parts, ON_DEMAND) == ("parts_0", "parts_1", "parts_2")

    def test_several_arguments_several_outputs(self):
        @udf([int, float])
        def parts(col1, col2, col3):
            return col1, col2

        assert default_output_names(parts, MODEL_DEPENDENT) == (
            "parts_col1_col2_col3_0",
            "parts_col1_col2_col3_1",
        )
        assert default_output_names(parts, ON_DEMAND) == ("parts_0", "parts_1")

    @pytest.mark.parametrize("kind", [MODEL_DEPENDENT, ON_DEMAND])
    def test_a_function_with_the_name_of_its_input_replaces_it(self, kind):
        @udf(int)
        def amount(amount, other):
            return amount + other

        assert default_output_names(amount, kind) == ("amount",)
        assert default_output_names(amount("price", "amount"), kind) == ("amount",)

    def test_but_not_an_input_it_drops_or_with_several_outputs(self):
        @udf(int, drop=["amount"])
        def amount(amount):
            return amount

        @udf([int, int])
        def price(price):
            return price, price

        @udf(int)
        def total(amount):
            return amount

        assert default_output_names(amount, MODEL_DEPENDENT) == ("amount_amount_",)
        assert default_output_names(amount, ON_DEMAND) == ("amount",)
        assert default_output_names(price, MODEL_DEPENDENT) == ("price_price_0", "price_price_1")
        assert default_output_names(total("total"), MODEL_DEPENDENT) == ("total",)

    def test_a_name_that_is_too_long_is_cut(self, caplog):
        @udf(int)
        def test(
            long_feature_name1,
            long_feature_name2,
            long_feature_name3,
            long_feature_name4,
            long_feature_name5,
            long_feature_name6,
            long_feature_name7,
        ):
            return long_feature_name1

        with caplog.at_level(logging.WARNING):
            names = default_output_names(test, MODEL_DEPENDENT)

        assert names == ("test_long_feature_name1_long_feature_name2_long_feature_name3_l",)
        assert "longer than 63 characters and were cut" in caplog.text
        assert "test(long_feature_name1, long_feature_name2" in caplog.text

    def test_several_names_that_are_too_long_keep_their_number(self):
        @udf([int, int, int])
        def test(
            long_feature_name1,
            long_feature_name2,
            long_feature_name3,
            long_feature_name4,
            long_feature_name5,
            long_feature_name6,
            long_feature_name7,
        ):
            return long_feature_name1, long_feature_name2, long_feature_name3

        assert default_output_names(test, MODEL_DEPENDENT) == (
            "test_long_feature_name1_long_feature_name2_long_feature_nam_0",
            "test_long_feature_name1_long_feature_name2_long_feature_nam_1",
            "test_long_feature_name1_long_feature_name2_long_feature_nam_2",
        )

    @pytest.mark.parametrize("kind", [MODEL_DEPENDENT, ON_DEMAND])
    def test_a_function_name_that_is_too_long(self, kind):
        @udf(int)
        def really_long_function_name_that_exceed_63_characters_causing_invalid_name_for_features(
            features,
        ):
            return features

        assert default_output_names(
            really_long_function_name_that_exceed_63_characters_causing_invalid_name_for_features,
            kind,
        ) == ("really_long_function_name_that_exceed_63_characters_causing_inv",)

    def test_a_view_names_the_outputs_that_have_no_alias(self):
        functions = Transformations(
            {"x": "bigint", "w": "bigint"},
            transformation_functions=[inc("x"), inc("w").alias("w_plus")],
            on_demand_functions=[inc("x")],
        )

        assert [f.output_names for f in functions.transformation_functions] == [
            ("inc_x_",),
            ("w_plus",),
        ]
        assert [f.output_names for f in functions.on_demand_functions] == [("inc",)]
        assert functions.transformation_functions[0].kind == MODEL_DEPENDENT
        assert functions.on_demand_functions[0].kind == ON_DEMAND
        assert repr(functions.on_demand_functions[0]) == "on-demand inc(x) -> inc"

    def test_a_view_keeps_its_own_copy_of_a_function(self):
        function = inc("x")
        functions = Transformations({"x": "bigint"}, transformation_functions=[function])
        function.alias("later")

        assert functions.transformation_functions[0].output_names == ("inc_x_",)
        assert functions.columns(["x"]) == ["x", "inc_x_"]


class TestGraph:
    """Ported from core/test_transformation_execution_dag.py."""

    def test_functions_that_do_not_depend_on_each_other(self):
        @udf(int)
        def add_one(col1):
            return col1 + 1

        @udf(int)
        def add_two(col1):
            return col1 + 2

        first, second = in_view(add_one), in_view(add_two)
        graph = TransformationGraph([first, second])

        assert graph.nodes == graph.functions == (first, second)
        assert graph.dependencies(first) == graph.dependencies(second) == ()
        assert graph.outputs == ("add_one_col1_", "add_two_col1_")
        assert len(graph) == 2

    def test_a_function_runs_after_those_it_reads(self):
        @udf(int)
        def add_one(col1):
            return col1 + 1

        @udf(int)
        def add_two(col1):
            return col1 + 2

        @udf(int)
        def add_three(add_one, add_two):
            return add_one + add_two

        first, second, third = (in_view(f, ON_DEMAND) for f in (add_one, add_two, add_three))
        graph = TransformationGraph([third, first, second])

        assert graph.functions == (third, first, second)
        assert graph.nodes == (first, second, third)
        assert graph.dependencies(first) == graph.dependencies(second) == ()
        assert graph.dependencies(third) == (first, second)
        assert graph.producer("add_one") is first and graph.producer("col1") is None

    def test_dependencies_through_aliases(self):
        @udf(int)
        def add_one(col1):
            return col1 + 1

        @udf(int)
        def add_two(col1):
            return col1 + 2

        @udf(int)
        def add(add_one, add_two):
            return add_one + add_two

        first = in_view(add_one("col1").alias("odt1"), ON_DEMAND)
        second = in_view(add_two("odt1").alias("odt2"), ON_DEMAND)
        third = in_view(add("odt1", "odt2"), ON_DEMAND)
        graph = TransformationGraph([first, second, third])

        assert graph.dependencies(first) == ()
        assert graph.dependencies(second) == (first,)
        assert graph.dependencies(third) == (first, second)
        assert graph.nodes == (first, second, third)

    def test_a_function_that_replaces_its_input_does_not_depend_on_itself(self):
        @udf(int)
        def col1(col1, col2):
            return col1 + col2

        @udf(int)
        def col2(col2):
            return col2 + 2

        @udf(int)
        def add(col1, col2):
            return col1 + col2

        first, second, third = (in_view(f, ON_DEMAND) for f in (col1, col2, add))
        graph = TransformationGraph([first, second, third])

        # The replaced input is no dependency, another function's output still is.
        assert graph.dependencies(first) == (second,)
        assert graph.dependencies(second) == ()
        assert graph.dependencies(third) == (first, second)
        assert graph.nodes == (second, first, third)

    def test_a_circle_is_refused(self):
        @udf(int)
        def add_one(col1, add_three):
            return col1 + 1

        @udf(int)
        def add_two(add_one):
            return add_one + 2

        @udf(int)
        def add_three(add_two, add_one):
            return add_two + add_one

        functions = [in_view(f, ON_DEMAND) for f in (add_one, add_two, add_three)]

        with pytest.raises(TransformationError, match="depend on each other in a circle") as error:
            TransformationGraph(functions)
        assert "add_one" in str(error.value) and "alias()" in str(error.value)

    def test_a_circle_through_aliases_is_refused(self):
        @udf(int)
        def f_a(out_b):
            return out_b + 1

        @udf(int)
        def f_b(out_a):
            return out_a + 1

        functions = [in_view(f_a("out_b").alias("out_a")), in_view(f_b("out_a").alias("out_b"))]

        with pytest.raises(TransformationError, match="in a circle: f_[ab] -> f_[ab] -> f_[ab]"):
            TransformationGraph(functions)

    def test_two_functions_with_one_output_are_refused(self):
        functions = [in_view(inc("x").alias("a")), in_view(double("w").alias("a"))]

        with pytest.raises(TransformationError, match="'a' is produced by both inc and double"):
            TransformationGraph(functions)

    def test_a_column_that_is_also_an_output_is_warned_about(self):
        @udf(int)
        def producer(col1):
            return col1 + 1

        @udf(int)
        def consumer(imputed):
            return imputed + 2

        first, second = in_view(producer("col1").alias("imputed")), in_view(consumer)

        with pytest.warns(UserWarning, match="is a column of the data and an output of producer"):
            graph = TransformationGraph([first, second], {"col1", "imputed"})
        assert graph.dependencies(second) == (first,)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            graph = TransformationGraph([first, second], {"col1"})
        assert graph.nodes == (first, second)

    def test_what_is_computed_from_a_name(self):
        functions = [in_view(inc("y").alias("a")), in_view(double("a").alias("b")), in_view(x)]
        graph = TransformationGraph(functions)

        assert graph.derived_from(["y"]) == {"y", "a", "b"}
        assert graph.derived_from(["x"]) == {"x"}
        assert graph.derived_from([]) == set()


# The functions of a view over the features x and w and the label y, and the
# columns of its feature vectors. From core/test_transformed_columns.py.
LAYOUTS = {
    "dropped output": (lambda: [inc("x").alias("a"), double("a").alias("b")], ["x", "w", "b"]),
    "given last function first": (
        lambda: [inc("a").alias("b"), inc("x").alias("a")],
        ["x", "w", "a", "b"],
    ),
    "dropped input": (lambda: [double("x").alias("a")], ["w", "a"]),
    "replaced input": (lambda: [x("x")], ["w", "x"]),
    "replaced and dropped input": (lambda: [double("x").alias("x")], ["w", "x"]),
    "replaced, then dropped by another": (lambda: [x("x"), double("x").alias("a")], ["w", "a"]),
}
XWY = {"x": "bigint", "w": "bigint", "y": "bigint"}


@pytest.mark.parametrize("case", LAYOUTS)
@pytest.mark.filterwarnings("ignore:.*is a column of the data and an output of")
class TestLayout:
    """Training data, its columns and the feature vectors of one view have the
    same columns, in one order."""

    def test_model_dependent_functions(self, case):
        make, expected = LAYOUTS[case]
        functions = Transformations(XWY, labels=["y"], transformation_functions=make())

        table = functions.apply_table(pa.table({"x": [1], "w": [5]}))
        training = functions.apply_table(pa.table({"x": [1], "w": [5], "y": [0]}))
        vector = functions.apply_rows([{"x": 1, "w": 5}])[0]

        assert functions.columns(["x", "w"]) == table.column_names == list(vector) == expected
        assert functions.columns(["x", "w", "y"]) == training.column_names == [*expected, "y"]
        assert [feature.name for feature in functions.features(["x", "w"])] == expected
        assert vector == table.to_pylist()[0]
        assert training.drop_columns(["y"]).equals(table)

    def test_on_demand_functions(self, case):
        make, expected = LAYOUTS[case]
        if case == "replaced and dropped input":
            # _dropped_feature_names: such an output of an on-demand function goes.
            expected = ["w"]
        functions = Transformations(XWY, labels=["y"], on_demand_functions=make())

        table = functions.apply_table(pa.table({"x": [1], "w": [5]}))
        vector = functions.apply_rows([{"x": 1, "w": 5}])[0]

        assert functions.columns(["x", "w"], transform=False) == expected
        assert functions.columns(["x", "w"]) == table.column_names == list(vector) == expected
        assert vector == table.to_pylist()[0]


class TestLabels:
    """An output computed from a label is a label, also through other
    functions. From core/test_transformed_columns.py."""

    @staticmethod
    def functions():
        return Transformations(
            XWY,
            labels=["y"],
            transformation_functions=[
                inc("y").alias("a"),
                double("a").alias("b"),
                inc("x").alias("c"),
            ],
        )

    def test_training_data_has_the_labels_at_the_end(self):
        functions = self.functions()
        table = functions.apply_table(pa.table({"x": [1], "y": [3], "w": [5]}))

        assert table.column_names == ["x", "w", "c", "y", "b"]
        assert table.to_pylist() == [{"x": 1, "w": 5, "c": 2, "y": 3, "b": 8}]
        assert functions.label_columns(table.column_names) == ["y", "b"]
        assert functions.features(["x", "y", "w"]) == (
            TransformedFeature("x", "bigint"),
            TransformedFeature("w", "bigint"),
            TransformedFeature("c", "bigint"),
            TransformedFeature("y", "bigint"),
            TransformedFeature("b", "bigint"),
        )

    def test_a_vector_has_none_of_them(self):
        functions = self.functions()

        assert functions.columns(["x", "w"]) == ["x", "w", "c"]
        assert functions.apply_rows([{"x": 1, "w": 5}]) == [{"x": 1, "w": 5, "c": 2}]
        assert functions.apply_table(pa.table({"x": [1], "w": [5]})).to_pylist() == [
            {"x": 1, "w": 5, "c": 2}
        ]

    def test_a_label_that_is_replaced(self):
        functions = Transformations(
            XWY,
            labels=["y"],
            transformation_functions=[double("y").alias("new_label"), inc("x").alias("a")],
        )

        assert functions.columns(["x", "w"]) == ["x", "w", "a"]
        assert functions.columns(["x", "w", "y"]) == ["x", "w", "a", "new_label"]
        assert functions.columns(["x", "w", "y"], transform=False) == ["x", "w", "y"]

    def test_the_features_of_training_data_are_those_of_a_vector_in_their_order(self):
        functions = Transformations(
            XWY,
            labels=["y"],
            transformation_functions=[
                inc("y").alias("a"),
                inc("x").alias("c"),
                inc("a").alias("b"),
                inc("w").alias("d"),
            ],
        )
        training = functions.columns(["y", "x", "w"])

        assert training == [*functions.columns(["x", "w"]), "y", "a", "b"]

    def test_a_function_that_reads_a_label_cannot_change_a_feature(self):
        @udf(int, drop=["x"], mode="python")
        def dropping(x, y):
            return x + y

        @udf(int, mode="python")
        def w(w, y):
            return w + y

        @udf(int, drop=["c"], mode="python")
        def through(c, a):
            return c + a

        refused = {
            "x": [dropping],
            "w": [w],
            # An output of a function that also runs for a feature vector.
            "c": [inc("y").alias("a"), inc("x").alias("c"), through],
        }
        for name, functions in refused.items():
            with pytest.raises(
                TransformationError, match=rf"cannot replace or drop \['{name}'\]"
            ) as error:
                Transformations(XWY, labels=["y"], transformation_functions=functions)
            assert "runs for training data only" in str(error.value)
        # A label can be replaced and dropped.
        Transformations(XWY, labels=["y"], transformation_functions=[double("y").alias("y")])


class TestRefusals:
    def test_what_is_not_made_with_udf(self):
        def plain(x):
            return x

        with pytest.raises(TransformationError, match="define one with the decorator hops.udf"):
            Transformations(XWY, transformation_functions=[plain])
        with pytest.raises(TransformationError, match="define one with the decorator hops.udf"):
            Transformations(XWY, on_demand_functions=["inc"])

    def test_an_input_that_is_neither_a_feature_nor_an_output(self):
        with pytest.raises(TransformationError, match="'v', which the transformation function"):
            Transformations(XWY, transformation_functions=[inc("v")])
        with pytest.raises(TransformationError, match=r"the features are \['w', 'x', 'y'\]"):
            Transformations(XWY, transformation_functions=[inc])

    def test_an_on_demand_function_can_read_what_the_request_gives(self):
        functions = Transformations(XWY, on_demand_functions=[inc("v"), double("inc").alias("d")])

        assert functions.request_parameters == ("v",)

    def test_an_on_demand_function_cannot_read_a_label(self):
        with pytest.raises(TransformationError, match="on-demand function inc reads the label 'y'"):
            Transformations(XWY, labels=["y"], on_demand_functions=[inc("y")])

    def test_an_on_demand_function_cannot_read_a_model_dependent_output(self):
        with pytest.raises(TransformationError, match="on-demand functions run first"):
            Transformations(
                XWY,
                transformation_functions=[inc("x").alias("a")],
                on_demand_functions=[inc("a").alias("b")],
            )

    def test_an_on_demand_function_cannot_read_statistics(self):
        of_value = TransformationStatistics("value")

        @udf(float)
        def centred(value, statistics=of_value):
            return value - statistics.value.mean

        Transformations(XWY, transformation_functions=[centred("x")])
        with pytest.raises(TransformationError, match="only a model-dependent function can read"):
            Transformations(XWY, on_demand_functions=[centred("x")])

    def test_two_functions_with_one_output(self):
        with pytest.raises(TransformationError, match="produced by both"):
            Transformations(XWY, transformation_functions=[inc("x"), inc("x")])
        with pytest.raises(TransformationError, match="produced by both"):
            Transformations(XWY, on_demand_functions=[inc("x"), inc("w")])

    def test_an_output_with_the_name_of_a_column_the_function_does_not_read(self):
        with pytest.raises(TransformationError, match=r"the outputs \['w'\] of the transformation"):
            Transformations(XWY, transformation_functions=[inc("x").alias("w")])
        with pytest.raises(TransformationError, match=r"the outputs \['w'\] of the transformation"):
            Transformations(XWY, on_demand_functions=[inc("x").alias("w")])
        with pytest.raises(
            TransformationError, match=r"the outputs \['inc'\] of the transformation"
        ):
            Transformations(
                XWY,
                on_demand_functions=[inc("x")],
                transformation_functions=[inc("w").alias("inc")],
            )
        Transformations(XWY, on_demand_functions=[inc("x")], transformation_functions=[inc("inc")])
        Transformations(XWY, transformation_functions=[inc("x").alias("x")])

    def test_a_function_is_not_the_source_of_its_own_input(self):
        with pytest.raises(TransformationError, match="'missing', which the transformation"):
            Transformations(XWY, transformation_functions=[inc("missing").alias("missing")])
        # An on-demand function takes it from the request, and says so.
        functions = Transformations(XWY, on_demand_functions=[inc("v").alias("v")])
        assert functions.request_parameters == ("v",)
        assert functions.apply_rows([{"x": 1}], request_parameters={"v": 4}) == [{"x": 1, "v": 5}]

    def test_a_circle(self):
        with pytest.raises(TransformationError, match="in a circle"):
            Transformations(
                XWY, transformation_functions=[inc("b").alias("a"), inc("a").alias("b")]
            )

    def test_a_feature_an_on_demand_function_drops_is_gone_for_the_others(self):
        with pytest.raises(
            TransformationError, match="reads 'x', which an on-demand function drops"
        ):
            Transformations(
                XWY,
                on_demand_functions=[double("x").alias("d")],
                transformation_functions=[inc("x").alias("a")],
            )

    def test_the_inputs_are_checked_before_anything_runs(self):
        @udf(int, mode="python")
        def recorded(value):
            CALLS.append(value)
            return value

        functions = Transformations(
            XWY, on_demand_functions=[recorded("x").alias("a"), recorded("v").alias("b")]
        )

        with pytest.raises(TransformationError, match=r"recorded reads \['v'\]"):
            functions.apply_rows([{"x": 1, "w": 2}])
        with pytest.raises(TransformationError, match=r"recorded reads \['v'\]"):
            functions.apply_table(pa.table({"x": [1], "w": [2]}))
        assert CALLS == []


FEATURES = {
    "id": "bigint",
    "amount": "double",
    "count": "int",
    "price": "decimal(10,2)",
    "name": "string",
    "seen": "timestamp",
    "day": "date",
    "active": "boolean",
}
SCHEMA = pa.schema(
    [
        ("id", pa.int64()),
        ("amount", pa.float64()),
        ("count", pa.int32()),
        ("price", pa.decimal128(10, 2)),
        ("name", pa.string()),
        ("seen", pa.timestamp("us")),
        ("day", pa.date32()),
        ("active", pa.bool_()),
    ]
)
ROWS = [
    {
        "id": 1,
        "amount": 10.0,
        "count": 4,
        "price": Decimal("12.50"),
        "name": "ab",
        "seen": datetime(2026, 1, 1, 12, 0),
        "day": date(2026, 1, 1),
        "active": True,
    },
    {
        "id": 2,
        "amount": None,
        "count": None,
        "price": None,
        "name": None,
        "seen": None,
        "day": None,
        "active": None,
    },
    {
        "id": 3,
        "amount": 2.5,
        "count": 8,
        "price": Decimal("0.75"),
        "name": "cde",
        "seen": datetime(2026, 3, 1, 0, 0, 0, 123456),
        "day": date(2026, 2, 28),
        "active": False,
    },
]
TABLE = pa.Table.from_pylist(ROWS, schema=SCHEMA)
# The same values as an online read can give them: a whole number of a double
# as an integer, a boolean as 0 or 1, a time with a zone, a decimal with
# fewer digits.
ROWS_AS_READ = [
    {
        "id": 1,
        "amount": 10,
        "count": 4.0,
        "price": Decimal("12.5"),
        "name": "ab",
        "seen": datetime(2026, 1, 1, 14, 0, tzinfo=timezone(timedelta(hours=2))),
        "day": date(2026, 1, 1),
        "active": 1,
    },
    ROWS[1],
    {
        "id": 3,
        "amount": 2.5,
        "count": 8,
        "price": 0.75,
        "name": "cde",
        "seen": datetime(2026, 3, 1, 0, 0, 0, 123456, tzinfo=timezone.utc),
        "day": date(2026, 2, 28),
        "active": 0,
    },
]
OUTPUTS = [
    {
        "ratio": 2.5,
        "loud": "AB",
        "length": 2,
        "next_seen": datetime(2026, 1, 2, 12, 0),
        "gross": 25.0,
        "day": date(2026, 1, 2),
        "inactive": False,
        "half": 1.25,
    },
    dict.fromkeys(["ratio", "loud", "length", "next_seen", "gross", "day", "inactive", "half"]),
    {
        "ratio": 0.3125,
        "loud": "CDE",
        "length": 3,
        "next_seen": datetime(2026, 3, 2, 0, 0, 0, 123456),
        "gross": 1.5,
        "day": date(2026, 3, 1),
        "inactive": True,
        "half": 0.15625,
    },
]
# By first output, and `half`, which reads `ratio`, after the ones that read no
# output.
ORDER = ["day", "gross", "ratio", "inactive", "loud", "length", "next_seen", "half"]
COLUMNS = ["id", "amount", "count", "price", "seen", "active", *ORDER]
EXPECTED = [
    {name: outputs[name] if name in outputs else row[name] for name in COLUMNS}
    for row, outputs in zip(ROWS, OUTPUTS)
]
ONE_DAY = pa.scalar(timedelta(days=1), pa.duration("us"))


@udf(float, mode="python")
def ratio_py(amount, count):
    return None if amount is None or count is None else amount / count


@udf(float, mode="python")
def halved_py(value):
    return None if value is None else value / 2


@udf([str, int], drop=["name"], mode="python")
def shout_py(name):
    return (None, None) if name is None else (name.upper(), len(name))


@udf(datetime, mode="python")
def next_day_py(seen):
    return None if seen is None else seen + timedelta(days=1)


@udf(float, mode="python")
def gross_py(price):
    return None if price is None else float(price * 2)


@udf(date, mode="python")
def tomorrow_py(day):
    return None if day is None else day + timedelta(days=1)


@udf(bool, mode="python")
def negated_py(active):
    return None if active is None else not active


@udf(float, mode="pandas")
def ratio_pd(amount, count):
    return amount / count


@udf(float, mode="pandas")
def halved_pd(value):
    return value / 2


@udf([str, int], drop=["name"], mode="pandas")
def shout_pd(name):
    return pd.DataFrame({"upper": name.str.upper(), "characters": name.str.len()})


@udf(datetime, mode="pandas")
def next_day_pd(seen):
    return seen + pd.Timedelta(days=1)


@udf(float, mode="pandas")
def gross_pd(price):
    return price.astype(float) * 2


@udf(date, mode="pandas")
def tomorrow_pd(day):
    return pd.to_datetime(day) + pd.Timedelta(days=1)


@udf(bool, mode="pandas")
def negated_pd(active):
    return active.map({True: False, False: True})


@udf(float, mode="arrow")
def ratio_pa(amount, count):
    return pc.divide(amount, pc.cast(count, pa.float64()))


@udf(float, mode="arrow")
def halved_pa(value):
    return pc.divide(value, 2.0)


@udf([str, int], drop=["name"], mode="arrow")
def shout_pa(name):
    return pc.utf8_upper(name), pc.utf8_length(name)


@udf(datetime, mode="arrow")
def next_day_pa(seen):
    return pc.add(seen, ONE_DAY)


@udf(float, mode="arrow")
def gross_pa(price):
    return pc.multiply(pc.cast(price, pa.float64()), 2.0)


@udf(date, mode="arrow")
def tomorrow_pa(day):
    return pc.add(pc.cast(day, pa.timestamp("us")), ONE_DAY)


@udf(bool, mode="arrow")
def negated_pa(active):
    return pc.invert(active)


# In default mode a function gets the values of a row online and Series
# otherwise, and has to work with both.
@udf(float)
def ratio_df(amount, count):
    if amount is None or count is None:
        return None
    return amount / count


@udf(float)
def halved_df(value):
    return None if value is None else value / 2


@udf([str, int], drop=["name"])
def shout_df(name):
    if isinstance(name, pd.Series):
        return name.str.upper(), name.str.len()
    return (None, None) if name is None else (name.upper(), len(name))


@udf(datetime)
def next_day_df(seen):
    return None if seen is None else seen + timedelta(days=1)


@udf(float)
def gross_df(price):
    if isinstance(price, pd.Series):
        return price.astype(float) * 2
    return None if price is None else float(price * 2)


@udf(date)
def tomorrow_df(day):
    if isinstance(day, pd.Series):
        return pd.to_datetime(day) + pd.Timedelta(days=1)
    return None if day is None else day + timedelta(days=1)


@udf(bool)
def negated_df(active):
    if isinstance(active, pd.Series):
        return active.map({True: False, False: True})
    return None if active is None else not active


def every_type(mode):
    """One function for each type of input and output, with a chain, several
    outputs, a drop, aliases and a replaced input, in one mode."""
    suffix = {"python": "py", "pandas": "pd", "arrow": "pa", "default": "df"}[mode]
    named = {
        name: globals()[f"{name}_{suffix}"]
        for name in ("ratio", "halved", "shout", "next_day", "gross", "tomorrow", "negated")
    }
    return Transformations(
        FEATURES,
        transformation_functions=[
            named["halved"]("ratio").alias("half"),
            named["ratio"]("amount", "count").alias("ratio"),
            named["shout"]("name").alias("loud", "length"),
            named["next_day"]("seen").alias("next_seen"),
            named["gross"]("price").alias("gross"),
            named["tomorrow"]("day").alias("day"),
            named["negated"]("active").alias("inactive"),
        ],
    )


MODES = ["python", "pandas", "arrow", "default"]


@pytest.mark.parametrize("mode", MODES)
class TestDriversAgree:
    """Rows, as feature vectors are read online, and a table, as batch and
    training data are read, give the same values."""

    def test_for_every_type_with_missing_values(self, mode):
        functions = every_type(mode)

        rows = functions.apply_rows(ROWS)
        table = functions.apply_table(TABLE)

        assert rows == table.to_pylist() == EXPECTED
        assert list(rows[0]) == table.column_names == functions.columns(list(FEATURES)) == COLUMNS

    def test_the_columns_have_the_declared_types(self, mode):
        functions = every_type(mode)
        table = functions.apply_table(TABLE)

        assert {name: str(table.schema.field(name).type) for name in OUTPUTS[0]} == {
            "ratio": "double",
            "loud": "string",
            "length": "int64",
            "next_seen": "timestamp[us]",
            "gross": "double",
            "day": "date32[day]",
            "inactive": "bool",
            "half": "double",
        }
        assert {feature.name: feature.type for feature in functions.features(list(FEATURES))} == {
            "id": "bigint",
            "amount": "double",
            "count": "int",
            "price": "decimal(10,2)",
            "seen": "timestamp",
            "active": "boolean",
            "ratio": "double",
            "loud": "string",
            "length": "bigint",
            "next_seen": "timestamp",
            "gross": "double",
            "day": "date",
            "inactive": "boolean",
            "half": "double",
        }

    def test_values_as_an_online_read_gives_them(self, mode):
        rows = every_type(mode).apply_rows(ROWS_AS_READ)

        assert [{name: row[name] for name in OUTPUTS[0]} for row in rows] == OUTPUTS
        # What no function made is returned as it was read.
        assert rows[0]["amount"] == 10 and isinstance(rows[0]["amount"], int)
        assert rows[0]["seen"] is ROWS_AS_READ[0]["seen"]

    def test_each_vector_is_the_one_read_alone(self, mode):
        functions = every_type(mode)

        assert functions.apply_rows(ROWS) == [functions.apply_rows([row])[0] for row in ROWS]

    def test_a_table_in_chunks_with_wider_and_zoned_columns(self, mode):
        stored = pa.schema(
            [
                ("id", pa.int64()),
                ("amount", pa.float64()),
                ("count", pa.int64()),
                ("price", pa.decimal128(12, 4)),
                ("name", pa.large_string()),
                ("seen", pa.timestamp("ns", tz="Europe/Stockholm")),
                ("day", pa.date32()),
                ("active", pa.int32()),
            ]
        )
        table = pa.concat_tables([TABLE.slice(0, 1), TABLE.slice(1)]).cast(stored)
        result = every_type(mode).apply_table(table)

        assert [{name: row[name] for name in OUTPUTS[0]} for row in result.to_pylist()] == OUTPUTS
        assert result.column("price").type == pa.decimal128(12, 4)

    def test_no_rows(self, mode):
        functions = every_type(mode)
        table = functions.apply_table(TABLE.slice(0, 0))

        assert functions.apply_rows([]) == []
        assert table.num_rows == 0 and table.column_names == COLUMNS
        assert table.schema.field("length").type == pa.int64()


def recorder(mode, return_type=float):
    @udf(return_type, mode=mode)
    def record(value):
        CALLS.append(value)
        return value

    return record


class TestWhatAFunctionIsGiven:
    def test_python_the_values_of_one_row(self):
        functions = Transformations(
            FEATURES, transformation_functions=[recorder("python")("amount")]
        )

        functions.apply_rows(ROWS_AS_READ)
        online = list(CALLS)
        CALLS.clear()
        functions.apply_table(TABLE)

        assert online == CALLS == [10.0, None, 2.5]
        assert [type(value) for value in online] == [float, type(None), float]

    @pytest.mark.parametrize(
        ("feature", "values"),
        [
            ("count", [4, None, 8]),
            ("price", [Decimal("12.50"), None, Decimal("0.75")]),
            ("name", ["ab", None, "cde"]),
            ("seen", [datetime(2026, 1, 1, 12, 0), None, datetime(2026, 3, 1, 0, 0, 0, 123456)]),
            ("day", [date(2026, 1, 1), None, date(2026, 2, 28)]),
            ("active", [True, None, False]),
        ],
    )
    def test_python_values_of_the_type_of_the_feature(self, feature, values):
        @udf(str, mode="python")
        def kind(value):
            CALLS.append(value)
            return type(value).__name__

        functions = Transformations(FEATURES, transformation_functions=[kind(feature)])
        online = functions.apply_rows(ROWS_AS_READ)
        given = list(CALLS)
        offline = functions.apply_table(TABLE)

        assert given == CALLS[3:] == values
        assert [type(value) for value in given] == [type(value) for value in values]
        assert [row[f"kind_{feature}_"] for row in online] == offline.column(-1).to_pylist()

    def test_pandas_one_series_for_the_table_and_one_for_each_vector(self):
        functions = Transformations(
            FEATURES, transformation_functions=[recorder("pandas")("amount")]
        )

        functions.apply_table(TABLE)
        (offline,) = CALLS
        CALLS.clear()
        functions.apply_rows(ROWS_AS_READ)

        assert isinstance(offline, pd.Series) and offline.name == "amount"
        assert offline.dtype == "float64" and offline.isna().tolist() == [False, True, False]
        assert [(len(series), series.name, str(series.dtype)) for series in CALLS] == [
            (1, "amount", "float64")
        ] * 3
        assert CALLS[0].iloc[0] == 10.0 and pd.isna(CALLS[1].iloc[0])

    def test_arrow_one_array_for_all_rows(self):
        functions = Transformations(
            FEATURES, transformation_functions=[recorder("arrow")("amount")]
        )

        functions.apply_rows(ROWS_AS_READ)
        functions.apply_table(TABLE)

        assert len(CALLS) == 2
        assert CALLS[0].equals(CALLS[1]) and CALLS[0].equals(pa.array([10.0, None, 2.5]))

    def test_arrow_arrays_of_the_type_of_the_feature(self):
        @udf([int, float, str, datetime, date, bool], mode="arrow")
        def all_of(count, price, name, seen, day, active):
            CALLS.append([array.type for array in (count, price, name, seen, day, active)])
            return count, price, name, seen, day, active

        functions = Transformations(FEATURES, transformation_functions=[all_of])
        functions.apply_rows(ROWS_AS_READ)
        functions.apply_table(TABLE)

        assert CALLS[0] == CALLS[1]
        assert [str(kind) for kind in CALLS[0]] == [
            "int32",
            "decimal128(10, 2)",
            "string",
            "timestamp[us]",
            "date32[day]",
            "bool",
        ]

    def test_default_is_python_for_vectors_and_pandas_for_tables(self):
        functions = Transformations(
            FEATURES, transformation_functions=[recorder("default")("amount")]
        )

        functions.apply_rows(ROWS[:1])
        functions.apply_table(TABLE)
        functions.apply_rows(ROWS[:1], online=False)
        functions.apply_table(TABLE, online=True)

        assert [type(value) for value in CALLS[:3]] == [float, pd.Series, pd.Series]
        assert CALLS[3:] == [10.0, None, 2.5]

    def test_a_missing_value_is_null_and_never_nan(self):
        table = pa.table({"amount": [1.0, float("nan"), None, -1.0]})

        @udf(float, mode="arrow")
        def log_of(amount):
            CALLS.append(amount.null_count)
            return pc.ln(amount)

        @udf(float, mode="python")
        def same(amount):
            CALLS.append(amount)
            return float("nan") if amount == 1.0 else amount

        functions = Transformations({"amount": "double"}, transformation_functions=[log_of, same])
        result = functions.apply_table(table).drop_columns(["amount"])
        rows = functions.apply_rows(table.to_pylist())

        # ln(-1) is NaN, which is stored as missing.
        assert result.column("log_of_amount_").to_pylist() == [0.0, None, None, None]
        assert result.column("same_amount_").to_pylist() == [None, None, None, -1.0]
        assert result.column("same_amount_").null_count == 3
        assert [(row["log_of_amount_"], row["same_amount_"]) for row in rows] == [
            tuple(row.values()) for row in result.to_pylist()
        ]
        assert CALLS == [2, 1.0, None, None, -1.0] * 2

    def test_an_input_that_does_not_fit_its_feature_names_the_feature_and_not_the_value(self):
        functions = Transformations(
            FEATURES, transformation_functions=[recorder("python", int)("count")]
        )

        with pytest.raises(
            TransformationError, match="cannot read the feature 'count' as int32"
        ) as e:
            functions.apply_rows([{**ROWS[0], "count": 4.5}])
        assert "4.5" not in str(e.value)
        with pytest.raises(TransformationError, match="cannot read the feature 'count' as int32"):
            functions.apply_table(pa.table({"count": ["many"]}))

    def test_a_collected_feature(self):
        @udf(int, mode="python")
        def newest(recent):
            return recent[0]["amount"] if recent else None

        @udf(int, mode="arrow")
        def collected_rows(recent):
            CALLS.append(recent.type)
            return pc.list_value_length(recent)

        collected = [
            [{"ts": datetime(2026, 1, 2), "amount": 7}, {"ts": datetime(2026, 1, 1), "amount": 5}],
            [],
        ]
        functions = Transformations(
            {"recent": "array<struct<ts:timestamp,amount:int>>"},
            transformation_functions=[newest, collected_rows],
        )
        rows = functions.apply_rows([{"recent": value} for value in collected])
        table = functions.apply_table(pa.table({"recent": collected}))

        assert [list(row.values())[1:] for row in rows] == [[2, 7], [0, None]]
        assert rows == table.to_pylist()
        assert (
            CALLS[0]
            == CALLS[1]
            == pa.list_(pa.struct([("ts", pa.timestamp("us")), ("amount", pa.int32())]))
        )


class TestWhatAFunctionReturns:
    """Ported from core/test_arrow_udf.py, TestResult."""

    @staticmethod
    def run(function, values=(1, 2)):
        functions = Transformations({"x": "bigint"}, transformation_functions=[function])
        table = functions.apply_table(pa.table({"x": list(values)}))
        assert functions.apply_rows([{"x": value} for value in values]) == table.to_pylist()
        return table.drop_columns(["x"])

    def test_several_arrow_outputs_as_a_tuple_a_list_or_a_struct(self):
        @udf([int, str], mode="arrow")
        def as_tuple(x):
            return x, pc.cast(x, pa.string())

        @udf([int, str], mode="arrow")
        def as_list(x):
            return [x, pc.cast(x, pa.string())]

        @udf([int, str], mode="arrow")
        def as_struct(x):
            texts = pc.cast(x, pa.string())
            return pa.StructArray.from_arrays([x, texts], names=["p", "q"], mask=pc.equal(x, 2))

        assert self.run(as_tuple).to_pydict() == {
            "as_tuple_x_0": [1, 2],
            "as_tuple_x_1": ["1", "2"],
        }
        assert self.run(as_list).to_pydict() == {"as_list_x_0": [1, 2], "as_list_x_1": ["1", "2"]}
        # The fields of a null struct are null.
        assert self.run(as_struct).to_pydict() == {
            "as_struct_x_0": [1, None],
            "as_struct_x_1": ["1", None],
        }

    def test_chunked_and_dictionary_results(self):
        @udf(str, mode="arrow")
        def chunked(x):
            return pa.chunked_array([pc.cast(x, pa.string()).dictionary_encode()])

        assert self.run(chunked, [1, 2, 1]).column(0).to_pylist() == ["1", "2", "1"]

    def test_a_result_is_cast_to_the_declared_type(self):
        @udf(float, mode="arrow")
        def count(x):
            return pa.array(range(len(x)), type=pa.int32())

        @udf(float, mode="python")
        def whole(x):
            return x

        @udf(str, mode="pandas")
        def text(x):
            return x

        assert self.run(count).column(0).type == pa.float64()
        assert self.run(whole).to_pydict() == {"whole_x_": [1.0, 2.0]}
        assert self.run(text).to_pydict() == {"text_x_": ["1", "2"]}

    def test_several_pandas_outputs_as_a_frame_or_a_tuple(self):
        @udf([int, float], mode="pandas")
        def as_frame(x):
            return pd.DataFrame({"a": x + 1, "b": x / 2})

        @udf([int, float], mode="pandas")
        def as_tuple(x):
            return x + 1, x / 2

        @udf(int, mode="pandas")
        def one_column(x):
            return pd.DataFrame({"a": x + 1})

        assert self.run(as_frame).to_pydict() == {
            "as_frame_x_0": [2, 3],
            "as_frame_x_1": [0.5, 1.0],
        }
        assert self.run(as_tuple).to_pydict() == {
            "as_tuple_x_0": [2, 3],
            "as_tuple_x_1": [0.5, 1.0],
        }
        assert self.run(one_column).to_pydict() == {"one_column_x_": [2, 3]}

    def test_a_pandas_result_is_taken_by_position(self):
        @udf(int, mode="pandas")
        def reindexed(x):
            return pd.Series((x + 1).to_numpy(), index=range(10, 10 + len(x)))

        assert self.run(reindexed).to_pydict() == {"reindexed_x_": [2, 3]}

    def test_a_timestamp_is_utc_without_a_zone(self):
        stockholm = timezone(timedelta(hours=2))

        @udf([datetime, datetime, datetime], mode="python")
        def moments_py(x):
            base = datetime(2026, 7, 1, 12, 0)
            return base, base.replace(tzinfo=stockholm), None if x == 1 else base.date()

        @udf([datetime, datetime], mode="arrow")
        def moments_pa(x):
            naive = pa.array([datetime(2026, 7, 1, 12, 0)] * len(x), pa.timestamp("ns"))
            return naive, naive.cast(pa.timestamp("s")).cast(pa.timestamp("s", tz="+02:00"))

        @udf(datetime, mode="pandas")
        def moments_pd(x):
            return pd.Series(pd.Timestamp("2026-07-01 12:00", tz="Europe/Stockholm"), index=x.index)

        assert self.run(moments_py).to_pylist() == [
            {
                "moments_py_x_0": datetime(2026, 7, 1, 12, 0),
                "moments_py_x_1": datetime(2026, 7, 1, 10, 0),
                "moments_py_x_2": None,
            },
            {
                "moments_py_x_0": datetime(2026, 7, 1, 12, 0),
                "moments_py_x_1": datetime(2026, 7, 1, 10, 0),
                "moments_py_x_2": datetime(2026, 7, 1, 0, 0),
            },
        ]
        assert self.run(moments_pa).to_pylist()[0] == {
            "moments_pa_x_0": datetime(2026, 7, 1, 12, 0),
            "moments_pa_x_1": datetime(2026, 7, 1, 12, 0),
        }
        assert self.run(moments_pd).schema.field(0).type == pa.timestamp("us")
        assert self.run(moments_pd).column(0).to_pylist() == [datetime(2026, 7, 1, 10, 0)] * 2

    @pytest.mark.parametrize(
        ("mode", "return_type", "body", "message"),
        [
            ("arrow", int, lambda x: pa.array([1.5] * len(x)), "does not fit the declared type"),
            ("arrow", int, lambda x: pa.array(["a"] * len(x)), "does not fit the declared type"),
            ("arrow", int, lambda x: pa.array([1]), "returned 1 values"),
            ("arrow", int, lambda x: 3, "has to return a pyarrow array for the output"),
            ("arrow", int, lambda x: pd.Series([1, 2]), "not Series"),
            ("arrow", [int, int], lambda x: x, "declares 2 outputs and has to return a tuple"),
            ("arrow", [int, int], lambda x: (x,), "declares 2 outputs and returned 1"),
            ("python", int, lambda x: 1.5, "does not fit the declared type bigint"),
            ("python", int, lambda x: "a", "does not fit the declared type bigint"),
            ("python", [int, int], lambda x: x, "has to return a tuple of 2 values"),
            ("python", [int, int], lambda x: (x,), "has to return a tuple of 2 values"),
            ("pandas", int, lambda x: x + 0.5, "does not fit the declared type"),
            ("pandas", int, lambda x: 3, "has to return a Series for the output"),
            ("pandas", int, lambda x: pd.Series([1, 2, 3]), "returned 3 values"),
            ("pandas", [int, int], lambda x: x, "has to return a DataFrame or a tuple of Series"),
            ("pandas", [int, int], lambda x: (x,), "declares 2 outputs and returned 1"),
            ("pandas", int, lambda x: pd.DataFrame({"a": x, "b": x}), "returned 2"),
        ],
    )
    def test_wrong_results_name_the_function(self, mode, return_type, body, message):
        @udf(return_type, mode=mode)
        def broken(x):
            return body(x)

        functions = Transformations({"x": "bigint"}, transformation_functions=[broken])

        with pytest.raises(TransformationError, match=message) as error:
            functions.apply_table(pa.table({"x": [1, 2]}))
        assert "broken" in str(error.value)

    def test_an_error_of_the_function_is_kept(self):
        @udf(int, mode="python")
        def failing(x):
            raise ZeroDivisionError("of the function")

        functions = Transformations({"x": "bigint"}, transformation_functions=[failing])

        with pytest.raises(ZeroDivisionError, match="of the function"):
            functions.apply_rows([{"x": 1}])
        with pytest.raises(ZeroDivisionError, match="of the function"):
            functions.apply_table(pa.table({"x": [1]}))


@udf(float, mode="arrow")
def share(amount, budget):
    CALLS.append(("share", len(amount)))
    return pc.divide(amount, pc.cast(budget, pa.float64()))


@udf(float, mode="arrow", drop=["amount"])
def scaled(amount, context=None):
    CALLS.append(("scaled", len(amount)))
    return pc.multiply(amount, context["factor"] if context else 2.0)


@udf(str, mode="python")
def label(share):
    CALLS.append(("label", 1))
    return "none" if share is None else f"{share:.2f}"


@udf(int)
def length(label):
    CALLS.append(("length", 1))
    return len(label)


@udf(float, mode="pandas")
def doubled(amount):
    CALLS.append(("doubled", len(amount)))
    return amount * 2


def mixed(**roles):
    """An on-demand function with a parameter of the request, and
    model-dependent functions in three modes that read its output."""
    return Transformations(
        {"id": "bigint", "amount": "double", "helper": "string", **roles.pop("more", {})},
        inference_helper_columns=["helper"],
        on_demand_functions=[share("amount", "budget").alias("share")],
        transformation_functions=[
            scaled("amount").alias("scaled"),
            label("share").alias("label"),
            length("label").alias("length"),
        ],
        **roles,
    )


VECTORS = [{"id": 1, "amount": 10.0}, {"id": 2, "amount": None}, {"id": 3, "amount": 30.0}]


class TestRequestParameters:
    """Ported from core/test_vector_server_batch.py."""

    def test_values(self):
        functions = mixed()
        rows = functions.apply_rows(
            VECTORS, request_parameters=[{"budget": 4}, {"budget": 4}, {"budget": 100}]
        )

        # `amount` is dropped.
        assert [list(row.values()) for row in rows] == [
            [1, 2.5, "2.50", 20.0, 4],
            [2, None, "none", None, 4],
            [3, 0.3, "0.30", 60.0, 4],
        ]
        assert list(rows[0]) == functions.columns(["id", "amount"])
        assert functions.request_parameters == ("budget",)

    def test_one_dict_is_for_every_row(self):
        rows = mixed().apply_rows(VECTORS, request_parameters={"budget": 4})

        assert [row["share"] for row in rows] == [2.5, None, 7.5]

    def test_each_vector_is_the_one_read_alone(self):
        """With parameters of different types: 4 is an integer and 2.5 is not."""
        functions = mixed()
        parameters = [{"budget": 4}, {"budget": 2.5}, {"budget": 7}]
        vectors = [{"id": 1, "amount": 10.0}, {"id": 3, "amount": 5}, {"id": 4, "amount": 8.0}]

        together = functions.apply_rows(vectors, request_parameters=parameters)

        assert together == [
            functions.apply_rows([vector], request_parameters=[parameter])[0]
            for vector, parameter in zip(vectors, parameters)
        ]
        assert [row["share"] for row in together] == [2.5, 2.0, 8.0 / 7]

    def test_an_arrow_function_without_a_typed_input_keeps_rows_of_one_type_together(self):
        @udf(str, mode="arrow")
        def half(budget):
            CALLS.append(str(budget.type))
            return pc.cast(pc.divide(budget, 2), pa.string())

        functions = Transformations({"id": "bigint"}, on_demand_functions=[half])
        rows = functions.apply_rows(
            [{"id": n} for n in range(5)],
            request_parameters=[{"budget": value} for value in (3, 3.0, 5, None, 7.0)],
        )

        # 3 divided by 2 is 1 for an integer and 1.5 for a float.
        assert [row["half"] for row in rows] == ["1", "1.5", "2", None, "3.5"]
        assert sorted(CALLS) == ["double", "int64", "null"]

    @pytest.mark.parametrize("transform", [True, False])
    def test_without_transform_only_the_on_demand_functions_run(self, transform):
        functions = mixed()
        rows = functions.apply_rows(
            VECTORS[:1], request_parameters={"budget": 4}, transform=transform
        )

        names = (
            ["id", "share", "label", "scaled", "length"] if transform else ["id", "amount", "share"]
        )
        assert list(rows[0]) == functions.columns(["id", "amount"], transform=transform) == names
        assert ("scaled", 1) in CALLS if transform else CALLS == [("share", 1)]

    def test_a_function_is_called_once_with_the_batch(self):
        mixed().apply_rows(VECTORS, request_parameters={"budget": 4})

        assert [call for call in CALLS if call[0] in ("share", "scaled")] == [
            ("share", 3),
            ("scaled", 3),
        ]
        assert CALLS.count(("label", 1)) == CALLS.count(("length", 1)) == 3

    def test_a_pandas_function_keeps_one_vector_at_a_time(self):
        functions = Transformations(
            {"id": "bigint", "amount": "double"},
            transformation_functions=[
                scaled("amount").alias("scaled"),
                doubled("amount").alias("doubled"),
            ],
        )
        rows = functions.apply_rows([VECTORS[0], VECTORS[2]])

        assert sorted(CALLS) == [("doubled", 1)] * 2 + [("scaled", 2)]
        assert [list(row.values()) for row in rows] == [[1, 20.0, 20.0], [3, 60.0, 60.0]]

    def test_one_context_for_the_request(self):
        rows = mixed().apply_rows(
            VECTORS, request_parameters={"budget": 4}, context={"factor": 10.0}
        )

        assert [row["scaled"] for row in rows] == [100.0, None, 300.0]

    def test_a_context_is_a_dict_and_a_function_gets_the_one_that_was_given(self):
        @udf(int, mode="python")
        def counted(amount, context):
            context["calls"] = context.get("calls", 0) + 1
            return context["calls"]

        functions = Transformations(
            {"id": "bigint", "amount": "double"}, transformation_functions=[counted]
        )
        context = {}

        def counts(**given):
            return [row["counted_amount_"] for row in functions.apply_rows(VECTORS, **given)]

        assert counts(context=context) == [1, 2, 3]
        assert context == {"calls": 3}
        # Without one, what a function writes does not reach the next read.
        assert counts() == counts() == [1, 2, 3]
        with pytest.raises(TransformationError, match="context has to be a dict"):
            functions.apply_rows(VECTORS, context="factor")

    def test_the_callers_values_are_not_written(self):
        vectors = copy.deepcopy(VECTORS)
        parameters = [{"budget": 4}, {"budget": 5}, {}]
        entries = [{"id": 1}, {"id": 2}, {"id": 3, "budget": 6}]

        mixed().apply_rows(vectors, request_parameters=parameters, entries=entries)

        assert vectors == VECTORS
        assert parameters == [{"budget": 4}, {"budget": 5}, {}]
        assert entries == [{"id": 1}, {"id": 2}, {"id": 3, "budget": 6}]

    def test_a_parameter_wins_over_the_row_and_the_entry_stands_in(self):
        functions = mixed()
        rows = functions.apply_rows(
            VECTORS,
            request_parameters=[{"budget": 4, "amount": 2.0}, {"budget": 4}, {}],
            entries=[{"id": 1, "budget": 40}, {"id": 2, "amount": 6.0}, {"id": 3, "budget": 3}],
            transform=False,
        )

        assert [list(row.values()) for row in rows] == [
            # The parameter is also the value of the column in the result.
            [1, 2.0, 0.5],
            [2, None, None],
            [3, 30.0, 10.0],
        ]

    def test_a_list_of_parameters_has_one_for_each_row(self):
        with pytest.raises(TransformationError, match="2 were given for 3 feature vectors"):
            mixed().apply_rows(VECTORS, request_parameters=[{"budget": 4}, {"budget": 4}])

    def test_a_row_without_its_request_parameter_is_named(self):
        with pytest.raises(
            TransformationError, match=r"share reads \['budget'\].*request_parameters"
        ):
            mixed().apply_rows(VECTORS, request_parameters=[{"budget": 4}, {}, {"budget": 4}])
        with pytest.raises(
            TransformationError, match=r"on-demand function share reads \['budget'\]"
        ):
            mixed().apply_rows(VECTORS)
        assert CALLS == []

    def test_a_parameter_with_the_name_of_a_feature_has_its_type(self):
        functions = mixed()

        rows = functions.apply_rows(
            VECTORS[:1], request_parameters={"budget": 4, "amount": 5}, transform=False
        )

        assert rows[0]["share"] == 1.25
        with pytest.raises(TransformationError, match="cannot read the feature 'amount' as double"):
            functions.apply_rows(VECTORS[:1], request_parameters={"budget": 4, "amount": "five"})

    def test_offline_a_parameter_is_a_column_of_the_data(self):
        functions = mixed(more={"budget": "int"}, training_helper_columns=["budget"])
        table = pa.table(
            {
                "id": [1, 2, 3],
                "amount": [10.0, None, 30.0],
                "budget": pa.array([4, 4, 100], pa.int32()),
            }
        )

        result = functions.apply_table(table, online=True)
        rows = functions.apply_rows(
            VECTORS, request_parameters=[{"budget": 4}, {"budget": 4}, {"budget": 100}]
        )

        # A helper column is read and is no column of the result.
        assert result.column_names == ["id", "share", "label", "scaled", "length"]
        assert result.to_pylist() == rows
        assert functions.request_parameters == ("budget",)
        assert functions.inputs(online=False) == ("budget",)
        assert functions.inputs(online=True) == ()

    def test_offline_a_parameter_that_is_no_column_is_refused(self):
        table = pa.table({"id": [1], "amount": [10.0]})

        with pytest.raises(TransformationError, match="training helper column") as error:
            mixed().apply_table(table)
        assert "on-demand function share reads ['budget']" in str(error.value)

    def test_helper_columns_that_a_function_reads(self):
        @udf(str, mode="python")
        def tagged(helper, other):
            return f"{helper}-{other}"

        functions = Transformations(
            {"id": "bigint", "helper": "string", "other": "string", "unused": "string"},
            inference_helper_columns=["helper", "unused"],
            training_helper_columns=["other"],
            transformation_functions=[tagged],
        )

        assert functions.inputs(online=True) == ("helper",)
        assert functions.inputs(online=False) == ("helper", "other")
        assert functions.inputs(online=True, transform=False) == ()
        assert functions.request_parameters == ("other",)
        assert functions.columns(["id", "helper", "other"]) == ["id", "tagged_helper_other_"]
        assert functions.apply_rows(
            [{"id": 1, "helper": "a"}], request_parameters={"other": "b"}
        ) == [{"id": 1, "tagged_helper_other_": "a-b"}]
        assert functions.apply_rows([{"id": 1, "helper": "a"}], transform=False) == [{"id": 1}]


class TestPandasIsOptional:
    def test_python_and_arrow_functions_run_without_pandas(self):
        program = (
            "import sys\n"
            "class NoPandas:\n"
            "    def find_spec(self, name, path=None, target=None):\n"
            "        if name.partition('.')[0] == 'pandas':\n"
            "            raise ModuleNotFoundError(\"No module named 'pandas'\", name=name)\n"
            "sys.meta_path.insert(0, NoPandas())\n"
            "import pyarrow as pa\n"
            "import pyarrow.compute as pc\n"
            "from hops.transformation import Transformations\n"
            "from hops.udf import udf\n"
            "@udf([float, str], mode='python')\n"
            "def half(x):\n"
            "    return (None, None) if x is None else (x / 2, str(x))\n"
            "@udf(float, mode='arrow')\n"
            "def twice(x):\n"
            "    return pc.multiply(x, 2.0)\n"
            "@udf(float)\n"
            "def same(x):\n"
            "    return x\n"
            "functions = Transformations({'x': 'double'}, transformation_functions=[half, twice])\n"
            "rows = functions.apply_rows([{'x': 3}, {'x': None}, {'x': float('nan')}])\n"
            "table = functions.apply_table(pa.table({'x': [3.0, None, float('nan')]}))\n"
            "assert [list(row.values())[1:] for row in rows] == [\n"
            "    list(row.values())[1:] for row in table.to_pylist()\n"
            "] == [[1.5, '3.0', 6.0], [None, None, None], [None, None, None]]\n"
            "assert functions.fit(table) == {}\n"
            "default = Transformations({'x': 'double'}, transformation_functions=[same])\n"
            "assert default.apply_rows([{'x': 3}]) == [{'x': 3, 'same_x_': 3.0}]\n"
            "try:\n"
            "    default.apply_table(pa.table({'x': [3.0]}))\n"
            "except ImportError as error:\n"
            "    print(error)\n"
        )
        done = subprocess.run(
            [sys.executable, "-c", program], capture_output=True, text=True, check=False
        )

        assert done.returncode == 0, done.stderr
        assert "needs pandas" in done.stdout and "pip install 'hops[pandas]'" in done.stdout


class TestStoredTypes:
    def test_a_timestamp_feature_that_is_stored_as_a_date(self):
        @udf(datetime, mode="arrow")
        def an_hour_later(seen):
            CALLS.append(seen.type)
            return pc.add(seen, pa.scalar(timedelta(hours=1), pa.duration("us")))

        functions = Transformations({"seen": "timestamp"}, transformation_functions=[an_hour_later])
        table = functions.apply_table(pa.table({"seen": [date(2026, 1, 1), None]}))
        rows = functions.apply_rows([{"seen": date(2026, 1, 1)}, {"seen": None}])

        assert CALLS == [pa.timestamp("us")] * 2
        assert table.column(1).to_pylist() == [datetime(2026, 1, 1, 1), None]
        assert [row["an_hour_later_seen_"] for row in rows] == table.column(1).to_pylist()


class TestPandasInputs:
    """A pandas function computes with the same numbers for one vector and
    for a table."""

    def test_an_integer_beside_a_missing_value_stays_exact(self):
        @udf(int, mode="pandas")
        def parity(x):
            return x % 2

        functions = Transformations({"x": "bigint"}, transformation_functions=[parity])
        values = [9_007_199_254_740_993, None]

        rows = functions.apply_rows([{"x": value} for value in values])
        table = functions.apply_table(pa.table({"x": pa.array(values, pa.int64())}))

        assert [row["parity_x_"] for row in rows] == [1, None]
        assert table.column("parity_x_").to_pylist() == [1, None]

    def test_a_boolean_beside_a_missing_value(self):
        @udf(bool, mode="pandas")
        def negated(active):
            return ~active

        functions = Transformations({"active": "boolean"}, transformation_functions=[negated])
        values = [True, None, False]

        rows = functions.apply_rows([{"active": value} for value in values])
        table = functions.apply_table(pa.table({"active": pa.array(values, pa.bool_())}))

        assert [row["negated_active_"] for row in rows] == [False, None, True]
        assert table.column("negated_active_").to_pylist() == [False, None, True]

    def test_a_series_is_nullable_only_where_a_value_is_missing(self):
        @udf(int, mode="pandas")
        def same(count):
            CALLS.append(str(count.dtype))
            return count

        functions = Transformations({"count": "int"}, transformation_functions=[same])

        functions.apply_table(pa.table({"count": pa.array([1, None], pa.int32())}))
        functions.apply_table(pa.table({"count": pa.array([1, 2], pa.int32())}))
        functions.apply_rows([{"count": 1}, {"count": None}])

        assert CALLS == ["Int64", "int64", "int64", "Int64"]

    def test_a_table_and_a_vector_compute_in_the_same_width(self):
        @udf(float)
        def ratio(x, y):
            return (x - y) / y

        @udf(float)
        def below(f):
            return f - 16777217.0

        functions = Transformations(
            {"x": "int", "y": "int", "f": "float"}, transformation_functions=[ratio, below]
        )
        row = {"x": 2_000_000_000, "y": -2_000_000_000, "f": 16777216.0}
        table = functions.apply_table(
            pa.table(
                {
                    "x": pa.array([row["x"]], pa.int32()),
                    "y": pa.array([row["y"]], pa.int32()),
                    "f": pa.array([row["f"]], pa.float32()),
                }
            )
        )
        [vector] = functions.apply_rows([row])
        assert (vector["ratio_x_y_"], vector["below_f_"]) == (-2.0, -1.0)
        assert table.column("ratio_x_y_").to_pylist() == [-2.0]
        assert table.column("below_f_").to_pylist() == [-1.0]
