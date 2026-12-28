# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""`hops.udf`: what the decorator reads off a function, binding to features,
output names, and the source a saved feature view keeps. Ported from
hopsworks-api's tests/test_hopswork_udf.py where the rule is the same."""

import copy
import importlib
import linecache
import math
import sys
import types
from datetime import date, datetime, time
from math import sqrt as root

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pytest

import hops
from hops.udf import (
    FeatureStatistics,
    TransformationError,
    TransformationStatistics,
    Udf,
    udf,
)

LIMIT = 10
AMOUNT_STATISTICS = TransformationStatistics("amount")


def helper(value):
    return value + 1


def functions_of(text, file, namespace):
    """The functions `text` defines, with `namespace` as the globals of
    their module and `file` as the name of its file."""
    code = compile(text, file, "exec")
    return {
        part.co_name: types.FunctionType(part, namespace)
        for part in code.co_consts
        if isinstance(part, types.CodeType)
    }


@udf(float, mode="arrow")
def log_amount(amount):
    return pc.ln(amount)


@udf([float, float], drop=["amount"], mode="python")
def root_and_floor(amount, weight):
    return root(amount), float(math.floor(weight))


@udf(float)
def scaled(amount: float, statistics=AMOUNT_STATISTICS) -> float:
    return (amount - statistics.amount.mean) / statistics.amount.std_dev


@udf(int, mode="python")
def capped(amount):
    return min(amount, LIMIT)


@udf(int, mode="python")
def bumped(amount):
    return helper(amount)


class TestDecorator:
    def test_it_is_exported(self):
        assert hops.udf is udf

    def test_the_decorated_name_is_a_udf(self):
        assert isinstance(log_amount, Udf)
        assert log_amount.name == "log_amount"
        assert log_amount.function(pa.array([1.0])).to_pylist() == [0.0]

    @pytest.mark.parametrize("mode", ["default", "python", "pandas", "arrow"])
    def test_modes(self, mode):
        @udf(int, mode=mode)
        def plus_one(feature):
            return feature + 1

        assert plus_one.mode == mode

    def test_the_mode_is_default_unless_given(self):
        @udf(int)
        def plus_one(feature):
            return feature + 1

        assert plus_one.mode == "default"
        assert plus_one.resolved_mode(online=True) == "python"
        assert plus_one.resolved_mode(online=False) == "pandas"
        assert log_amount.resolved_mode(online=True) == "arrow"

    def test_an_unknown_mode_is_refused(self):
        with pytest.raises(
            TransformationError, match="default, python, pandas, arrow, not 'invalid'"
        ):
            udf(int, mode="invalid")

    @pytest.mark.parametrize(
        ("python_type", "feature_type"),
        [
            (int, "bigint"),
            (float, "double"),
            (str, "string"),
            (bool, "boolean"),
            (datetime, "timestamp"),
            (date, "date"),
        ],
    )
    def test_one_output_type(self, python_type, feature_type):
        @udf(python_type)
        def one(feature):
            return feature

        assert one.return_types == (feature_type,)

    def test_several_output_types(self):
        @udf([int, float, str, bool, datetime, date])
        def six(feature):
            return feature

        assert six.return_types == ("bigint", "double", "string", "boolean", "timestamp", "date")

    def test_feature_type_names_are_output_types_too(self):
        @udf(["bigint", "double"])
        def two(feature):
            return feature, feature

        assert two.return_types == ("bigint", "double")

    @pytest.mark.parametrize("kind", [time, pd.DatetimeTZDtype, "pd.DatetimeTZDtype", list, None])
    def test_other_output_types_are_refused(self, kind):
        with pytest.raises(TransformationError, match="is not supported"):

            @udf([int, kind])
            def two(feature):
                return feature, feature

    def test_no_output_type_is_refused(self):
        with pytest.raises(TransformationError, match="at least one output type"):

            @udf([])
            def none(feature):
                return feature

    def test_the_decorator_without_a_return_type_is_refused(self):
        with pytest.raises(TransformationError, match=r"write @udf\(float\) above plus_one"):

            @udf
            def plus_one(feature):
                return feature + 1

    def test_only_a_function_with_a_name_is_decorated(self):
        with pytest.raises(TransformationError, match="defined with def"):
            udf(int)(lambda feature: feature + 1)
        with pytest.raises(TransformationError, match="defined with def"):
            udf(int)(len)

    def test_a_coroutine_function_is_refused(self):
        with pytest.raises(TransformationError, match="coroutine"):

            @udf(int)
            async def later(feature):
                return feature


class TestArguments:
    """Ported from the test_extract_function_arguments tests."""

    def test_no_arguments(self):
        with pytest.raises(TransformationError, match="has no parameter that takes a feature"):

            @udf(int)
            def nothing():
                return 1

    def test_only_reserved_arguments(self):
        with pytest.raises(TransformationError, match="has no parameter that takes a feature"):

            @udf(int)
            def nothing(context):
                return 1

    def test_one_argument(self):
        @udf(int)
        def one(arg1):
            return arg1

        assert one.arguments == one.features == ("arg1",)
        assert one.statistics_features == one.statistics_arguments == ()

    def test_one_argument_with_statistics(self):
        # The form the documentation shows: the object is made in the signature.
        @udf(int)
        def one(arg1, statistics=TransformationStatistics("arg1")):
            return arg1

        assert one.arguments == ("arg1",)
        assert one.statistics_features == ("arg1",)

    def test_type_hints_and_statistics(self):
        of_arg1 = TransformationStatistics("arg1")

        @udf(int)
        def one(arg1: pd.Series, statistics=of_arg1) -> pd.Series:
            return arg1

        assert one.arguments == ("arg1",)
        assert one.statistics_features == ("arg1",)

    def test_several_arguments(self):
        @udf(int)
        def several(arg1, arg2):
            return arg1

        assert several.arguments == ("arg1", "arg2")
        assert several.statistics_features == ()

    def test_statistics_of_some_arguments(self):
        of_two = TransformationStatistics("arg1", "arg3")

        @udf(int)
        def several(arg1: pd.Series, arg2, arg3: pd.Series, statistics=of_two) -> pd.Series:
            return arg1

        assert several.arguments == ("arg1", "arg2", "arg3")
        assert several.statistics_features == ("arg1", "arg3")

    def test_arguments_over_several_lines_with_comments(self):
        of_all = TransformationStatistics("arg1", "arg2", "arg3")

        @udf(int)
        def several(
            arg1: pd.Series,  # the first, of (some) kind
            arg2,  # the second
            arg3: pd.Series,
            statistics=of_all,  # all of them
        ) -> pd.Series:
            return arg1

        assert several.arguments == ("arg1", "arg2", "arg3")
        assert several.statistics_features == ("arg1", "arg2", "arg3")

    def test_context_is_not_a_feature(self):
        @udf(int)
        def one(arg1, context):
            return arg1

        assert one.arguments == ("arg1",)

    def test_a_reserved_parameter_can_stand_anywhere(self):
        of_arg1 = TransformationStatistics("arg1")

        @udf(int, mode="python")
        def weighted(context, arg1, statistics=of_arg1, arg2=0):
            return arg1 * context["factor"] + arg2 + statistics.arg1.max

        assert weighted.arguments == ("arg1", "arg2")
        result = weighted.executor({"arg1": {"max": 100}}, {"factor": 10}).execute(2, 3)
        assert result == 123

    def test_statistics_of_something_that_is_no_argument(self):
        with pytest.raises(TransformationError, match=r"statistics of \['arg3'\]"):
            of_arg3 = TransformationStatistics("arg3")

            @udf(int)
            def one(arg1, statistics=of_arg3):
                return arg1

    def test_statistics_without_the_names_of_the_arguments(self):
        with pytest.raises(TransformationError, match="needs a default that names the arguments"):

            @udf(int)
            def one(arg1, statistics):
                return arg1

    def test_other_kinds_of_parameters_are_refused(self):
        def star(*features):
            return 1

        def keywords(feature, **more):
            return 1

        def keyword_only(feature, *, other):
            return 1

        def positional_only(feature, /, other):
            return 1

        for function in (star, keywords, keyword_only, positional_only):
            with pytest.raises(TransformationError, match="is not an ordinary parameter"):
                udf(int)(function)


class TestDrop:
    def test_one_feature(self):
        @udf(int, drop="col1")
        def three(col1, col2, col3):
            return col1 + 1

        assert three.dropped == ("col1",)

    def test_several_features(self):
        @udf(int, drop=["col1", "col2"])
        def three(col1, col2, col3):
            return col1 + 1

        assert three.dropped == ("col1", "col2")

    def test_nothing_is_dropped_unless_asked(self):
        assert log_amount.dropped == ()

    def test_what_is_not_an_argument_cannot_be_dropped(self):
        with pytest.raises(TransformationError, match=r"cannot drop \['col4', 'col5'\]"):

            @udf(int, drop=["col1", "col4", "col5"])
            def three(col1, col2, col3):
                return col1 + 1

    def test_the_dropped_features_follow_their_arguments(self):
        assert root_and_floor.dropped == ("amount",)
        assert root_and_floor("price", "mass").dropped == ("price",)


class TestBinding:
    """Ported from the test_HopsworkUDf_call tests."""

    def test_one_argument(self):
        @udf(int)
        def plus_one(col1):
            return col1 + 1

        bound = plus_one("new_feature")

        assert bound.features == ("new_feature",)
        assert bound.arguments == ("col1",)
        assert plus_one.features == ("col1",)
        assert bound is not plus_one and bound.function is plus_one.function

    def test_statistics_follow_the_features(self):
        of_two = TransformationStatistics("col1", "col3")

        @udf(int)
        def three(col1, col2, col3, statistics=of_two):
            return col1 + statistics.col1.mean + statistics.col3.mean

        bound = three("f1", "f2", "f3")

        assert three.statistics_features == ("col1", "col3")
        assert bound.features == ("f1", "f2", "f3")
        assert bound.statistics_features == ("f1", "f3")
        assert bound.statistics_arguments == ("col1", "col3")

    def test_one_feature_for_each_argument(self):
        with pytest.raises(TransformationError, match="takes 2 features.*1 were given"):
            root_and_floor("price")

    def test_features_are_given_by_name(self):
        with pytest.raises(TransformationError, match="7 is not a name"):
            root_and_floor("price", 7)

    def test_one_feature_for_two_arguments(self):
        assert root_and_floor("price", "price").features == ("price", "price")

    def test_repr_names_the_function_and_its_features(self):
        assert repr(root_and_floor("price", "mass")) == "root_and_floor(price, mass)"


class TestAlias:
    """Ported from the test_alias tests."""

    @staticmethod
    def plus_and_minus():
        @udf([int, int])
        def add_and_sub(feature):
            return feature + 1, feature - 1

        return add_and_sub

    def test_names_are_none_until_given(self):
        assert self.plus_and_minus().output_names is None

    def test_one_output(self):
        @udf(int)
        def add_one(feature):
            return feature + 1

        assert add_one.alias("feature_plus_one").output_names == ("feature_plus_one",)
        assert add_one.alias(["again"]).output_names == ("again",)

    def test_several_outputs(self):
        named = self.plus_and_minus().alias("plus", "minus")
        listed = self.plus_and_minus().alias(["plus", "minus"])

        assert named.output_names == listed.output_names == ("plus", "minus")

    def test_it_changes_the_object_and_returns_it(self):
        function = self.plus_and_minus()

        assert function.alias("plus", "minus") is function

    def test_binding_and_naming(self):
        function = self.plus_and_minus()
        named = function("feature2").alias(["plus", "minus"])

        assert named.output_names == ("plus", "minus")
        assert named.features == ("feature2",)
        assert function.output_names is None
        assert named("feature3").output_names == ("plus", "minus")

    def test_one_name_for_each_output(self):
        with pytest.raises(TransformationError, match="has 2 outputs and was given 3 output names"):
            self.plus_and_minus().alias(["plus", "minus", "more"])

    def test_names_are_strings(self):
        with pytest.raises(TransformationError, match="have to be strings"):
            self.plus_and_minus().alias("plus", {"name": "col1"})

    def test_names_are_distinct(self):
        with pytest.raises(TransformationError, match="are not distinct"):
            self.plus_and_minus().alias("plus", "plus")

    def test_a_name_has_at_most_63_characters(self):
        self.plus_and_minus().alias("p" * 63, "minus")
        with pytest.raises(TransformationError, match="longer than 63 characters"):
            self.plus_and_minus().alias("invalid" * 10, "minus")


class TestExecute:
    def test_a_python_function(self):
        assert root_and_floor.execute(16.0, 2.5) == (4.0, 2.0)

    def test_a_pandas_function(self):
        @udf(float, mode="pandas")
        def doubled(value):
            return value * 2

        assert doubled.execute(pd.Series([1.0, 2.0])).tolist() == [2.0, 4.0]

    def test_an_arrow_function(self):
        assert log_amount.execute(pa.array([1.0, None])).to_pylist() == [0.0, None]

    def test_statistics_by_argument_and_context(self):
        of_value = TransformationStatistics("value")

        @udf(float, mode="python")
        def offset(value, context, statistics=of_value):
            return value - statistics.value.mean + context["shift"]

        bound = offset("price")

        assert bound.executor({"value": {"mean": 3.0}}, {"shift": 10}).execute(5.0) == 12.0

    def test_statistics_that_are_not_given_are_none(self):
        of_value = TransformationStatistics("value")

        @udf(float, mode="python")
        def mean_of(value, statistics=of_value):
            return statistics.value.mean

        assert mean_of.execute(5.0) is None

    def test_one_argument_for_each_parameter(self):
        with pytest.raises(TransformationError, match="takes 2 arguments; 1 were given"):
            root_and_floor.execute(1.0)


class TestStatisticsObjects:
    def test_the_arguments_a_function_has_statistics_of(self):
        statistics = TransformationStatistics("amount", "weight")

        assert statistics.features == ("amount", "weight")
        assert statistics.amount.feature_name == "amount"
        assert statistics.amount.mean is None

    def test_set_from_a_dict_or_an_object(self):
        statistics = TransformationStatistics("amount", "weight")
        statistics.set_statistics("amount", {"mean": 2.5, "min": 1})
        statistics.set_statistics("weight", FeatureStatistics("mass", {"max": 9}))

        assert (statistics.amount.mean, statistics.amount.min) == (2.5, 1)
        assert statistics.amount.feature_name == "amount"
        assert statistics.weight.feature_name == "mass" and statistics.weight.max == 9

    def test_a_computed_statistic_without_a_value_is_none(self):
        statistics = FeatureStatistics("amount", {"mean": 2.5})

        assert statistics.std_dev is None and statistics.unique_values is None
        assert statistics.to_dict() == {"mean": 2.5}

    def test_other_statistics_are_read_when_they_were_set(self):
        statistics = FeatureStatistics("amount", {"percentiles": [1, 2, 3]})

        assert statistics.percentiles == [1, 2, 3]
        with pytest.raises(AttributeError, match="feature 'amount' has no statistic 'median'"):
            _ = statistics.median

    def test_copies_and_equality(self):
        statistics = FeatureStatistics("amount", {"mean": 2.5})

        assert copy.deepcopy(statistics) == statistics == copy.copy(statistics)
        assert statistics != FeatureStatistics("amount", {"mean": 3.5})
        assert statistics != FeatureStatistics("other", {"mean": 2.5})


def module_from(tmp_path, name, text, package=None):
    """A module imported from a file with `text`, in `package` if given."""
    folder = tmp_path
    if package:
        folder = tmp_path / package
        folder.mkdir(exist_ok=True)
        (folder / "__init__.py").touch()
    (folder / f"{name}.py").write_text(text)
    sys.path.insert(0, str(tmp_path))
    importlib.invalidate_caches()
    try:
        return importlib.import_module(f"{package}.{name}" if package else name)
    finally:
        sys.path.remove(str(tmp_path))


@pytest.fixture
def forget_modules():
    before = set(sys.modules)
    yield
    for name in set(sys.modules) - before:
        del sys.modules[name]


class TestSource:
    def test_the_definition_without_its_decorator_and_the_imports_it_uses(self):
        assert log_amount.source == (
            "import pyarrow.compute as pc\n\n\ndef log_amount(amount):\n    return pc.ln(amount)\n"
        )

    def test_an_import_under_another_name(self):
        assert root_and_floor.source == (
            "import math\n"
            "from math import sqrt as root\n"
            "\n"
            "\n"
            "def root_and_floor(amount, weight):\n"
            "    return root(amount), float(math.floor(weight))\n"
        )

    def test_names_in_annotations_and_defaults_need_no_import(self):
        assert scaled.source == (
            "def scaled(amount: float, statistics=AMOUNT_STATISTICS) -> float:\n"
            "    return (amount - statistics.amount.mean) / statistics.amount.std_dev\n"
        )

    def test_a_udf_defined_in_a_loop_is_extracted_alone(self):
        functions = []
        for mode in ["default", "pandas", "python"]:

            @udf(int, drop=["feature"], mode=mode)
            def add_one(feature):
                return feature + 1

            @udf([int, int], drop=["feature"], mode=mode)
            def add_two(feature):
                return feature + 1, feature + 2

            functions.extend([add_one, add_two])

        for function in functions:
            assert function.source.startswith(f"def {function.name}(feature):\n    return ")
            assert "for mode in" not in function.source
            assert Udf.from_dict(function.to_dict()).mode == function.mode

    def test_an_import_inside_the_function(self):
        @udf(float, mode="python")
        def rounded_up(value):
            import math as local_math

            return float(local_math.ceil(value))

        assert rounded_up.source.startswith(
            "def rounded_up(value):\n    import math as local_math\n"
        )
        assert Udf.from_dict(rounded_up.to_dict()).execute(1.2) == 2.0

    def test_a_name_of_the_module_that_is_not_imported_is_refused(self):
        with pytest.raises(TransformationError, match=r"capped uses \['LIMIT'\] of the module"):
            _ = capped.source
        with pytest.raises(TransformationError, match=r"bumped uses \['helper'\] of the module"):
            bumped.to_dict()

    def test_a_variable_of_an_enclosing_function_is_refused(self):
        offset = 3

        @udf(int, mode="python")
        def shifted(value):
            return value + offset

        assert shifted.execute(1) == 4
        with pytest.raises(TransformationError, match=r"reads the variables \['offset'\]"):
            _ = shifted.source

    def test_a_function_without_source_is_refused(self):
        made = functions_of("def plus_one(value):\n    return value + 1\n", "<nowhere>", {})
        function = udf(int)(made["plus_one"])

        assert function.execute(1) == 2
        with pytest.raises(TransformationError, match="the source of plus_one is not at hand"):
            _ = function.source

    def test_the_source_is_the_one_the_function_was_defined_with(self, tmp_path, forget_modules):
        text = "from hops import udf\n\n\n@udf(int)\ndef plus(value):\n    return value + 1\n"
        module = module_from(tmp_path, "changing_udfs", text)
        (tmp_path / "changing_udfs.py").write_text(text.replace("value + 1", "value + 2 - 0"))
        linecache.checkcache()

        assert module.plus.source == "def plus(value):\n    return value + 1\n"

    def test_a_name_that_was_bound_again_is_imported_as_it_is_bound(self, tmp_path, forget_modules):
        text = (
            "import math\n"
            "from math import floor as round_value\n"
            "from math import floor as shown\n"
            "from hops import udf\n"
            "\n"
            "round_value = math.ceil\n"
            "shown = lambda x: 3\n"
            "\n"
            "\n"
            "@udf(int, mode='python')\n"
            "def rounded(x):\n"
            "    return round_value(x)\n"
            "\n"
            "\n"
            "@udf(int, mode='python')\n"
            "def fixed(x):\n"
            "    return shown(x)\n"
        )
        module = module_from(tmp_path, "rebinding_udfs", text)

        loaded = Udf.from_dict(module.rounded.to_dict())

        assert module.rounded.execute(1.25) == loaded.execute(1.25) == 2
        assert module.rounded.source.startswith("from math import ceil as round_value\n")
        # What the name holds now is nothing a module gives.
        with pytest.raises(TransformationError, match=r"fixed uses \['shown'\] of the module"):
            _ = module.fixed.source

    def test_a_name_that_is_bound_again_after_a_save_is_saved_as_it_is_bound(
        self, tmp_path, forget_modules
    ):
        text = (
            "import math\n"
            "from math import floor as round_value\n"
            "from hops import udf\n"
            "\n"
            "\n"
            "@udf(int, mode='python')\n"
            "def rounded(x):\n"
            "    return round_value(x)\n"
        )
        module = module_from(tmp_path, "rebound_udfs", text)
        assert Udf.from_dict(module.rounded.to_dict()).execute(1.25) == 1

        module.round_value = module.math.ceil

        assert module.rounded.execute(1.25) == 2
        assert Udf.from_dict(module.rounded.to_dict()).execute(1.25) == 2

    def test_a_relative_import_is_written_out(self, tmp_path, forget_modules):
        module_from(
            tmp_path,
            "scales",
            "FACTOR = 3\n\n\ndef scale(value):\n    return value * FACTOR\n",
            "udf_package",
        )
        text = (
            "from hops import udf\n"
            "from .scales import scale\n"
            "from . import scales as tables\n"
            "\n"
            "\n"
            "@udf(int, mode='python')\n"
            "def tripled(value):\n"
            "    return scale(value) + tables.FACTOR - 3\n"
        )
        module = module_from(tmp_path, "functions", text, "udf_package")

        assert module.tripled.source.startswith(
            "from udf_package.scales import scale\nfrom udf_package import scales as tables\n"
        )

    def test_a_name_imported_elsewhere_is_imported_from_its_object(self):
        """As in a notebook, where another cell holds the import statements."""
        text = (
            "def area(radius):\n"
            "    return power(radius, 2) + maths.floor(0.5)\n"
            "\n"
            "\n"
            "def circle(radius):\n"
            "    return pi * power(radius, 2)\n"
        )
        file = "<cell of test_udf>"
        linecache.cache[file] = (len(text), None, text.splitlines(True), file)
        namespace = {"pi": math.pi, "power": math.pow, "maths": math, "__name__": "__main__"}
        try:
            cell = functions_of(text, file, namespace)
            area = udf(float, mode="python")(cell["area"])
            circle = udf(float, mode="python")(cell["circle"])

            assert area.source == (
                "import math as maths\n"
                "from math import pow as power\n"
                "\n"
                "\n"
                "def area(radius):\n"
                "    return power(radius, 2) + maths.floor(0.5)\n"
            )
            assert Udf.from_dict(area.to_dict()).execute(2.0) == 4.0
            with pytest.raises(TransformationError, match=r"circle uses \['pi'\] of the module"):
                _ = circle.source
        finally:
            del linecache.cache[file]


class TestStoredFunction:
    def test_what_is_stored(self):
        bound = root_and_floor("price", "mass").alias("price_root", "mass_floor")

        assert bound.to_dict() == {
            "name": "root_and_floor",
            "sourceCode": root_and_floor.source,
            "executionMode": "python",
            "outputTypes": ["double", "double"],
            "transformationFunctionArgumentNames": ["amount", "weight"],
            "transformationFeatures": ["price", "mass"],
            "droppedArgumentNames": ["amount"],
            "statisticsArgumentNames": [],
            "outputColumnNames": ["price_root", "mass_floor"],
            "transformationContext": {},
        }
        assert root_and_floor.to_dict()["outputColumnNames"] is None

    def test_it_is_read_back_as_it_was(self):
        bound = root_and_floor("price", "mass").alias("price_root", "mass_floor")
        loaded = Udf.from_dict(bound.to_dict())

        assert loaded.to_dict() == bound.to_dict()
        assert (loaded.name, loaded.mode) == ("root_and_floor", "python")
        assert loaded.arguments == ("amount", "weight")
        assert loaded.features == ("price", "mass")
        assert loaded.dropped == ("price",)
        assert loaded.return_types == ("double", "double")
        assert loaded.output_names == ("price_root", "mass_floor")
        assert loaded.function is not bound.function
        assert loaded.execute(16.0, 2.5) == bound.execute(16.0, 2.5) == (4.0, 2.0)

    def test_statistics_are_read_back_without_the_default(self):
        loaded = Udf.from_dict(scaled("price").to_dict())

        assert loaded.statistics_arguments == ("amount",)
        assert loaded.statistics_features == ("price",)
        assert loaded.executor({"amount": {"mean": 3.0, "std_dev": 2.0}}).execute(5.0) == 1.0

    def test_an_arrow_function_has_its_imports(self):
        loaded = Udf.from_dict(log_amount.to_dict())

        assert loaded.execute(pa.array([1.0])).to_pylist() == [0.0]
        assert loaded.function.__globals__ is not log_amount.function.__globals__
        assert loaded.function.__globals__["pc"] is pc

    def test_annotations_and_defaults_of_the_stored_source_are_not_evaluated(self):
        stored = {
            "name": "plus_one",
            "sourceCode": (
                "@decorated(with_something=unknown)\n"
                "def plus_one(value: no.Such = nothing, statistics=missing('value')) -> no.Type:\n"
                "    return value + 1\n"
            ),
            "executionMode": "python",
            "outputTypes": ["bigint"],
            "transformationFunctionArgumentNames": ["value"],
            "transformationFeatures": ["amount"],
            "droppedArgumentNames": ["value"],
            "statisticsArgumentNames": ["value"],
            "outputColumnNames": None,
        }
        loaded = Udf.from_dict(stored)

        assert loaded.execute(1) == 2
        assert loaded.dropped == loaded.statistics_features == ("amount",)
        assert loaded.output_names is None
        assert loaded.source == stored["sourceCode"]

    def test_the_imports_of_the_stored_source_are_executed(self):
        stored = Udf.from_dict(log_amount.to_dict()).to_dict()
        stored["sourceCode"] = "import a_module_that_is_not_there\n" + stored["sourceCode"]

        with pytest.raises(ModuleNotFoundError, match="a_module_that_is_not_there"):
            Udf.from_dict(stored)

    @pytest.mark.parametrize(
        "more",
        [
            "raise RuntimeError('executed')\n",
            "LIMIT = 3\n",
            "print('executed')\n",
            "def helper(amount):\n    return amount\n",
            "def log_amount(amount):\n    return amount\n",
            "class Scale:\n    factor = 2\n",
        ],
    )
    def test_a_stored_source_holds_imports_and_one_definition_only(self, more):
        stored = log_amount.to_dict()

        for source in (more + stored["sourceCode"], stored["sourceCode"] + more):
            with pytest.raises(TransformationError, match="only import statements and"):
                Udf.from_dict({**stored, "sourceCode": source})

    @pytest.mark.parametrize(
        ("change", "message"),
        [
            ({"sourceCode": "def other(amount):\n    return 1\n"}, "does not define it"),
            ({"sourceCode": "def log_amount(amount:\n"}, "does not parse"),
            ({"transformationFunctionArgumentNames": ["value"]}, "has the parameters"),
            ({"executionMode": "spark"}, "which this version of hops does not have"),
            ({"outputTypes": ["decimal(10,2)"]}, "is not supported"),
            ({"droppedArgumentNames": ["value"]}, "cannot drop"),
            ({"statisticsArgumentNames": ["value"]}, "statistics of"),
            ({"transformationFeatures": ["a", "b"]}, "features that are not its parameters"),
            ({"outputColumnNames": ["a", "b"]}, "has 1 outputs"),
        ],
    )
    def test_a_document_that_does_not_describe_its_function(self, change, message):
        with pytest.raises(TransformationError, match=message):
            Udf.from_dict({**log_amount.to_dict(), **change})

    def test_a_mode_is_read_in_any_case_and_default_when_absent(self):
        stored = log_amount.to_dict()

        assert Udf.from_dict({**stored, "executionMode": "ARROW"}).mode == "arrow"
        del stored["executionMode"]
        assert Udf.from_dict(stored).mode == "default"
