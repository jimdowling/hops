# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""Transformation functions as they are written: `udf`, and the object it
makes of a function.

Ported from hopsworks-api (hsfs/hopsworks_udf.py and
hsfs/transformation_statistics.py, commit 4567ae8fab) without its engines. A
function defined in the running program is called as it is. Only a function
read back from a saved feature view is built from its source text.
"""

from __future__ import annotations

import ast
import builtins
import copy
import importlib.util
import inspect
import linecache
import symtable
import sys
import textwrap
from collections.abc import Callable, Mapping, Sequence
from datetime import date, datetime
from types import ModuleType
from typing import Any

from hops.errors import TransformationError

__all__ = [
    "FeatureStatistics",
    "TransformationError",
    "TransformationStatistics",
    "Udf",
    "udf",
]

MODES = ("default", "python", "pandas", "arrow")
STATISTICS = "statistics"
CONTEXT = "context"
# FEATURES.MAX_LENGTH_NAME of Hopsworks.
MAX_NAME_LENGTH = 63

# HopsworksUdf.PYTHON_SPARK_TYPE_MAPPING without datetime.time, which it stores
# as a timestamp.
RETURN_TYPES: dict[type, str] = {
    str: "string",
    int: "bigint",
    float: "double",
    bool: "boolean",
    datetime: "timestamp",
    date: "date",
}

# What `FeatureView.fit_statistics` computes. A statistic of these that a
# feature does not have reads as None.
COMPUTED_STATISTICS = (
    "count",
    "num_null_values",
    "num_non_null_values",
    "completeness",
    "min",
    "max",
    "sum",
    "mean",
    "std_dev",
    "percentiles",
    "exact_num_distinct_values",
    "unique_values",
    "histogram",
)


class FeatureStatistics:
    """The statistics of one feature, read as attributes: `mean`, `std_dev`,
    `min`, `max`, `sum`, `count` (the values that are not missing),
    `num_null_values`, `num_non_null_values`, `completeness`, `percentiles`
    (99 values, the first percentile at index 0), `exact_num_distinct_values`,
    `unique_values` and `histogram`.

    One that was not computed for the feature is None. Statistics set from a
    dict can carry other names, which read the same way; a name that was
    neither computed nor set raises AttributeError.
    """

    def __init__(self, feature_name: str, values: Mapping[str, Any] | None = None):
        self._feature_name = feature_name
        self._values = dict(values or {})

    @property
    def feature_name(self) -> str:
        return self._feature_name

    def __getattr__(self, name: str) -> Any:
        # Reached only for a name that is no attribute, also while an object is
        # being copied and has no `_values` yet.
        values = self.__dict__.get("_values", {})
        if name in values:
            return values[name]
        if name in COMPUTED_STATISTICS:
            return None
        raise AttributeError(
            f"feature {self.__dict__.get('_feature_name')!r} has no statistic {name!r}: computed "
            f"are {', '.join(COMPUTED_STATISTICS)}, and others can be set with "
            "FeatureView.statistics"
        )

    def to_dict(self) -> dict[str, Any]:
        return dict(self._values)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, FeatureStatistics):
            return NotImplemented
        return (self._feature_name, self._values) == (other._feature_name, other._values)

    def __repr__(self) -> str:
        return f"FeatureStatistics({self._feature_name!r}, {self._values!r})"


class TransformationStatistics:
    """As the default of a function's `statistics` parameter, names the
    arguments whose statistics the function reads. When the function runs, its
    `statistics` holds a `FeatureStatistics` under each of these names, for the
    feature the argument is bound to.

        @udf(float)
        def scaled(amount, statistics=TransformationStatistics("amount")):
            return (amount - statistics.amount.mean) / statistics.amount.std_dev
    """

    def __init__(self, *features: str):
        self._features = tuple(features)
        for feature in features:
            self.__dict__[feature] = FeatureStatistics(feature)

    @property
    def features(self) -> tuple[str, ...]:
        return self._features

    def set_statistics(
        self, feature_name: str, statistics: Mapping[str, Any] | FeatureStatistics
    ) -> None:
        if not isinstance(statistics, FeatureStatistics):
            statistics = FeatureStatistics(feature_name, statistics)
        self.__dict__[feature_name] = statistics

    def __repr__(self) -> str:
        return ",\n ".join(repr(self.__dict__[feature]) for feature in self._features)


def udf(
    return_type: type | str | Sequence[type | str],
    drop: str | Sequence[str] | None = None,
    mode: str = "default",
) -> Callable[[Callable[..., Any]], Udf]:
    """Makes a transformation function of the function it decorates.

    Every parameter of the function names the feature it takes, except
    `statistics` and `context`. `return_type` is the type of the result, one of
    str, int, float, bool, `datetime` and `date`, or a list of them for a
    function with several outputs. `drop` names the parameters whose features
    are removed from the data once all functions of a feature view have run.

    `mode` says what the function is given and returns:

    - `"python"`: the values of one row; a value, or a tuple for several
      outputs. A missing value is None.
    - `"pandas"`: a pandas Series per parameter; a Series, or for several
      outputs a DataFrame or a tuple of Series. Integers and booleans with a
      missing value among them come in a nullable dtype (`Int64`, `boolean`).
    - `"arrow"`: a `pyarrow.Array` per parameter; an array, or for several
      outputs a tuple of arrays or a `pyarrow.StructArray`. A missing value is
      null and never NaN.
    - `"default"`: as `"python"` when feature vectors are read online and as
      `"pandas"` for batch and training data, so the function has to work with
      both.

    A function in pandas or arrow mode is given a batch of rows, and the batch
    differs between reads: the result for a row must depend on that row only.
    A timestamp is given and returned in UTC without a time zone. A result is
    cast to its declared type, and one that does not fit, as 1.5 does not fit
    an int, raises `TransformationError`.

        @hops.udf(float, drop=["amount"], mode="arrow")
        def log_amount(amount):
            return pc.ln(amount)

    The decorated name is a `Udf`: `log_amount("price")` binds it to another
    feature and `.alias("price_log")` names its output.
    """
    if mode not in MODES:
        raise TransformationError(f"the mode of a udf is one of {', '.join(MODES)}, not {mode!r}")
    if inspect.isfunction(return_type):
        raise TransformationError(
            f"udf takes the return type: write @udf(float) above {return_type.__name__}"
        )

    def decorate(function: Callable[..., Any]) -> Udf:
        return Udf(function, return_type, drop=drop, mode=mode)

    return decorate


class Udf:
    """A transformation function: the function with its output types, its
    mode, the features its parameters are bound to, the features it drops and
    the names of its outputs. Made by `udf`.
    """

    def __init__(
        self,
        function: Callable[..., Any],
        return_types: type | str | Sequence[type | str],
        *,
        drop: str | Sequence[str] | None = None,
        mode: str = "default",
    ):
        if mode not in MODES:
            raise TransformationError(
                f"the mode of a udf is one of {', '.join(MODES)}, not {mode!r}"
            )
        if not inspect.isfunction(function) or not function.__name__.isidentifier():
            raise TransformationError("udf decorates a function defined with def")
        if inspect.iscoroutinefunction(function):
            raise TransformationError(f"{function.__name__} is a coroutine function")
        self._function = function
        self._name = function.__name__
        self._mode = mode
        self._return_types = _feature_types(return_types)
        self._arguments, self._statistics_arguments, self._reserved = _arguments(function)
        self._features = self._arguments
        self._dropped_arguments = _dropped(drop, self._arguments, self._name)
        self._output_names: tuple[str, ...] | None = None
        self._context: dict[str, Any] = {}
        # Read now: the file can change before the function is saved.
        self._written = _written(function)
        self._source: str | None = None

    @property
    def name(self) -> str:
        """The name of the function."""
        return self._name

    @property
    def function(self) -> Callable[..., Any]:
        """The function as it was written."""
        return self._function

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def return_types(self) -> tuple[str, ...]:
        """The type of each output, as a feature type: `string`, `bigint`,
        `double`, `boolean`, `timestamp` or `date`."""
        return self._return_types

    @property
    def arguments(self) -> tuple[str, ...]:
        """The parameters of the function that take a feature, in order."""
        return self._arguments

    @property
    def features(self) -> tuple[str, ...]:
        """The feature each of `arguments` is bound to."""
        return self._features

    @property
    def dropped(self) -> tuple[str, ...]:
        """The features that are removed once every function has run."""
        return tuple(
            self._features[self._arguments.index(argument)] for argument in self._dropped_arguments
        )

    @property
    def statistics_arguments(self) -> tuple[str, ...]:
        """The parameters whose statistics the function reads."""
        return self._statistics_arguments

    @property
    def statistics_features(self) -> tuple[str, ...]:
        """The features that `statistics_arguments` are bound to."""
        return tuple(
            self._features[self._arguments.index(argument)]
            for argument in self._statistics_arguments
        )

    @property
    def output_names(self) -> tuple[str, ...] | None:
        """The names given with `alias`, None when the feature view names the
        outputs."""
        return self._output_names

    @property
    def transformation_context(self) -> dict[str, Any]:
        """The values the function gets as `context` when a read passes no
        `transformation_context`; one that does replaces them all. Set it on a
        bound function before the feature view is made. It is saved with the
        view, so it holds values that have a JSON form."""
        return dict(self._context)

    @transformation_context.setter
    def transformation_context(self, context: Mapping[str, Any]) -> None:
        if not isinstance(context, Mapping):
            raise TransformationError("the transformation context has to be a dict")
        self._context = dict(context)

    # The names HopsworksUdf has for what the properties above give.

    @property
    def function_name(self) -> str:
        return self._name

    @property
    def execution_mode(self) -> str:
        return self._mode

    @property
    def transformation_features(self) -> list[str]:
        return list(self._features)

    @property
    def dropped_features(self) -> list[str]:
        return list(self.dropped)

    @property
    def output_column_names(self) -> list[str]:
        return list(self._output_names or ())

    @property
    def statistics_required(self) -> bool:
        return bool(self._statistics_arguments)

    def resolved_mode(self, online: bool) -> str:
        """The mode the function runs in: `default` is `python` online and
        `pandas` otherwise."""
        if self._mode == "default":
            return "python" if online else "pandas"
        return self._mode

    def __call__(self, *features: str) -> Udf:
        """A copy of the function bound to other features, one per parameter
        in order. The features to drop follow their parameters."""
        if len(features) != len(self._arguments):
            raise TransformationError(
                f"{self._name} takes {len(self._arguments)} features, for its parameters "
                f"{', '.join(self._arguments)}; {len(features)} were given"
            )
        for feature in features:
            if not isinstance(feature, str):
                raise TransformationError(
                    f"{self._name} is bound to features by name; {feature!r} is not a name"
                )
        bound = copy.copy(self)
        bound._features = tuple(features)
        return bound

    def alias(self, *names: str) -> Udf:
        """Names the outputs, one name per output, given one by one or as a
        list. Changes this object and returns it."""
        if len(names) == 1 and isinstance(names[0], (list, tuple)):
            names = tuple(names[0])
        if any(not isinstance(name, str) for name in names):
            raise TransformationError(f"the output names of {self!r} have to be strings")
        if any(len(name) > MAX_NAME_LENGTH or not name for name in names):
            raise TransformationError(
                f"an output name of {self!r} is empty or longer than {MAX_NAME_LENGTH} characters"
            )
        if len(set(names)) != len(names):
            raise TransformationError(f"the output names of {self!r} are not distinct")
        if len(names) != len(self._return_types):
            raise TransformationError(
                f"{self!r} has {len(self._return_types)} outputs and was given "
                f"{len(names)} output names"
            )
        self._output_names = tuple(names)
        return self

    def executor(
        self,
        statistics: Mapping[str, Mapping[str, Any]] | TransformationStatistics | None = None,
        context: Mapping[str, Any] | None = None,
        online: bool = False,
    ) -> UdfExecutor:
        """The function with statistics and a context, for testing it:

            scaled.executor(statistics={"amount": {"mean": 3.0}}).execute(series)

        `statistics` gives the statistics of a parameter by its name. `online`
        says which of its two forms a function in default mode is tested in;
        the function is called with the arguments of `execute` as they are.
        """
        given = TransformationStatistics(*self._statistics_arguments)
        if isinstance(statistics, TransformationStatistics):
            given = statistics
        else:
            for argument, values in (statistics or {}).items():
                given.set_statistics(argument, values)
        return UdfExecutor(self, given, dict(context or self._context), online)

    def execute(self, *arguments: Any) -> Any:
        """Calls the function as it was written, for testing it: `arguments`
        are passed on as they are, one per parameter. `executor` gives it
        statistics and a context."""
        return self.executor().execute(*arguments)

    def _invoke(self, arguments: Sequence[Any], statistics: Any, context: Any) -> Any:
        # By name: a reserved parameter can stand anywhere among the others.
        named = dict(zip(self._arguments, arguments))
        if STATISTICS in self._reserved:
            named[STATISTICS] = statistics
        if CONTEXT in self._reserved:
            named[CONTEXT] = context
        return self._function(**named)

    @property
    def source(self) -> str:
        """The text a saved feature view keeps of the function: the import
        statements of its module that it uses, and its definition without
        decorators.

        Raises `TransformationError` for a function that cannot be rebuilt
        from that text in another program: one without source, as a function
        made with exec, one that reads variables of an enclosing function, and
        one that uses a name of its module that is not imported there.
        """
        # Not kept: the names the function reads can be bound to something else later.
        if self._source is None:
            return _extract_source(self._function, self._written)
        return self._source

    def to_dict(self) -> dict[str, Any]:
        """The function as a JSON document that `from_dict` reads back. The
        keys are those of HopsworksUdf.to_dict where they mean the same."""
        return {
            "name": self._name,
            "sourceCode": self.source,
            "executionMode": self._mode,
            "outputTypes": list(self._return_types),
            "transformationFunctionArgumentNames": list(self._arguments),
            "transformationFeatures": list(self._features),
            "droppedArgumentNames": list(self._dropped_arguments),
            "statisticsArgumentNames": list(self._statistics_arguments),
            "outputColumnNames": None if self._output_names is None else list(self._output_names),
            "transformationContext": self._context,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> Udf:
        """The function of a document of `to_dict`.

        This executes `sourceCode`: its import statements, with what the
        imported modules do when they load, and the definition of the
        function. Source that holds anything else is refused. A document is
        to be trusted like code.
        """
        name = value["name"]
        function = _load_function(value["sourceCode"], name)
        arguments, _, reserved = _arguments(function, stored=True)
        stored = tuple(value["transformationFunctionArgumentNames"])
        if arguments != stored:
            raise TransformationError(
                f"the stored source of {name} has the parameters {list(arguments)} and its "
                f"stored description {list(stored)}"
            )
        loaded = cls.__new__(cls)
        loaded._function = function
        loaded._name = name
        loaded._mode = value.get("executionMode", "default").lower()
        if loaded._mode not in MODES:
            raise TransformationError(
                f"{name} was stored with the mode {value.get('executionMode')!r}, which this "
                "version of hops does not have"
            )
        loaded._return_types = _feature_types(list(value["outputTypes"]))
        loaded._arguments = arguments
        loaded._reserved = reserved
        loaded._features = tuple(value.get("transformationFeatures") or arguments)
        loaded._statistics_arguments = tuple(value.get("statisticsArgumentNames") or ())
        loaded._dropped_arguments = _dropped(
            list(value.get("droppedArgumentNames") or ()), arguments, name
        )
        loaded._output_names = None
        loaded._context = dict(value.get("transformationContext") or {})
        loaded._written = None
        loaded._source = value["sourceCode"]
        if len(loaded._features) != len(arguments):
            raise TransformationError(f"{name} is stored with features that are not its parameters")
        unknown = [given for given in loaded._statistics_arguments if given not in arguments]
        if unknown:
            raise TransformationError(f"{name} is stored with statistics of {unknown}")
        if value.get("outputColumnNames"):
            loaded.alias(*value["outputColumnNames"])
        return loaded

    def __repr__(self) -> str:
        return f"{self._name}({', '.join(self._features)})"


class UdfExecutor:
    """A `Udf` with the statistics and the context it is called with. Made by
    `Udf.executor`."""

    def __init__(
        self,
        udf: Udf,
        statistics: TransformationStatistics,
        context: Mapping[str, Any],
        online: bool,
    ):
        self._udf = udf
        self._statistics = statistics
        self._context = context
        self.mode = udf.resolved_mode(online)

    def execute(self, *arguments: Any) -> Any:
        udf = self._udf
        if len(arguments) != len(udf.arguments):
            raise TransformationError(
                f"{udf.name} takes {len(udf.arguments)} arguments; {len(arguments)} were given"
            )
        return udf._invoke(arguments, self._statistics, self._context)


def _feature_types(return_types: Any) -> tuple[str, ...]:
    """Ported from HopsworksUdf._validate_and_convert_output_types."""
    given = list(return_types) if isinstance(return_types, (list, tuple)) else [return_types]
    if not given:
        raise TransformationError("a udf has at least one output type")
    names = set(RETURN_TYPES.values())
    types = []
    for kind in given:
        if isinstance(kind, str) and kind in names:
            types.append(kind)
        elif isinstance(kind, type) and kind in RETURN_TYPES:
            types.append(RETURN_TYPES[kind])
        else:
            raise TransformationError(
                f"output type {kind!r} is not supported: an output is a str, int, float, bool, "
                "datetime or date"
            )
    return tuple(types)


def _arguments(
    function: Callable[..., Any], stored: bool = False
) -> tuple[tuple[str, ...], tuple[str, ...], frozenset[str]]:
    """The parameters that take a feature, those of them the function reads
    statistics of, and the reserved parameters it has. A function built from
    stored source has no defaults, so its statistics are not read from it.

    Ported from HopsworksUdf._extract_function_arguments.
    """
    name = function.__name__
    arguments: list[str] = []
    statistics: tuple[str, ...] = ()
    reserved: set[str] = set()
    for parameter in inspect.signature(function).parameters.values():
        if parameter.kind is not inspect.Parameter.POSITIONAL_OR_KEYWORD:
            raise TransformationError(
                f"parameter {parameter.name} of {name} is not an ordinary parameter: a "
                "transformation function takes one named parameter per feature"
            )
        if parameter.name == STATISTICS:
            reserved.add(STATISTICS)
            if stored:
                continue
            if not isinstance(parameter.default, TransformationStatistics):
                raise TransformationError(
                    f"the parameter statistics of {name} needs a default that names the "
                    'arguments it has statistics of: statistics=TransformationStatistics("amount")'
                )
            statistics = parameter.default.features
        elif parameter.name == CONTEXT:
            reserved.add(CONTEXT)
        else:
            arguments.append(parameter.name)
    if not arguments:
        raise TransformationError(
            f"{name} has no parameter that takes a feature: a transformation function has at "
            "least one"
        )
    missing = [feature for feature in statistics if feature not in arguments]
    if missing:
        raise TransformationError(
            f"{name} asks for statistics of {missing}, which are not parameters of it"
        )
    return tuple(arguments), statistics, frozenset(reserved)


def _dropped(
    drop: str | Sequence[str] | None, arguments: Sequence[str], name: str
) -> tuple[str, ...]:
    """Ported from HopsworksUdf._validate_and_convert_drop_features."""
    if not drop:
        return ()
    dropped = (drop,) if isinstance(drop, str) else tuple(drop)
    unknown = [argument for argument in dropped if argument not in arguments]
    if unknown:
        raise TransformationError(
            f"{name} cannot drop {unknown}: they are not parameters of it, which are "
            f"{list(arguments)}"
        )
    return dropped


def _written(function: Callable[..., Any]) -> str | None:
    """The text the function was defined with, decorators included, without
    the indentation of what it is defined in. None when there is none, as for
    a function made with exec."""
    try:
        return textwrap.dedent(inspect.getsource(function))
    except (OSError, TypeError):
        return None


def _extract_source(function: Callable[..., Any], written: str | None) -> str:
    name = function.__name__
    block = None if written is None else _definition(written, name)
    if block is None:
        raise TransformationError(
            f"the source of {name} is not at hand, so it cannot be saved: define it in a file "
            "or a notebook cell"
        )
    if function.__closure__:
        raise TransformationError(
            f"{name} reads the variables {list(function.__code__.co_freevars)} of the function "
            "it is defined in, which a saved feature view does not carry"
        )
    imports = _imports(function, block)
    return "\n".join([*imports, "", "", block]) if imports else block


def _definition(written: str, name: str) -> str | None:
    """The definition of the function `name` in the text it was written with,
    without its decorators. None when the text is not that of one function,
    which `inspect.getsource` does not promise."""
    try:
        tree = ast.parse(written)
    except SyntaxError:
        return None
    lines = written.splitlines(keepends=True)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name and node.end_lineno:
            return "".join(lines[node.lineno - 1 : node.end_lineno]).rstrip() + "\n"
    return None


def _global_names(block: str, name: str) -> set[str]:
    """The names the function `name` of `block` reads from outside itself:
    those of its module and builtins. Names in defaults and annotations belong
    to the module's scope and are not among them."""

    def read(table: symtable.SymbolTable) -> set[str]:
        names = {
            symbol.get_name()
            for symbol in table.get_symbols()
            if symbol.is_global() and symbol.is_referenced()
        }
        for child in table.get_children():
            names |= read(child)
        return names

    top = symtable.symtable(block, "<udf>", "exec")
    return set().union(*(read(child) for child in top.get_children() if child.get_name() == name))


def _imports(function: Callable[..., Any], block: str) -> list[str]:
    """The import statements that give the function of `block` the names it
    reads from its module: the module's own top-level imports, as Hopsworks
    stores them, and for a name that is imported elsewhere, as in another
    notebook cell, one written from the object the name holds."""
    name = function.__name__
    module_globals = function.__globals__
    written = _module_imports(function)
    lines: list[str] = []
    unknown: list[str] = []
    for used in sorted(_global_names(block, name)):
        statements, imported = written.get(used, ((), _ABSENT))
        held = module_globals.get(used, _ABSENT)
        # A name can be bound again after its import: the statements are kept
        # only while they give what the name holds.
        if held is not _ABSENT and imported is held:
            lines.extend(line for line in statements if line not in lines)
        elif held is not _ABSENT:
            line = _import_of(used, held, function.__module__)
            if line is None:
                unknown.append(used)
            else:
                lines.append(line)
        elif not hasattr(builtins, used):
            unknown.append(used)
    if unknown:
        raise TransformationError(
            f"{name} uses {unknown} of the module it is defined in, which a saved feature view "
            "does not carry: import or define them inside the function"
        )
    return lines


_ABSENT = object()


def _module_imports(function: Callable[..., Any]) -> dict[str, tuple[list[str], Any]]:
    """The top-level import statements of the function's module, by the name
    each binds, with relative imports written out, and what the last of them
    binds the name to: `_ABSENT` when that module is not imported."""
    try:
        file = inspect.getsourcefile(function)
        tree = ast.parse("".join(linecache.getlines(file))) if file else None
    except (OSError, TypeError, SyntaxError, ValueError):
        tree = None
    if tree is None:
        return {}
    package = function.__globals__.get("__package__") or ""
    written: dict[str, tuple[list[str], Any]] = {}
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    bound, line = alias.name, f"import {alias.name} as {alias.asname}"
                else:
                    bound, line = alias.name.split(".")[0], f"import {alias.name}"
                # `import a.b` binds `a`, and so can several statements.
                lines = written.get(alias.asname or bound, ([], None))[0]
                written[alias.asname or bound] = ([*lines, line], sys.modules.get(bound, _ABSENT))
        elif isinstance(node, ast.ImportFrom) and node.module != "__future__":
            module = "." * node.level + (node.module or "")
            if node.level:
                try:
                    module = importlib.util.resolve_name(module, package)
                except ImportError:
                    continue
            for alias in node.names:
                if alias.name == "*":
                    continue
                line = f"from {module} import {alias.name}"
                # A submodule is imported from its package by name as well.
                submodule = sys.modules.get(f"{module}.{alias.name}", _ABSENT)
                written[alias.asname or alias.name] = (
                    [f"{line} as {alias.asname}" if alias.asname else line],
                    getattr(sys.modules.get(module), alias.name, submodule),
                )
    return written


def _import_of(name: str, value: Any, defined_in: str) -> str | None:
    """An import statement that binds `name` to `value`, None when the value
    is not something another module than `defined_in` holds under a name."""
    if isinstance(value, ModuleType):
        module = value.__name__
        return f"import {module}" if module == name else f"import {module} as {name}"
    module = getattr(value, "__module__", None)
    own_name = getattr(value, "__name__", None)
    if not isinstance(module, str) or not isinstance(own_name, str) or module == defined_in:
        return None
    if getattr(sys.modules.get(module), own_name, None) is not value:
        return None
    line = f"from {module} import {own_name}"
    return line if own_name == name else f"{line} as {name}"


def _load_function(source: str, name: str) -> Callable[..., Any]:
    """Executes `source` in a namespace of its own and returns the function
    `name` it defines, without the decorators, annotations and defaults it was
    written with: they can name things the source does not carry, and the
    reserved parameters are passed on every call.

    The source is what `Udf.source` writes: import statements and the one
    definition. Anything else in it is refused before any of it runs.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError as error:
        raise TransformationError(f"the stored source of {name} does not parse: {error}") from error
    definitions = [
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name
    ]
    if not definitions:
        raise TransformationError(f"the stored source of {name} does not define it")
    node = definitions[0]
    other = [
        each
        for each in tree.body
        if each is not node and not isinstance(each, (ast.Import, ast.ImportFrom))
    ]
    if other:
        raise TransformationError(
            f"the stored source of {name} holds only import statements and the definition of "
            f"{name} when hops writes it; line {other[0].lineno} is something else"
        )
    node.decorator_list = []
    node.returns = None
    node.args.defaults = []
    node.args.kw_defaults = [None] * len(node.args.kwonlyargs)
    for argument in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
        argument.annotation = None
    namespace: dict[str, Any] = {"__name__": f"hops_udf_{name}", "__builtins__": builtins}
    # A saved feature view carries its functions as code, and this is where
    # that code runs: `FeatureView.from_dict` says so to its callers.
    exec(compile(tree, f"<hops udf {name}>", "exec"), namespace)  # noqa: S102
    return namespace[name]
