# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""The transformation functions of a feature view: which of them run, in
which order, on which values, and what the data holds afterwards.

There are two kinds, as in Hopsworks. On-demand functions compute features
when the data is read, online also from the parameters of the request.
Model-dependent functions transform the features for one model and can read
statistics of the training data. On-demand functions run first.

One engine applies them to feature vectors read online, as rows, and to batch
and training data, as an Arrow table. In both, an input is brought to the
type its feature declares before a function sees it, and an output to the
type the function declares, so that the two give the same values.

Ported from hopsworks-api, commit 4567ae8fab: hsfs/transformation_function.py
(output names), hsfs/core/transformation_execution_dag.py (order),
hsfs/core/transformation_function_engine.py (layout, the two drivers, the
stages of statistics) and hsfs/core/arrow_udf.py (conversions).
"""

from __future__ import annotations

import copy
import logging
import warnings
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from graphlib import CycleError, TopologicalSorter
from operator import itemgetter
from typing import TYPE_CHECKING, Any

import pyarrow as pa
import pyarrow.compute as pc

from hops.sql.literals import decimal_precision_scale
from hops.udf import (
    MAX_NAME_LENGTH,
    FeatureStatistics,
    TransformationError,
    TransformationStatistics,
    Udf,
)

if TYPE_CHECKING:
    from hops.registry import Registry

__all__ = [
    "MAX_DISTINCT_VALUES",
    "MODEL_DEPENDENT",
    "ON_DEMAND",
    "FeatureStatistics",
    "TransformationError",
    "TransformationFunction",
    "TransformationGraph",
    "TransformationStatistics",
    "Transformations",
    "TransformedFeature",
    "compute_statistics",
    "default_output_names",
]

# The function whose number of outputs is the number of distinct values its
# feature has in the training data. Hopsworks tells it by its name too.
ONE_HOT_ENCODER = "one_hot_encoder"
LABEL_ENCODER = "label_encoder"

_logger = logging.getLogger(__name__)

MODEL_DEPENDENT = "model_dependent"
ON_DEMAND = "on_demand"

# The most distinct values of a feature that its statistics list. An encoder
# needs every value; a feature with more of them is not one to encode, and its
# statistics then give the number only.
MAX_DISTINCT_VALUES = 1000


@dataclass(frozen=True)
class TransformedFeature:
    """A column of the data after transformation. `type` is a Hopsworks
    feature type, None for a request parameter passed through."""

    name: str
    type: str | None


@dataclass(eq=False)
class TransformationFunction:
    """A `Udf` in a feature view: the function, its kind, `MODEL_DEPENDENT` or
    `ON_DEMAND`, and the names of its outputs there."""

    udf: Udf
    kind: str = MODEL_DEPENDENT
    output_names: tuple[str, ...] = ()
    # Of a function that is kept in a registry, or that comes with the library.
    version: int | None = None
    registry: Registry | None = None
    # Of an encoder with its outputs, the function before it had them.
    unfitted: Udf | None = None

    @property
    def name(self) -> str:
        return self.udf.name

    def __call__(self, *features: str) -> TransformationFunction:
        """A copy bound to other features: see `Udf.__call__`."""
        return replace(self, udf=self.udf(*features), unfitted=None)

    def alias(self, *names: str) -> TransformationFunction:
        """Names the outputs: see `Udf.alias`."""
        self.udf.alias(*names)
        return self

    @property
    def transformation_context(self) -> dict[str, Any]:
        return self.udf.transformation_context

    @transformation_context.setter
    def transformation_context(self, context: Mapping[str, Any]) -> None:
        self.udf.transformation_context = context

    def executor(
        self, statistics: Any = None, context: Mapping[str, Any] | None = None, online: bool = False
    ) -> Any:
        """See `Udf.executor`."""
        return self.udf.executor(statistics, context, online)

    def execute(self, *args: Any) -> Any:
        """See `Udf.execute`."""
        return self.udf.execute(*args)

    def save(self) -> None:
        """Keeps the function in the registry of the connection it was made
        with, and gives it its version."""
        if self.registry is None:
            raise TransformationError(
                "the function has no registry to be saved in: make it with "
                "create_transformation_function of a connection that has one"
            )
        from hops.connection import _builtin_functions

        # Version 1 of a built-in name comes with the library.
        first = 2 if self.name in _builtin_functions() else 1
        self.version = self.registry.add_function(
            self.name, self.version, self.udf.to_dict(), first
        )

    def delete(self) -> None:
        """Removes the function from the registry. Feature views that use it
        keep their own copy of it."""
        if self.registry is None or self.version is None:
            raise TransformationError(f"{self!r} is not a saved transformation function")
        self.registry.delete_function(self.name, self.version)

    # The names of Hopsworks for the above.

    @property
    def hopsworks_udf(self) -> Udf:
        return self.udf

    @property
    def transformation_type(self) -> str:
        return self.kind

    @property
    def output_column_names(self) -> list[str]:
        return list(self.output_names)

    @property
    def needs_categories(self) -> bool:
        """Whether the outputs are not known, because they are one for each
        distinct value of the training data and no statistics are there."""
        return self.udf.name == ONE_HOT_ENCODER and not self.output_names

    def to_dict(self) -> dict[str, Any]:
        """As `Udf.to_dict`, with the output names the view gave, or for an
        encoder those of before it was fitted."""
        if self.udf.name == ONE_HOT_ENCODER:
            return (self.unfitted or self.udf).to_dict()
        return {**self.udf.to_dict(), "outputColumnNames": list(self.output_names)}

    def __repr__(self) -> str:
        kind = "on-demand" if self.kind == ON_DEMAND else "model-dependent"
        return f"{kind} {self.udf!r} -> {', '.join(self.output_names)}"


def default_output_names(udf: Udf, kind: str) -> tuple[str, ...]:
    """The names of the outputs of a function that was given none with `alias`.

    A function with one output that has the name of one of its inputs, and
    does not drop that input, replaces it. Otherwise a model-dependent
    function `f` of the features `a` and `b` gives `f_a_b_`, or `f_a_b_0`,
    `f_a_b_1` for several outputs, and an on-demand function `f` gives `f`, or
    `f_0`, `f_1`. A name longer than 63 characters is cut, with a warning.

    Ported from TransformationFunction._get_output_column_names.
    """
    count = len(udf.return_types)
    if count == 1 and udf.name in udf.features and udf.name not in udf.dropped:
        return (udf.name,)
    if kind == MODEL_DEPENDENT:
        base = f"{udf.name}_{'_'.join(udf.features)}_"
    else:
        base = udf.name if count == 1 else f"{udf.name}_"
    names = [f"{base}{index}" for index in range(count)] if count > 1 else [base]
    if any(len(name) > MAX_NAME_LENGTH for name in names):
        _logger.warning(
            "The default output names of the transformation function %r are longer than %d "
            "characters and were cut. Name the outputs with alias().",
            udf,
            MAX_NAME_LENGTH,
        )
        if count > 1:
            names = [
                f"{name[: MAX_NAME_LENGTH - (count + 1)]}_{index}"
                if len(name) > MAX_NAME_LENGTH
                else name
                for index, name in enumerate(names)
            ]
        else:
            names = [names[0][:MAX_NAME_LENGTH]]
    return tuple(names)


class TransformationGraph:
    """Functions in the order they run: a function that reads an output of
    another runs after it. The dependencies are read from the names.

    `columns` are the names the data holds before the functions run; a name
    that is one of them and also the output of another function is warned
    about, since the function that reads it gets the output.

    Raises `TransformationError` for two functions with the same output and
    for functions that depend on each other in a circle.

    Ported from TransformationExecutionDAG.
    """

    def __init__(
        self, functions: Sequence[TransformationFunction], columns: Collection[str] = ()
    ) -> None:
        self._functions = tuple(functions)
        producers: dict[str, TransformationFunction] = {}
        for function in self._functions:
            for name in function.output_names:
                other = producers.get(name)
                if other is not None and other is not function:
                    raise TransformationError(
                        f"output {name!r} is produced by both {other.name} and {function.name}: "
                        "name one of them with alias()"
                    )
                producers[name] = function
        position = {id(function): index for index, function in enumerate(self._functions)}
        dependencies: dict[int, list[int]] = {}
        for index, function in enumerate(self._functions):
            needed: list[int] = []
            for feature in function.udf.features:
                producer = producers.get(feature)
                # A function that replaces its own input reads the column as it was.
                if producer is None or producer is function:
                    continue
                if feature in columns:
                    warnings.warn(
                        f"{feature!r}, which the transformation function {function.name} reads, "
                        f"is a column of the data and an output of {producer.name}. "
                        f"{function.name} gets the output. If the column was meant, give the "
                        "output another name with alias().",
                        stacklevel=4,
                    )
                if position[id(producer)] not in needed:
                    needed.append(position[id(producer)])
            dependencies[index] = needed
        self._dependencies = {
            function: tuple(self._functions[other] for other in dependencies[index])
            for index, function in enumerate(self._functions)
        }
        try:
            order = list(TopologicalSorter(dependencies).static_order())
        except CycleError as error:
            circle = " -> ".join(self._functions[index].name for index in error.args[1])
            raise TransformationError(
                f"the transformation functions depend on each other in a circle: {circle}. "
                "The order is read from the names of inputs and outputs; give an output another "
                "name with alias() to break it."
            ) from error
        self._nodes = tuple(self._functions[index] for index in order)
        self._producers = producers

    @property
    def functions(self) -> tuple[TransformationFunction, ...]:
        """The functions in the order they were given."""
        return self._functions

    @property
    def nodes(self) -> tuple[TransformationFunction, ...]:
        """The functions in the order they run."""
        return self._nodes

    @property
    def outputs(self) -> tuple[str, ...]:
        """The names of all outputs, in the order the functions run."""
        return tuple(name for function in self._nodes for name in function.output_names)

    def producer(self, name: str) -> TransformationFunction | None:
        return self._producers.get(name)

    def dependencies(self, function: TransformationFunction) -> tuple[TransformationFunction, ...]:
        """The functions whose outputs `function` reads."""
        return self._dependencies[function]

    @property
    def dropped(self) -> frozenset[str]:
        """The names the functions remove from the data. A model-dependent
        function whose output has the name of the input it drops has replaced
        that input, so the name stays.

        Ported from _dropped_feature_names, which also has the rule that such
        an output of an on-demand function goes.
        """
        return frozenset(
            name
            for function in self._nodes
            for name in function.udf.dropped
            if name not in function.output_names or function.kind == ON_DEMAND
        )

    def layout(self, columns: Sequence[str]) -> list[str]:
        """The columns of data that had `columns` once the functions have
        run: the columns no function replaces, then the outputs in the order
        the functions run, without the dropped names.

        Ported from TransformationFunctionEngine._transformed_column_layout.
        """
        outputs = self.outputs
        produced = set(outputs)
        dropped = self.dropped
        kept = [name for name in columns if name not in produced]
        return [name for name in (*kept, *outputs) if name not in dropped]

    def derived_from(self, names: Iterable[str]) -> set[str]:
        """`names` and every output computed from one of them, also through
        other functions. Ported from _names_derived_from."""
        derived = set(names)
        for function in self._nodes:
            if not derived.isdisjoint(function.udf.features):
                derived.update(function.output_names)
        return derived

    def __len__(self) -> int:
        return len(self._nodes)

    # The forms below are ported from TransformationExecutionDAG._visualize.

    def _ends(self) -> tuple[list[str], dict[TransformationFunction, list[str]], list[str]]:
        """The inputs that no function gives, the outputs of each function
        that are kept, and the inputs that are kept."""
        dropped = {name for function in self._nodes for name in function.udf.dropped}
        read = {name for function in self._nodes for name in function.udf.features}
        raw = sorted(read - set(self._producers))
        kept = {
            function: [name for name in function.output_names if name not in dropped]
            for function in self._nodes
        }
        return raw, kept, [name for name in raw if name not in dropped]

    def __str__(self) -> str:
        if not self._nodes:
            return "Transformation Execution DAG (empty)"
        arrow = "       \u2502\n       \u25bc"
        raw, kept, passed = self._ends()
        lines = ["Transformation Execution DAG", "\u2550" * 35, ""]
        if raw:
            lines += [f"Input Features: {', '.join(raw)}", arrow]
        depths: dict[TransformationFunction, int] = {}
        for function in self._nodes:
            before = [depths[each] for each in self._dependencies[function]]
            depths[function] = max(before, default=-1) + 1
        for depth in range(max(depths.values()) + 1):
            if depth:
                lines.append(arrow)
            for function in self._nodes:
                if depths[function] == depth:
                    line = f"  {function.name} (mode: {function.udf.mode})"
                    if function.udf.dropped:
                        line += f"  [drops: {', '.join(function.udf.dropped)}]"
                    lines.append(line)
        outputs = passed + [name for names in kept.values() for name in names]
        if outputs:
            lines += [arrow, f"Output Features: {', '.join(outputs)}"]
        return "\n".join(lines)

    def mermaid(self, orient: str = "LR") -> str:
        """The source of a Mermaid flowchart of the functions."""
        raw, kept, _ = self._ends()
        nodes = {function: f"n{index}" for index, function in enumerate(self._nodes)}
        lines = [f"flowchart {orient}"]
        if raw:
            lines.append('    input(["<b>Input Features</b>"])')
        lines += [f'    {node}("<b>{function.name}</b>")' for function, node in nodes.items()]
        if any(kept.values()):
            lines.append('    output(["<b>Output Features</b>"])')

        def edge(start: str, names: Sequence[str], end: str) -> None:
            if names:
                label = ", ".join(names).replace('"', "&quot;")
                lines.append(f'    {start} -->|"{label}"| {end}')

        for function, node in nodes.items():
            read = function.udf.features
            edge("input", [name for name in read if name in raw], node)
            for other in self._dependencies[function]:
                edge(nodes[other], [name for name in other.output_names if name in read], node)
            edge(node, kept[function], "output")
        return "\n".join(lines)

    def show(self, mode: str = "auto", orient: str = "LR") -> None:
        modes = ("auto", "text", "mermaid")
        if mode not in modes:
            raise ValueError(f"Invalid mode '{mode}'. Must be one of {modes}.")
        notebook = _in_notebook()
        if mode == "text" or (mode == "auto" and not notebook):
            print(self)
            return
        text = f"```mermaid\n{self.mermaid(orient)}\n```"
        if notebook:
            from IPython.display import Markdown, display

            display(Markdown(text))
        else:
            print(text)


def _in_notebook() -> bool:
    try:
        from IPython import get_ipython
    except ImportError:
        return False
    return type(get_ipython()).__name__ in ("ZMQInteractiveShell", "Shell")


class Transformations:
    """The transformation functions of a feature view.

    `features` are the features of the view with their types, in order;
    `labels` and the two kinds of helper columns are the roles the view gives
    some of them. `transformation_functions` are the model-dependent functions
    and `on_demand_functions` the on-demand ones, as `Udf` objects. They are
    copied: a later `alias` on an object that was given changes nothing here.

    An input of a function is the output of a function that runs before it,
    or else a column of the data: a feature of the view, or for an on-demand
    function also a parameter of the request. Helper columns that are in the
    data can be read, and are never part of the result.

    A model-dependent function that reads a label, or something computed from
    one, runs only on data that holds the labels: training data. Its outputs
    are labels there.

    Raises `TransformationError` for a set of functions that cannot work on
    the view.
    """

    def __init__(
        self,
        features: Mapping[str, str | None],
        *,
        labels: Sequence[str] = (),
        inference_helper_columns: Sequence[str] = (),
        training_helper_columns: Sequence[str] = (),
        transformation_functions: Sequence[Udf] = (),
        on_demand_functions: Sequence[Udf] = (),
    ) -> None:
        self._types = dict(features)
        self._labels = tuple(labels)
        self._inference_helpers = frozenset(inference_helper_columns)
        self._training_helpers = frozenset(training_helper_columns)
        self._helpers = self._inference_helpers | self._training_helpers
        # Copies: the functions are bound again when the statistics change, and
        # the caller can have changed theirs by then.
        self._given = tuple(
            tuple(copy.copy(getattr(function, "udf", function)) for function in functions)
            for functions in (transformation_functions, on_demand_functions)
        )
        self._statistics: dict[str, dict[str, Any]] = {}
        self._build()

    def _build(self) -> None:
        """Binds the functions. Done again when the statistics change, where
        the outputs of a function depend on them."""
        transformation_functions, on_demand_functions = self._given
        # A new one: a copy that `bound` made shares the old one with its original.
        self._layouts: dict[tuple[tuple[str, ...], bool, bool], tuple[str, ...]] = {}
        on_demand = [_bind(function, ON_DEMAND) for function in on_demand_functions]
        model_dependent = [
            _bind(function, MODEL_DEPENDENT, self._statistics)
            for function in transformation_functions
        ]
        # Ported from FeatureView._sort_transformation_functions.
        model_dependent.sort(key=_first_output_name)
        self._on_demand = TransformationGraph(on_demand, self._types)
        self._model_dependent = TransformationGraph(
            model_dependent, {*self._types, *self._on_demand.outputs}
        )
        # Ported from VectorServer._init_transformation: what is computed from
        # a label cannot be computed where there are no labels.
        self._label_names = frozenset(self._model_dependent.derived_from(self._labels))
        self._serving = TransformationGraph(
            [
                function
                for function in model_dependent
                if self._label_names.isdisjoint(function.udf.features)
            ]
        )
        self._validate()

        on_demand_types = _output_types(self._on_demand)
        self._untransformed_types = {**self._types, **on_demand_types}
        self._transformed_types = {
            **self._untransformed_types,
            **_output_types(self._model_dependent),
        }
        self._input_types: dict[TransformationFunction, tuple[pa.DataType | None, ...]] = {}
        for graph, columns in (
            (self._on_demand, self._types),
            (self._model_dependent, self._untransformed_types),
        ):
            for function in graph.nodes:
                self._input_types[function] = tuple(
                    _arrow_type(_input_type(graph, function, name, columns))
                    for name in function.udf.features
                )

    def _validate(self) -> None:
        features = set(self._types)
        labels = set(self._labels)
        on_demand_outputs = set(self._on_demand.outputs)
        for function in self._on_demand.functions:
            for name in function.udf.features:
                if name in labels:
                    raise TransformationError(
                        f"the on-demand function {function.name} reads the label {name!r}: an "
                        "on-demand function is computed for every feature vector, and a label "
                        "is not part of one"
                    )
                producer = self._model_dependent.producer(name)
                if producer and name not in features and name not in on_demand_outputs:
                    raise TransformationError(
                        f"the on-demand function {function.name} reads {name!r}, an output of "
                        f"the model-dependent function {producer.name}: on-demand functions "
                        "run first"
                    )
            self._check_outputs(function, features)
        for function in self._model_dependent.functions:
            for name in function.udf.features:
                known = name in features or name in on_demand_outputs
                # A function that replaces its input reads the column as it
                # was, so its own output is no source of it.
                producer = self._model_dependent.producer(name)
                if not known and (producer is None or producer is function):
                    raise TransformationError(
                        f"{name!r}, which the transformation function {function.name} reads, is "
                        "neither a feature of the feature view nor an output of another "
                        f"function; the features are {sorted(features)}"
                    )
                if name in self._on_demand.dropped and name not in on_demand_outputs:
                    raise TransformationError(
                        f"the transformation function {function.name} reads {name!r}, which an "
                        "on-demand function drops"
                    )
            self._check_outputs(function, features | on_demand_outputs)
            if function not in self._serving.functions:
                served = (features - labels) | on_demand_outputs | set(self._serving.outputs)
                changed = [
                    name
                    for name in (*function.output_names, *function.udf.dropped)
                    if name in served
                ]
                if changed:
                    raise TransformationError(
                        f"the transformation function {function.name} reads a label, so it "
                        f"runs for training data only; it cannot replace or drop {changed}, "
                        "which a feature vector would still have"
                    )
        # Statistics are kept by name, here and in a saved view, so a name
        # stands for one column: as the data has it, or as one function left it.
        read: dict[str, tuple[TransformationFunction | None, TransformationFunction]] = {}
        for function in self._model_dependent.nodes:
            for name in function.udf.statistics_features:
                producer = self._model_dependent.producer(name)
                column = None if producer is function else producer
                first = read.setdefault(name, (column, function))
                if first[0] is not column:
                    raise TransformationError(
                        f"{first[1].name} and {function.name} read the statistics of {name!r}, "
                        "one before a function replaces that column and one after; give the "
                        "replacement another name with alias()"
                    )

    @staticmethod
    def _check_outputs(function: TransformationFunction, columns: Collection[str]) -> None:
        taken = [
            name
            for name in function.output_names
            if name in columns and name not in function.udf.features
        ]
        if taken:
            raise TransformationError(
                f"the outputs {taken} of the transformation function {function.name} have the "
                "names of columns it does not read; give them other names with alias()"
            )

    @property
    def transformation_functions(self) -> tuple[TransformationFunction, ...]:
        """The model-dependent functions, in the order they were given."""
        return self._model_dependent.functions

    @property
    def on_demand_functions(self) -> tuple[TransformationFunction, ...]:
        """The on-demand functions, in the order they were given."""
        return self._on_demand.functions

    @property
    def model_dependent_graph(self) -> TransformationGraph:
        return self._model_dependent

    @property
    def on_demand_graph(self) -> TransformationGraph:
        return self._on_demand

    def callable(self, function: TransformationFunction) -> Callable[..., Any]:
        """One of the functions as a function of its inputs, with the
        statistics it has here."""
        udf = function.udf
        statistics = {
            argument: self._statistics.get(feature, {})
            for argument, feature in zip(udf.statistics_arguments, udf.statistics_features)
        }
        return udf.executor(statistics, online=True).execute

    def __len__(self) -> int:
        return len(self._on_demand) + len(self._model_dependent)

    def runs(self, *, transform: bool, on_demand: bool) -> bool:
        """Whether an online read with these arguments runs any function."""
        return bool(on_demand and len(self._on_demand)) or bool(transform and len(self._serving))

    @property
    def request_parameters(self) -> tuple[str, ...]:
        """The inputs that an online read takes from the parameters of the
        request, or else from the entry: those that are no column of a feature
        vector and no output of a function."""
        read = {name for name in self._types if name not in self._training_helpers}
        names: dict[str, None] = {}
        for graph in (self._on_demand, self._serving):
            for function in graph.nodes:
                for name in function.udf.features:
                    # A function that replaces its input is no source of it.
                    if name not in read and graph.producer(name) in (None, function):
                        names[name] = None
            read.update(graph.outputs)
        return tuple(names)

    def inputs(self, *, online: bool, transform: bool = True) -> tuple[str, ...]:
        """The helper columns a read has to give besides the features of a
        vector, because a function reads them, in the order of the view's
        features. Online these are inference helper columns only: a training
        helper column has no value to read there and comes with the request.
        """
        functions = [*self._on_demand.nodes]
        if transform:
            functions += self._serving.nodes if online else self._model_dependent.nodes
        read = {name for function in functions for name in function.udf.features}
        helpers = self._inference_helpers if online else self._helpers
        return tuple(name for name in self._types if name in read and name in helpers)

    def columns(
        self, names: Sequence[str], *, transform: bool = True, on_demand: bool = True
    ) -> list[str]:
        """The columns of data that had the columns `names`, once the
        functions have run: the features, and after them the labels when
        `names` has the labels of the view. Helper columns are left out.
        Without `transform` the model-dependent functions do not run, and
        without `on_demand` the on-demand ones do not.
        """
        # An online read asks this for every vector, with the same names.
        key = (tuple(names), transform, on_demand)
        known = self._layouts.get(key)
        if known is None:
            if len(self._layouts) >= 64:
                self._layouts.clear()
            known = self._layouts[key] = tuple(self._columns(names, transform, on_demand))
        return list(known)

    def _columns(self, names: Sequence[str], transform: bool, on_demand: bool) -> list[str]:
        if transform:
            for function in self._serving.functions:
                if function.needs_categories:
                    raise TransformationError(
                        f"the outputs of {function.name} are one for each distinct value of "
                        f"{function.udf.features[0]!r} in the training data, and its statistics "
                        "are not fitted: read training data, or choose a training dataset "
                        "version with init_serving or init_batch_scoring"
                    )
        given = [name for name in names if name not in self._helpers]
        result = [name for name in given if name not in self._labels]
        if on_demand:
            result = self._on_demand.layout(result)
        if transform:
            result = self._serving.layout(result)
        if self._has_labels(names):
            # The features come in the order a feature vector has them, which
            # the graph without the label functions gives.
            every = self._on_demand.layout(given) if on_demand else given
            if transform:
                every = self._model_dependent.layout(every)
            result += [name for name in every if name in self._label_names]
        return result

    def features(
        self, names: Sequence[str], *, transform: bool = True
    ) -> tuple[TransformedFeature, ...]:
        """`columns` with the type of each."""
        types = self._transformed_types if transform else self._untransformed_types
        return tuple(
            TransformedFeature(name, types.get(name))
            for name in self.columns(names, transform=transform)
        )

    def label_columns(self, names: Sequence[str]) -> list[str]:
        """Those of `names`, columns of transformed training data, that are
        labels: the labels of the view, in its order, and then what was
        computed from them."""
        rank = {name: at for at, name in enumerate(self._labels)}
        labels = [name for name in names if name in self._label_names]
        return sorted(labels, key=lambda name: rank.get(name, len(rank)))

    def _has_labels(self, names: Collection[str]) -> bool:
        return bool(self._labels) and all(label in names for label in self._labels)

    @property
    def statistics_features(self) -> tuple[str, ...]:
        """The features whose statistics some function reads."""
        names: dict[str, None] = {}
        for function in self._model_dependent.nodes:
            names.update(dict.fromkeys(function.udf.statistics_features))
        return tuple(names)

    @property
    def statistics(self) -> dict[str, dict[str, Any]]:
        """The statistics the functions read, by feature. Empty until they
        are fitted or set."""
        return {name: dict(values) for name, values in self._statistics.items()}

    @statistics.setter
    def statistics(self, statistics: Mapping[str, Mapping[str, Any]] | None) -> None:
        given = {}
        for name, values in (statistics or {}).items():
            if not isinstance(values, Mapping):
                raise TransformationError(
                    f"the statistics of {name!r} have to be a dict, as in "
                    '{"amount": {"mean": 3.0, "std_dev": 1.5}}'
                )
            given[name] = dict(values)
        self._set_statistics(given)

    def _set_statistics(self, statistics: dict[str, dict[str, Any]]) -> None:
        self._statistics = statistics
        # Bound again: one needs its outputs from the statistics, the other the check of them.
        encoders = (ONE_HOT_ENCODER, LABEL_ENCODER)
        if any(function.udf.name in encoders for function in self.transformation_functions):
            self._build()

    def bound(self, statistics: Mapping[str, Mapping[str, Any]] | None) -> Transformations:
        """The same functions with other statistics, as another object: what
        one training dataset was fitted with does not reach the reads of
        another."""
        other = copy.copy(self)
        other.statistics = statistics
        return other

    def fit(
        self, data: Any, *, raw: bool = False, context: Mapping[str, Any] | None = None
    ) -> dict[str, dict[str, Any]]:
        """Computes the statistics the functions read from `data`, keeps them
        and returns them.

        `data` is a pyarrow Table, a pandas or polars DataFrame or a list of
        dicts with the features before the model-dependent functions: what a
        read without `transformed` returns. With `raw` it is the data as it
        is read, before the on-demand functions too.

        Statistics of an output of another function are computed after that
        function ran on `data`, with the statistics it needs computed first.
        See `compute_statistics` for what is computed.

        Ported from TransformationFunctionEngine._fit_transform_chained.
        """
        table = _as_table(data)
        source = _TableSource(table)
        store: dict[str, pa.Array] = {}
        if raw:
            self._check_inputs(self._on_demand.nodes, source, set())
            self._run(self._on_demand.nodes, source, store, False, {}, context)
        graph = self._model_dependent if self._has_labels(table.column_names) else self._serving
        stages = _statistics_stages(graph.nodes)
        fitting = [index for index, (_, names) in enumerate(stages) if names]
        statistics: dict[str, dict[str, Any]] = {}
        for index, (stage, names) in enumerate(stages[: max(fitting, default=-1) + 1]):
            for name in names:
                if name in store:
                    statistics[name] = compute_statistics(store[name])
                elif source.has(name):
                    statistics[name] = compute_statistics(
                        self._statistics_input(stage, name, source, table)
                    )
                else:
                    raise TransformationError(
                        f"the data has no column {name!r} to compute the statistics of; its "
                        f"columns are {table.column_names}"
                    )
            if index < fitting[-1]:
                # Nothing reads the outputs of one that needs its categories first.
                stage = [function for function in stage if not function.needs_categories]
                self._check_inputs(stage, source, set(store))
                self._run(stage, source, store, False, statistics, context)
        self._set_statistics(statistics)
        return self.statistics

    def _statistics_input(
        self,
        stage: Sequence[TransformationFunction],
        name: str,
        source: _Source,
        table: pa.Table,
    ) -> Any:
        """The column the statistics of `name` are computed of: as the
        function that reads them gets it, in the type the feature is declared
        with, which the data may store in another."""
        for function in stage:
            udf = function.udf
            if name in udf.statistics_features and name in udf.features:
                kind = self._input_types[function][udf.features.index(name)]
                return source.values(name, kind, function)
        return table.column(name)

    def apply_rows(
        self,
        rows: Sequence[Mapping[str, Any]],
        *,
        request_parameters: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
        entries: Sequence[Mapping[str, Any]] | None = None,
        context: Mapping[str, Any] | None = None,
        transform: bool = True,
        on_demand: bool = True,
        online: bool = True,
    ) -> list[dict[str, Any]]:
        """Applies the functions to rows, as feature vectors are read online,
        and returns the rows with the columns of `columns`.

        `rows` are dicts with the same keys. An input of a function is taken
        from `request_parameters`, then from the row, then from the row's
        entry in `entries`. `request_parameters` is one dict for all rows or a
        list with one for each row; a parameter with the name of a column of
        the result replaces the column's value. Without `transform` only the
        on-demand functions run, and without `on_demand` only the
        model-dependent ones.

        With `online`, a function in default mode runs as a python function,
        and a pandas function is called once for each row, as in Hopsworks: a
        function written for a single vector keeps working in a batch. A
        python function is called once for each row and an arrow function
        once with all rows. An input without a declared type, a request
        parameter that is no feature of the view, is given to a python
        function as it is.

        Ported from TransformationFunctionEngine._apply_to_dict_list and
        VectorServer._apply_transformation.
        """
        rows = list(rows)
        if not len(self) or not rows:
            return rows
        parameters = _per_row(request_parameters, len(rows))
        source = _RowSource(rows, parameters, entries)
        columns, store = self._apply(source, list(rows[0]), transform, online, context, on_demand)
        return self._rows(rows, parameters, columns, store)

    @staticmethod
    def _rows(
        rows: Sequence[Mapping[str, Any]],
        parameters: Sequence[Mapping[str, Any]] | None,
        columns: Sequence[str],
        store: Mapping[str, pa.Array],
    ) -> list[dict[str, Any]]:
        values = {name: store[name].to_pylist() for name in columns if name in store}
        kept = [name for name in columns if name not in values]
        # The layout of an online read: what was read, then what was computed.
        if parameters is None and len(kept) > 1 and columns[: len(kept)] == kept:
            read = itemgetter(*kept)
            computed = [(name, values[name]) for name in columns[len(kept) :]]
            try:
                result = [dict(zip(kept, read(row))) for row in rows]
            except KeyError:
                # A row without one of the columns has None for it, below.
                pass
            else:
                for name, column in computed:
                    for row, value in zip(result, column):
                        row[name] = value
                return result
        result = []
        for index, row in enumerate(rows):
            given = parameters[index] if parameters is not None else {}
            result.append(
                {
                    name: values[name][index]
                    if name in values
                    else given[name]
                    if name in given
                    else row.get(name)
                    for name in columns
                }
            )
        return result

    def apply_table(
        self,
        table: pa.Table,
        *,
        context: Mapping[str, Any] | None = None,
        transform: bool = True,
        online: bool = False,
    ) -> pa.Table:
        """Applies the functions to a table, as batch and training data are
        read, and returns a table with the columns of `columns`.

        A table that holds the labels of the view is training data: every
        model-dependent function runs on it. On other data those that read a
        label do not. Without `transform` only the on-demand functions run.

        An arrow function is given the columns as arrays, a pandas function
        as Series, and a python function is called once for each row. A
        function in default mode runs as a pandas function, unless `online`.

        Ported from TransformationFunctionEngine._apply_to_dataframe and the
        Python engine's _apply_udf_on_dataframe.
        """
        if not len(self):
            return table
        source = _TableSource(table)
        columns, store = self._apply(source, table.column_names, transform, online, context)
        return pa.Table.from_arrays(
            [store[name] if name in store else table.column(name) for name in columns],
            names=columns,
        )

    def execute(
        self,
        kind: str,
        data: Any,
        *,
        online: bool = False,
        context: Mapping[str, Any] | None = None,
        request_parameters: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
    ) -> Any:
        """Applies the functions of one kind to `data`, a dict, a list of
        dicts, or a pandas or polars DataFrame, and returns the same type.
        Every column of the data is kept that no function drops or replaces.
        A request parameter replaces the column of its name.

        Ported from TransformationFunctionEngine._apply_transformation_functions.
        """
        graph = self._on_demand if kind == ON_DEMAND else self._model_dependent
        if not len(graph):
            return data
        store: dict[str, pa.Array] = {}
        if isinstance(data, (Mapping, list, tuple)):
            rows = [data] if isinstance(data, Mapping) else list(data)
            if not rows:
                return data
            parameters = _per_row(request_parameters, len(rows))
            source: _Source = _RowSource(rows, parameters, None)
            self._check_inputs(graph.nodes, source, set())
            self._run(graph.nodes, source, store, online, self._statistics, context)
            names = dict.fromkeys(rows[0])
            for given in parameters or ():
                names.update(dict.fromkeys(given))
            result = self._rows(rows, parameters, graph.layout(list(names)), store)
            return result[0] if isinstance(data, Mapping) else result
        table = _as_table(data)
        parameters = _per_row(request_parameters, table.num_rows)
        for name in dict.fromkeys(name for given in parameters or () for name in given):
            values = [None] * table.num_rows
            if name in table.column_names and any(name not in given for given in parameters):
                values = table.column(name).to_pylist()
            values = pa.array([given.get(name, old) for given, old in zip(parameters, values)])
            if name in table.column_names:
                table = table.set_column(table.column_names.index(name), name, values)
            else:
                table = table.append_column(name, values)
        source = _TableSource(table)
        self._check_inputs(graph.nodes, source, set())
        self._run(graph.nodes, source, store, online, self._statistics, context)
        columns = graph.layout(table.column_names)
        result = pa.Table.from_arrays(
            [store[name] if name in store else table.column(name) for name in columns],
            names=columns,
        )
        if isinstance(data, pa.Table):
            return result
        if type(data).__module__.split(".")[0] == "polars":
            import polars

            return polars.from_arrow(result)
        frame = result.to_pandas()
        frame.index = data.index
        return frame

    def _apply(
        self,
        source: _Source,
        names: Sequence[str],
        transform: bool,
        online: bool,
        context: Mapping[str, Any] | None,
        on_demand: bool = True,
    ) -> tuple[list[str], dict[str, pa.Array]]:
        functions = [*self._on_demand.nodes] if on_demand else []
        if transform:
            graph = self._model_dependent if self._has_labels(names) else self._serving
            functions += graph.nodes
        self._check_inputs(functions, source, set())
        store: dict[str, pa.Array] = {}
        self._run(functions, source, store, online, self._statistics, context)
        return self.columns(names, transform=transform, on_demand=on_demand), store

    @staticmethod
    def _check_inputs(
        functions: Sequence[TransformationFunction], source: _Source, produced: set[str]
    ) -> None:
        """Raises before anything runs when the data lacks an input.
        Ported from _validate_transformation_function_arguments."""
        produced = set(produced)
        for function in functions:
            missing = [
                name
                for name in dict.fromkeys(function.udf.features)
                if name not in produced and not source.has(name)
            ]
            if missing:
                raise source.missing(function, missing)
            produced.update(function.output_names)

    def _run(
        self,
        functions: Sequence[TransformationFunction],
        source: _Source,
        store: dict[str, pa.Array],
        online: bool,
        statistics: Mapping[str, Mapping[str, Any]],
        context: Mapping[str, Any] | None,
    ) -> None:
        """Runs `functions` in order and puts their outputs into `store`,
        which a later function reads before the data."""
        if context is not None and not isinstance(context, Mapping):
            raise TransformationError("the transformation context has to be a dict")
        for function in functions:
            udf = function.udf
            inputs = [
                store[name] if name in store else source.values(name, kind, function)
                for name, kind in zip(udf.features, self._input_types[function])
            ]
            given = _bound_statistics(function, statistics)
            # A function can write to a context it was not given one for, and
            # the next function must not see that.
            passed = {} if context is None else context
            if not passed:
                passed = udf.transformation_context or passed
            mode = udf.resolved_mode(online)
            if mode == "python":
                outputs = _run_python(function, inputs, given, passed)
            elif mode == "pandas":
                outputs = _run_pandas(function, inputs, source.n_rows, online, given, passed)
            else:
                outputs = _run_arrow(function, inputs, source.n_rows, given, passed)
            store.update(zip(function.output_names, outputs))


def _first_output_name(function: TransformationFunction) -> str:
    # The outputs of an encoder change with its statistics, its place does not.
    if function.output_names and function.name != ONE_HOT_ENCODER:
        return function.output_names[0]
    given = function.udf.output_names
    return given[0] if given else f"{function.name}_{'_'.join(function.udf.features)}_"


def _bind(
    function: Any, kind: str, statistics: Mapping[str, Mapping[str, Any]] | None = None
) -> TransformationFunction:
    if isinstance(function, TransformationFunction):
        function = function.udf
    if not isinstance(function, Udf):
        raise TransformationError(
            f"{function!r} is not a transformation function: define one with the decorator hops.udf"
        )
    # Ported from TransformationFunction._validate_transformation_type.
    if kind == ON_DEMAND and function.statistics_features:
        raise TransformationError(
            f"the on-demand function {function.name} asks for statistics, which only a "
            "model-dependent function can read"
        )
    function = copy.copy(function)
    if function.name == ONE_HOT_ENCODER and kind == MODEL_DEPENDENT:
        return _bind_one_hot(function, statistics or {})
    if function.name == LABEL_ENCODER and kind == MODEL_DEPENDENT:
        _need_distinct_values(function, statistics or {})
    return TransformationFunction(
        function, kind, function.output_names or default_output_names(function, kind)
    )


def _need_distinct_values(function: Udf, statistics: Mapping[str, Mapping[str, Any]]) -> None:
    """Raises when the statistics of the function's feature are there and do
    not list its distinct values, which the function gives a number each."""
    [feature] = function.features
    if feature in statistics and statistics[feature].get("unique_values") is None:
        raise TransformationError(
            f"{function.name} needs the distinct values of {feature!r}, which its statistics do "
            f"not list: they are kept for at most {MAX_DISTINCT_VALUES} values"
        )


def _bind_one_hot(
    function: Udf, statistics: Mapping[str, Mapping[str, Any]]
) -> TransformationFunction:
    """With one output for each distinct value in the statistics of its
    feature, or without outputs while there are none. A name given with
    `alias` starts the names of the outputs.
    Ported from HopsworksUdf._update_return_type_one_hot."""
    [feature] = function.features
    unfitted = copy.copy(function)
    if feature not in statistics:
        return TransformationFunction(function, MODEL_DEPENDENT, ())
    _need_distinct_values(function, statistics)
    categories = statistics[feature]["unique_values"]
    function._return_types = function.return_types[:1] * len(categories)
    names = function.output_names
    if names is None:
        names = default_output_names(function, MODEL_DEPENDENT) if categories else ()
    elif len(categories) != 1:
        names = tuple(f"{names[0]}_{index}" for index in range(len(categories)))
    return TransformationFunction(function, MODEL_DEPENDENT, names, unfitted=unfitted)


def _output_types(graph: TransformationGraph) -> dict[str, str]:
    return {
        name: kind
        for function in graph.nodes
        for name, kind in zip(function.output_names, function.udf.return_types)
    }


def _input_type(
    graph: TransformationGraph,
    function: TransformationFunction,
    name: str,
    columns: Mapping[str, str | None],
) -> str | None:
    """The type of an input: that of the output it is, or of the column.
    Ported from TransformationExecutionDAG._resolve_input_types."""
    producer = graph.producer(name)
    if producer is not None and producer is not function:
        return dict(zip(producer.output_names, producer.udf.return_types))[name]
    return columns.get(name)


def _statistics_stages(
    functions: Sequence[TransformationFunction],
) -> list[tuple[list[TransformationFunction], list[str]]]:
    """`functions`, in the order they run, in stages: each the longest run of
    functions that reads no statistics of an output of its own, with the
    features whose statistics are computed before it runs.

    Ported from TransformationFunctionEngine._plan_statistics_stages.
    """
    stages = []
    remaining = list(functions)
    provisioned: set[str] = set()
    while remaining:
        stage: list[TransformationFunction] = []
        outputs: set[str] = set()
        for function in remaining:
            if (set(function.udf.statistics_features) - provisioned) & outputs:
                break
            stage.append(function)
            outputs.update(function.output_names)
        remaining = remaining[len(stage) :]
        names = [
            name
            for name in dict.fromkeys(
                name for function in stage for name in function.udf.statistics_features
            )
            if name not in provisioned
        ]
        provisioned.update(names)
        stages.append((stage, names))
    return stages


def _bound_statistics(
    function: TransformationFunction, statistics: Mapping[str, Mapping[str, Any]]
) -> TransformationStatistics:
    udf = function.udf
    given = TransformationStatistics(*udf.statistics_arguments)
    missing = []
    for argument, feature in zip(udf.statistics_arguments, udf.statistics_features):
        if feature in statistics:
            given.set_statistics(argument, FeatureStatistics(feature, statistics[feature]))
        else:
            missing.append(feature)
    if missing:
        raise TransformationError(
            f"the transformation function {function.name} reads the statistics of {missing}, "
            "which are not fitted: read training data with train_test_split, call "
            "FeatureView.fit_statistics with training rows, or set FeatureView.statistics"
        )
    return given


def compute_statistics(values: pa.Array | pa.ChunkedArray) -> dict[str, Any]:
    """The statistics of the values of one feature.

    For every type: `count`, the number of values that are not missing, also
    as `num_non_null_values`; `num_null_values`; and `completeness`, the share
    that is not missing. A NaN is missing.

    For numbers: `min`, `max`, `sum`, `mean` and `std_dev`, the sample
    standard deviation, which needs two values. Those of a decimal are
    computed from its values as doubles, and the sum, the mean and the
    deviation of integers without rounding any. `percentiles` are the 99 values from
    the first percentile to the 99th, interpolated linearly. `count`,
    `std_dev` and `percentiles` are those of the statistics Hopsworks computes
    with pandas.

    For integers, strings and booleans: `exact_num_distinct_values`, and when
    there are at most `MAX_DISTINCT_VALUES` of them, `unique_values`, the
    distinct values in ascending order, and `histogram`, a list of dicts with
    each `value`, its `count` and its share of all rows, `ratio`, the most
    frequent first and those of one count in ascending order. With more
    distinct values there is no `unique_values`, and `histogram` has the
    `MAX_DISTINCT_VALUES` most frequent ones.

    A statistic without a value, as the mean of no values, is left out.
    """
    array = _nan_to_null(_plain(values))
    if pa.types.is_string_view(array.type):
        array = array.cast(pa.string())
    rows = len(array)
    count = rows - array.null_count
    statistics: dict[str, Any] = {
        "count": count,
        "num_null_values": array.null_count,
        "num_non_null_values": count,
        "completeness": count / rows if rows else 0.0,
    }
    kind = array.type
    if pa.types.is_integer(kind) or pa.types.is_floating(kind) or pa.types.is_decimal(kind):
        # Not safe: an integer above 2**53 has no exact double.
        numbers = _in_order(array.cast(pa.float64(), safe=False))
        low_high = pc.min_max(array)
        computed = {
            "min": low_high["min"].as_py(),
            "max": low_high["max"].as_py(),
            "sum": pc.sum(numbers).as_py(),
            "mean": pc.mean(numbers).as_py(),
            "std_dev": pc.stddev(numbers, ddof=1).as_py(),
        }
        if pa.types.is_integer(kind) and count:
            computed.update(_integer_moments(array, computed["min"]))
        for name, value in computed.items():
            if value is not None:
                statistics[name] = value if isinstance(value, int) else float(value)
        if count:
            fractions = [(index + 1) / 100 for index in range(99)]
            statistics["percentiles"] = pc.quantile(numbers, q=fractions).to_pylist()
    if pa.types.is_integer(kind) or pa.types.is_boolean(kind) or _is_string(kind):
        distinct = pc.unique(array.drop_null())
        statistics["exact_num_distinct_values"] = len(distinct)
        counted = sorted(
            (item["values"], item["counts"])
            for item in pc.value_counts(array.drop_null()).to_pylist()
        )
        if len(distinct) <= MAX_DISTINCT_VALUES:
            statistics["unique_values"] = [value for value, _ in counted]
        # The most frequent values are what a function that bins or fills by frequency
        # reads, also of a feature with more values than are listed.
        statistics["histogram"] = [
            {"value": value, "count": times, "ratio": times / rows}
            for value, times in sorted(counted, key=lambda item: -item[1])[:MAX_DISTINCT_VALUES]
        ]
    return statistics


def _integer_moments(array: pa.Array, lowest: int) -> dict[str, float | None]:
    """Sum, mean and standard deviation without the rounding of each value to
    a double: from the distances to the lowest value, summed in two halves of
    32 bits so that no sum overflows."""
    count = len(array) - array.null_count
    if not pa.types.is_uint64(array.type):
        array = array.cast(pa.int64())
    # Modulo 2**64, which every distance is below.
    distances = pc.subtract(
        array.cast(pa.uint64(), safe=False), pa.scalar(lowest % 2**64, pa.uint64())
    )
    high = pc.sum(pc.shift_right(distances, pa.scalar(32, pa.uint64()))).as_py()
    low = pc.sum(pc.bit_wise_and(distances, pa.scalar(2**32 - 1, pa.uint64()))).as_py()
    total = lowest * count + (high << 32) + low
    return {
        "sum": float(total),
        "mean": total / count,
        "std_dev": pc.stddev(_in_order(distances.cast(pa.float64(), safe=False)), ddof=1).as_py(),
    }


def _in_order(numbers: pa.Array) -> pa.Array:
    """The numbers in ascending order. A sum of doubles depends on the order
    they are added in, and two reads of the same rows give them in two orders:
    sorted, they give the same statistics to the last digit."""
    try:
        import numpy
    except ImportError:
        return numbers.take(pc.array_sort_indices(numbers))
    # Ten times faster than Arrow sorts.
    return pa.array(numpy.sort(numbers.drop_null().to_numpy(zero_copy_only=False)))


def _is_string(kind: pa.DataType) -> bool:
    return pa.types.is_string(kind) or pa.types.is_large_string(kind)


def _as_table(data: Any) -> pa.Table:
    if isinstance(data, pa.Table):
        return data
    if isinstance(data, pa.RecordBatch):
        return pa.Table.from_batches([data])
    if type(data).__module__.partition(".")[0] == "pandas":
        return pa.Table.from_pandas(data, preserve_index=False)
    if hasattr(data, "__arrow_c_stream__"):
        return pa.table(data)
    try:
        return pa.Table.from_pylist(list(data))
    except (TypeError, pa.ArrowException) as error:
        raise TransformationError(
            "the data is a pyarrow Table, a pandas or polars DataFrame, or a list of dicts"
        ) from error


def _per_row(
    request_parameters: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None, rows: int
) -> list[Mapping[str, Any]] | None:
    if not request_parameters:
        return None
    if isinstance(request_parameters, Mapping):
        return [request_parameters] * rows
    parameters = [given or {} for given in request_parameters]
    if len(parameters) != rows:
        raise TransformationError(
            f"request_parameters is one dict for every feature vector or a list with one for "
            f"each: {len(parameters)} were given for {rows} feature vectors"
        )
    return parameters


class _Source:
    """The data one run of the functions reads its inputs from."""

    n_rows: int

    def has(self, name: str) -> bool:
        raise NotImplementedError

    def values(
        self, name: str, kind: pa.DataType | None, function: TransformationFunction
    ) -> pa.Array | list[Any]:
        """The column `name` as an array of type `kind`, without NaN and with
        timestamps in UTC without a zone. Rows give a column without a type
        as the list of its values."""
        raise NotImplementedError

    def missing(self, function: TransformationFunction, names: Sequence[str]) -> Exception:
        raise NotImplementedError


class _TableSource(_Source):
    def __init__(self, table: pa.Table) -> None:
        self._table = table
        self._names = frozenset(table.column_names)
        self._read: dict[str, pa.Array] = {}
        self.n_rows = table.num_rows

    def has(self, name: str) -> bool:
        return name in self._names

    def values(
        self, name: str, kind: pa.DataType | None, function: TransformationFunction
    ) -> pa.Array:
        array = self._read.get(name)
        if array is None:
            array = _plain(self._table.column(name))
            try:
                # Ported from arrow_udf._offline_input: a column can be stored
                # wider or narrower than its feature, and a function has to
                # compute with the same type here as online. A timestamp of
                # another unit or zone is left to _clean, which may cut it.
                if kind is not None and not (
                    pa.types.is_timestamp(kind) and pa.types.is_timestamp(array.type)
                ):
                    array = _cast(array, kind)
                array = _clean(array)
            except (pa.ArrowException, TypeError, OverflowError) as error:
                raise _unreadable(function, name, kind, error) from error
            self._read[name] = array
        return array

    def missing(self, function: TransformationFunction, names: Sequence[str]) -> Exception:
        on_demand = function.kind == ON_DEMAND
        return TransformationError(
            f"the {'on-demand' if on_demand else 'transformation'} function {function.name} "
            f"reads {list(names)}, which the data read offline does not hold. "
            + (
                "A parameter of the request has no value offline: select a column of that "
                "name in the query of the feature view and give it as a training helper column."
                if on_demand
                else f"The data has the columns {sorted(self._names)}."
            )
        )


class _RowSource(_Source):
    def __init__(
        self,
        rows: Sequence[Mapping[str, Any]],
        parameters: Sequence[Mapping[str, Any]] | None,
        entries: Sequence[Mapping[str, Any] | None] | None,
    ) -> None:
        self._rows = rows
        self._parameters = parameters
        self._entries = entries
        self._raw: dict[str, list[Any] | None] = {}
        self._read: dict[str, pa.Array | list[Any]] = {}
        self.n_rows = len(rows)

    def _column(self, name: str) -> list[Any] | None:
        """The value of `name` for each row, None when a row has none.
        Ported from _with_entry_values and _update_request_parameter_data: a
        parameter of the request wins, and the entry stands in for what the
        row does not hold."""
        if name not in self._raw:
            values: list[Any] | None = []
            for index, row in enumerate(self._rows):
                parameters = self._parameters[index] if self._parameters is not None else {}
                entry = (self._entries[index] if self._entries is not None else None) or {}
                if name in parameters:
                    values.append(parameters[name])
                elif name in row:
                    values.append(row[name])
                elif name in entry:
                    values.append(entry[name])
                else:
                    values = None
                    break
            self._raw[name] = values
        return self._raw[name]

    def has(self, name: str) -> bool:
        return self._column(name) is not None

    def values(
        self, name: str, kind: pa.DataType | None, function: TransformationFunction
    ) -> pa.Array | list[Any]:
        if name not in self._read:
            values = self._column(name)
            if values is None:
                raise self.missing(function, [name])
            if kind is None:
                self._read[name] = values
            else:
                try:
                    self._read[name] = _clean(_from_values(values, kind))
                except (pa.ArrowException, TypeError, OverflowError) as error:
                    raise _unreadable(function, name, kind, error) from error
        return self._read[name]

    def missing(self, function: TransformationFunction, names: Sequence[str]) -> Exception:
        return TransformationError(
            f"the {'on-demand' if function.kind == ON_DEMAND else 'transformation'} function "
            f"{function.name} reads {list(names)}, which a feature vector does not hold: give "
            "them in request_parameters"
        )


def _unreadable(
    function: TransformationFunction, name: str, kind: pa.DataType | None, error: Exception
) -> TransformationError:
    return TransformationError(
        f"the transformation function {function.name} cannot read the feature {name!r} as "
        f"{kind}: {_reason(error)}"
    )


def _reason(error: Exception) -> str:
    """Why a conversion failed, without the value: Arrow quotes it, and it
    can be personal data. The error stays the cause of what is raised.
    Ported from arrow_udf._reason."""
    return f"a value does not fit ({type(error).__name__})"


def _run_python(
    function: TransformationFunction,
    inputs: Sequence[pa.Array | list[Any]],
    statistics: TransformationStatistics,
    context: Mapping[str, Any],
) -> list[pa.Array]:
    udf = function.udf
    columns = [values.to_pylist() if isinstance(values, pa.Array) else values for values in inputs]
    results = [udf._invoke(arguments, statistics, context) for arguments in zip(*columns)]
    count = len(udf.return_types)
    if count == 1:
        outputs = [results]
    else:
        for result in results:
            if not isinstance(result, (tuple, list)) or len(result) != count:
                raise TransformationError(
                    f"the transformation function {function.name} declares {count} outputs and "
                    f"has to return a tuple of {count} values for a row"
                )
        outputs = [list(column) for column in zip(*results)] or [[] for _ in range(count)]
    arrays = []
    for values, name, kind in zip(outputs, function.output_names, udf.return_types):
        try:
            array = _from_values(values, _arrow_type(kind))
        except (pa.ArrowException, TypeError, OverflowError) as error:
            raise TransformationError(
                f"the transformation function {function.name} returned a value for the output "
                f"{name!r} that does not fit the declared type {kind}: {_reason(error)}"
            ) from error
        arrays.append(_output(array, kind, function, name, len(results)))
    return arrays


def _pandas() -> Any:
    try:
        import pandas
    except ImportError:
        raise ImportError(
            "a transformation function in pandas mode, or in default mode on batch and "
            "training data, needs pandas; install hops with the extra: pip install 'hops[pandas]'"
        ) from None
    return pandas


def _run_pandas(
    function: TransformationFunction,
    inputs: Sequence[pa.Array | list[Any]],
    n_rows: int,
    row_by_row: bool,
    statistics: TransformationStatistics,
    context: Mapping[str, Any],
) -> list[pa.Array]:
    pandas = _pandas()
    udf = function.udf

    def nullable(kind: pa.DataType) -> Any:
        if pa.types.is_boolean(kind):
            return pandas.BooleanDtype()
        sign = "U" if pa.types.is_unsigned_integer(kind) else ""
        return getattr(pandas, f"{sign}Int{kind.bit_width}Dtype")()

    def series(values: pa.Array | list[Any], name: str) -> Any:
        if not isinstance(values, pa.Array):
            return pandas.Series(values, name=name)
        # Ported from arrow_udf._to_pandas. Beside a missing value pandas
        # holds integers as float64, which is exact up to 2**53 only and not
        # the type a vector without one gets, and booleans as objects.
        # A vector gives a function Python numbers, which pandas holds in 64 bits: a table
        # gives it the same, or a sum that fits there would wrap here.
        kind = values.type
        if pa.types.is_integer(kind) and kind.bit_width < 64:
            values = values.cast(pa.int64())
        elif pa.types.is_floating(kind) and kind.bit_width < 64:
            values = values.cast(pa.float64())
        kind = values.type
        if values.null_count and (pa.types.is_integer(kind) or pa.types.is_boolean(kind)):
            return values.to_pandas(types_mapper=nullable).rename(name)
        return values.to_pandas().rename(name)

    def call(arguments: Sequence[pa.Array | list[Any]], rows: int) -> list[pa.Array]:
        given = [series(values, name) for values, name in zip(arguments, udf.features)]
        return _pandas_outputs(function, udf._invoke(given, statistics, context), rows)

    if not row_by_row:
        return call(inputs, n_rows)
    # Ported from VectorServer._chunks: online, a pandas function gets one
    # feature vector at a time.
    parts = [
        call(
            [
                values.slice(row, 1) if isinstance(values, pa.Array) else values[row : row + 1]
                for values in inputs
            ],
            1,
        )
        for row in range(n_rows)
    ]
    return [
        pa.concat_arrays([part[index] for part in parts])
        if parts
        else pa.array([], _arrow_type(kind))
        for index, kind in enumerate(udf.return_types)
    ]


def _pandas_outputs(function: TransformationFunction, result: Any, n_rows: int) -> list[pa.Array]:
    pandas = _pandas()
    udf = function.udf
    count = len(udf.return_types)
    if isinstance(result, pandas.DataFrame):
        columns = [result.iloc[:, index] for index in range(result.shape[1])]
    elif count > 1 and isinstance(result, (tuple, list)):
        columns = list(result)
    elif count == 1:
        columns = [result]
    else:
        raise TransformationError(
            f"the transformation function {function.name} declares {count} outputs and has to "
            f"return a DataFrame or a tuple of Series, not {type(result).__name__}"
        )
    if len(columns) != count:
        raise TransformationError(
            f"the transformation function {function.name} declares {count} outputs and "
            f"returned {len(columns)}"
        )
    arrays = []
    for column, name, kind in zip(columns, function.output_names, udf.return_types):
        if not hasattr(column, "__len__") or isinstance(column, str):
            raise TransformationError(
                f"the transformation function {function.name} has to return a Series for the "
                f"output {name!r}, not {type(column).__name__}"
            )
        try:
            array = pa.array(column, from_pandas=True)
        except (pa.ArrowException, TypeError, OverflowError) as error:
            raise TransformationError(
                f"the transformation function {function.name} returned values for the output "
                f"{name!r} that are not of one type: {_reason(error)}"
            ) from error
        arrays.append(_output(array, kind, function, name, n_rows))
    return arrays


def _run_arrow(
    function: TransformationFunction,
    inputs: Sequence[pa.Array | list[Any]],
    n_rows: int,
    statistics: TransformationStatistics,
    context: Mapping[str, Any],
) -> list[pa.Array]:
    udf = function.udf
    untyped = [values for values in inputs if not isinstance(values, pa.Array)]
    if untyped:
        # Ported from _apply_arrow_udf_on_rows: an input without a declared
        # type has the type of its value, and rows that differ in it get a
        # call of their own, so that one row does not change the result of
        # another: 3 divided by 2 is 1 for an integer and 1.5 for a float.
        groups: dict[tuple[Any, ...], list[int]] = {}
        for row, values in enumerate(zip(*untyped)):
            groups.setdefault(tuple(_value_type(value) for value in values), []).append(row)
        if len(groups) > 1:
            parts, order = [], []
            for rows in groups.values():
                taken = pa.array(rows, pa.int64())
                part = [
                    values.take(taken)
                    if isinstance(values, pa.Array)
                    else [values[row] for row in rows]
                    for values in inputs
                ]
                parts.append(_run_arrow(function, part, len(rows), statistics, context))
                order.extend(rows)
            back = pa.array(sorted(range(n_rows), key=order.__getitem__), pa.int64())
            return [
                pa.concat_arrays([part[index] for part in parts]).take(back)
                for index in range(len(udf.return_types))
            ]
        try:
            inputs = [
                values if isinstance(values, pa.Array) else _clean(_from_values(values, None))
                for values in inputs
            ]
        except (pa.ArrowException, TypeError, OverflowError) as error:
            raise TransformationError(
                f"the transformation function {function.name} cannot read a request parameter "
                f"as an Arrow array: {_reason(error)}"
            ) from error

    result = udf._invoke(inputs, statistics, context)
    # Ported from arrow_udf._clean_outputs.
    count = len(udf.return_types)
    if count == 1:
        outputs = (
            list(result) if isinstance(result, (tuple, list)) and len(result) == 1 else [result]
        )
    elif isinstance(result, pa.StructArray):
        # Unlike field(), flatten() gives the fields of a null struct as null.
        outputs = result.flatten()
    elif isinstance(result, (tuple, list)):
        outputs = list(result)
    else:
        raise TransformationError(
            f"the transformation function {function.name} declares {count} outputs and has to "
            "return a tuple of pyarrow arrays or a pyarrow.StructArray, not "
            f"{type(result).__name__}"
        )
    if len(outputs) != count:
        raise TransformationError(
            f"the transformation function {function.name} declares {count} outputs and "
            f"returned {len(outputs)}"
        )
    arrays = []
    for output, name, kind in zip(outputs, function.output_names, udf.return_types):
        if not isinstance(output, (pa.Array, pa.ChunkedArray)):
            raise TransformationError(
                f"the transformation function {function.name} has to return a pyarrow array for "
                f"the output {name!r}, not {type(output).__name__}"
            )
        arrays.append(_output(output, kind, function, name, n_rows))
    return arrays


def _output(
    array: pa.Array | pa.ChunkedArray,
    kind: str,
    function: TransformationFunction,
    name: str,
    n_rows: int,
) -> pa.Array:
    """An output as an array of its declared type, with a NaN as null and a
    timestamp in UTC without a zone."""
    if len(array) != n_rows:
        raise TransformationError(
            f"the transformation function {function.name} returned {len(array)} values for the "
            f"output {name!r} from {n_rows} rows"
        )
    array = _plain(array)
    expected = _arrow_type(kind)
    try:
        if pa.types.is_timestamp(expected) and pa.types.is_timestamp(array.type):
            array = _naive_time_stamps(array)
        elif array.type != expected:
            array = array.cast(expected)
    except pa.ArrowException as error:
        raise TransformationError(
            f"the transformation function {function.name} returned {array.type} for the output "
            f"{name!r}, which does not fit the declared type {kind}: {_reason(error)}"
        ) from error
    return _nan_to_null(array)


_ARROW_TYPES = {
    "tinyint": pa.int8(),
    "smallint": pa.int16(),
    "int": pa.int32(),
    "bigint": pa.int64(),
    "float": pa.float32(),
    "double": pa.float64(),
    "string": pa.string(),
    "boolean": pa.bool_(),
    "binary": pa.binary(),
    "date": pa.date32(),
    "timestamp": pa.timestamp("us"),
}


@lru_cache(maxsize=256)
def _arrow_type(feature_type: str | None) -> pa.DataType | None:
    """The Arrow type of a feature type, None for one that has none here: a
    value of it keeps the type it comes with. The names of struct fields keep
    their case.

    Ported from type_systems._convert_offline_type_to_pyarrow_type.
    """
    if not feature_type:
        return None
    text = feature_type.strip()
    lower = text.lower()
    if lower in _ARROW_TYPES:
        return _ARROW_TYPES[lower]
    if lower.startswith("decimal"):
        precision, scale = decimal_precision_scale(lower)
        return (
            pa.decimal128(precision, scale) if precision <= 38 else pa.decimal256(precision, scale)
        )
    if lower.startswith("array<") and text.endswith(">"):
        element = _arrow_type(text[6:-1])
        return None if element is None else pa.list_(element)
    if lower.startswith("struct<") and text.endswith(">"):
        fields = []
        for part in _split_fields(text[7:-1]):
            name, _, kind = part.partition(":")
            field_type = _arrow_type(kind)
            if not name.strip() or field_type is None:
                return None
            fields.append(pa.field(name.strip(), field_type))
        return pa.struct(fields)
    return None


def _split_fields(content: str) -> list[str]:
    """The parts of `content` between the commas that are not inside the
    brackets of a nested type."""
    parts, depth, start = [], 0, 0
    for index, char in enumerate(content):
        if char in "<(":
            depth += 1
        elif char in ">)":
            depth -= 1
        elif char == "," and depth == 0:
            parts.append(content[start:index])
            start = index + 1
    parts.append(content[start:])
    return parts


def _plain(array: pa.Array | pa.ChunkedArray) -> pa.Array:
    if isinstance(array, pa.ChunkedArray):
        array = array.combine_chunks()
    return array.dictionary_decode() if pa.types.is_dictionary(array.type) else array


def _nan_to_null(array: pa.Array) -> pa.Array:
    if not pa.types.is_floating(array.type):
        return array
    nan = pc.is_nan(array)
    if not nan.true_count:
        return array
    return pc.if_else(nan, pa.scalar(None, array.type), array)


def _naive_microseconds(kind: pa.DataType) -> pa.DataType:
    """`kind` with each timestamp in it, also in a list or a struct, in
    microseconds and without a time zone."""
    if pa.types.is_timestamp(kind):
        return pa.timestamp("us")
    if pa.types.is_list(kind):
        return pa.list_(kind.value_field.with_type(_naive_microseconds(kind.value_type)))
    if pa.types.is_large_list(kind):
        return pa.large_list(kind.value_field.with_type(_naive_microseconds(kind.value_type)))
    if pa.types.is_struct(kind):
        return pa.struct([field.with_type(_naive_microseconds(field.type)) for field in kind])
    return kind


def _naive_time_stamps(array: pa.Array) -> pa.Array:
    """Timestamps as wall-clock time in UTC, in microseconds, without a zone,
    whatever unit and zone the data came with: a function that compares with
    a datetime, or reads the number, then gives the same for every read.
    Ported from arrow_udf._naive_time_stamps."""
    naive = _naive_microseconds(array.type)
    if naive == array.type:
        return array
    return array.cast(options=pc.CastOptions(target_type=naive, allow_time_truncate=True))


def _clean(array: pa.Array) -> pa.Array:
    return _naive_time_stamps(_nan_to_null(array))


def _cast(array: pa.Array, kind: pa.DataType | None) -> pa.Array:
    if kind is None or array.type == kind:
        return array
    if pa.types.is_decimal(kind) and pa.types.is_integer(array.type):
        # Arrow refuses to cast an integer to a decimal that cannot hold
        # every integer, also when it can hold these.
        array = array.cast(pa.decimal128(38, kind.scale))
    return array.cast(kind)


def _convert(values: list[Any], kind: pa.DataType | None) -> pa.Array:
    """The type is inferred first and then cast: built with the type given,
    `pa.array([1.5], pa.int64())` is `[1]`."""
    array = pa.array(values, from_pandas=True)
    if kind is None and pa.types.is_null(array.type):
        # NaN alone is a missing float and keeps the type of one.
        if any(isinstance(value, float) for value in values):
            return array.cast(pa.float64())
        return array
    return _cast(array, kind)


# Python types that Arrow infers to one type each, whatever the value.
_UNIFORM_TYPES = {bool, int, float, str, type(None)}


def _value_type(value: Any) -> Any:
    """What an array of this value alone has the type of: equal results mean
    equal Arrow types."""
    if isinstance(value, float):
        return float
    kind = type(value)
    return kind if kind in _UNIFORM_TYPES else pa.infer_type([value], from_pandas=True)


def _exact_as_floats(values: list[Any], kind: pa.DataType) -> bool:
    """Whether integers and floats converted together to the floating `kind`
    give what each gives alone: together they are inferred as doubles, while
    alone an integer that the type cannot hold exactly raises."""
    if not pa.types.is_floating(kind):
        return False
    # The integers that a half, single or double precision float holds exactly.
    limit = 2 ** {16: 11, 32: 24, 64: 53}[kind.bit_width]
    return all(isinstance(value, float) or -limit <= value <= limit for value in values)


def _from_values(values: list[Any], kind: pa.DataType | None) -> pa.Array:
    """An array of Python values, of type `kind` when one is given. A value
    is converted as it would be alone: the read of one feature vector gives
    what the read of a batch gives for it.

    Raises what Arrow raises for a value that does not fit the type, as 1.5
    does not fit an integer.

    Ported from arrow_udf._from_values.
    """

    def one_by_one() -> pa.Array:
        return pa.concat_arrays([_convert([value], kind) for value in values])

    present = [value for value in values if value is not None]
    kinds = {type(value) for value in present}
    if kind is not None and (
        (
            len(kinds) > 1
            # JSON gives a whole number of a double feature as an integer, and
            # converting value by value is a hundred times slower.
            and not (kinds <= {int, float} and _exact_as_floats(present, kind))
        )
        # Lists and dicts can hold such a mix inside.
        or (
            present
            and isinstance(present[0], (list, tuple, dict))
            and len({_value_type(value) for value in present}) > 1
        )
    ):
        # Inferred together they get a common type or none: an integer next
        # to a float becomes a float, and next to a boolean an error.
        return one_by_one()
    try:
        return _convert(values, kind)
    except (pa.ArrowException, TypeError, OverflowError):
        # Values that convert alone to one type can fail together, as a
        # datetime with a zone next to one without.
        if len(values) < 2 or kind is None:
            raise
        return one_by_one()
