# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""Prints the filter tree of `hops.sql.model` as a condition.

Ported from FilterController.generateFilterLogicNode and generateFilterNode.
The parentheses are the ones the backend's unparser writes, so that a tree
prints as the backend prints it: none around an AND under an OR or around the
left side of a chain, one pair around an OR under an AND and around the right
side of a chain of one operator.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

from hops.sql.dialect import Dialect
from hops.sql.model import (
    AND,
    OR,
    SQL_OPERATORS,
    BoolOp,
    ColumnComparison,
    ColumnRef,
    Comparison,
    FilterNode,
    InList,
    NullTest,
)

# Left and right binding strength of the two operators, as Calcite has them.
_STRENGTH = {AND: (24, 25), OR: (22, 23)}
# A condition printed as the left side of an AND gets parentheses when it is an OR.
UNDER_AND = _STRENGTH[AND][0]
# And a condition printed as its right side when it is an OR or an AND.
AFTER_AND = _STRENGTH[AND][1]

ColumnPrinter = Callable[[ColumnRef], str]


def render(
    node: FilterNode,
    dialect: Dialect,
    column: ColumnPrinter,
    left: int = 0,
    right: int = 0,
) -> str:
    """`node` as a condition. `column` prints a column reference. `left` and
    `right` are the binding strengths of what stands on either side, 0 for
    nothing."""
    if isinstance(node, BoolOp):
        return _binary(
            node.op,
            lambda lo, hi: render(node.left, dialect, column, lo, hi),
            lambda lo, hi: render(node.right, dialect, column, lo, hi),
            left,
            right,
        )
    if isinstance(node, InList) and node.or_null:
        return _binary(
            OR,
            lambda lo, hi: _condition(InList(node.column, node.values), dialect, column),
            lambda lo, hi: _condition(NullTest(node.column), dialect, column),
            left,
            right,
        )
    return _condition(node, dialect, column)


def _binary(
    op: str,
    print_left: Callable[[int, int], str],
    print_right: Callable[[int, int], str],
    left: int,
    right: int,
) -> str:
    """Ported from Calcite's SqlCall.unparse and SqlUtil.unparseBinarySyntax."""
    op_left, op_right = _STRENGTH[op]
    if left > op_left or (op_right <= right and right != 0):
        return "(" + _binary(op, print_left, print_right, 0, 0) + ")"
    return f"{print_left(left, op_left)} {op} {print_right(op_right, right)}"


def _condition(node: FilterNode, dialect: Dialect, column: ColumnPrinter) -> str:
    name = column(node.column)
    if isinstance(node, NullTest):
        return f"{name} IS NULL" if node.is_null else f"{name} IS NOT NULL"
    if isinstance(node, InList):
        values = ", ".join(dialect.literal(value, node.column.type) for value in node.values)
        return f"{name} IN ({values})"
    if isinstance(node, ColumnComparison):
        return f"{name} {SQL_OPERATORS[node.condition]} {column(node.other)}"
    if isinstance(node, Comparison):
        value = dialect.literal(node.value, node.column.type)
        if node.condition == "LIKE":
            return dialect.like(name, value)
        return f"{name} {SQL_OPERATORS[node.condition]} {value}"
    raise TypeError(f"not a filter condition: {node!r}")


def right_nested(parts: Iterable[FilterNode | None]) -> FilterNode | None:
    """The parts that are not None combined with AND, each with all that
    follow it: `a AND (b AND c)`. This is the grouping of
    FilterController.buildFilterNode, which the printed parentheses show."""
    result: FilterNode | None = None
    for part in reversed([part for part in parts if part is not None]):
        result = part if result is None else BoolOp(AND, part, result)
    return result
