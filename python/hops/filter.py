# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""Filters on features, and their combination with `&` and `|`."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date, datetime
from decimal import Decimal
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from hops.feature import Feature
    from hops.table import Table

Tables = Mapping[tuple[str, str], "Table"]

_NO_TRUTH = (
    "a filter is neither true nor false: combine filters with & and |, each in brackets, and not "
    "with `and`, `or`, `not` or a chained comparison such as 1 < feature < 3"
)


class Filter:
    """One condition on a feature.

    `value` is what the feature is compared with: a value, another `Feature`,
    None with EQUALS or NOT_EQUALS for IS NULL and IS NOT NULL, or for IN a list
    of values. It is kept as given and checked against the column's type when
    the query is resolved.
    """

    GE = "GREATER_THAN_OR_EQUAL"
    GT = "GREATER_THAN"
    NE = "NOT_EQUALS"
    EQ = "EQUALS"
    LE = "LESS_THAN_OR_EQUAL"
    LT = "LESS_THAN"
    IN = "IN"
    LK = "LIKE"
    CONDITIONS = (GE, GT, NE, EQ, LE, LT, IN, LK)

    def __init__(self, feature: Feature, condition: str, value: Any) -> None:
        if condition not in self.CONDITIONS:
            raise ValueError(
                f"unknown filter condition {condition!r}; expected one of "
                f"{', '.join(self.CONDITIONS)}"
            )
        self._feature = feature
        self._condition = condition
        self._value = value

    @property
    def feature(self) -> Feature:
        return self._feature

    @property
    def condition(self) -> str:
        return self._condition

    @property
    def value(self) -> Any:
        return self._value

    def __and__(self, other: Filter | Logic) -> Logic:
        if isinstance(other, Filter):
            return Logic._And(left_f=self, right_f=other)
        if isinstance(other, Logic):
            return Logic._And(left_f=self, right_l=other)
        raise TypeError(f"Operator `&` expected type `Filter` or `Logic`, got `{type(other)}`")

    def __or__(self, other: Filter | Logic) -> Logic:
        if isinstance(other, Filter):
            return Logic._Or(left_f=self, right_f=other)
        if isinstance(other, Logic):
            return Logic._Or(left_f=self, right_l=other)
        raise TypeError(f"Operator `|` expected type `Filter` or `Logic`, got `{type(other)}`")

    def to_dict(self) -> dict[str, Any]:
        """A JSON document of the filter. Raises TypeError for a value that has
        no JSON form here: anything but None, bool, int, float, str, `Decimal`,
        `date`, `datetime`, `Feature`, their numpy and pandas counterparts, and
        lists of those."""
        return {
            "feature": self._feature.to_dict(),
            "condition": self._condition,
            "value": _encode_value(self._value),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any], tables: Tables | None = None) -> Filter:
        from hops.feature import Feature

        return cls(
            Feature.from_dict(value["feature"], tables),
            value["condition"],
            _decode_value(value.get("value"), tables),
        )

    def __repr__(self) -> str:
        return f"Filter({self._feature!r}, {self._condition!r}, {self._value!r})"

    def __bool__(self) -> bool:
        raise TypeError(_NO_TRUTH)


class Logic:
    """Two filters, or trees of them, combined with AND or OR; or one filter
    alone (SINGLE), held in `left_f`. Each side is either a `Filter` or a
    `Logic`, never both."""

    AND = "AND"
    OR = "OR"
    SINGLE = "SINGLE"

    def __init__(
        self,
        type: str,
        left_f: Filter | None = None,
        right_f: Filter | None = None,
        left_l: Logic | None = None,
        right_l: Logic | None = None,
    ) -> None:
        self._type = type
        self._left_f = left_f
        self._right_f = right_f
        self._left_l = left_l
        self._right_l = right_l

    @classmethod
    def _And(
        cls,
        left_f: Filter | None = None,
        right_f: Filter | None = None,
        left_l: Logic | None = None,
        right_l: Logic | None = None,
    ) -> Logic:
        return cls(cls.AND, left_f, right_f, left_l, right_l)

    @classmethod
    def _Or(
        cls,
        left_f: Filter | None = None,
        right_f: Filter | None = None,
        left_l: Logic | None = None,
        right_l: Logic | None = None,
    ) -> Logic:
        return cls(cls.OR, left_f, right_f, left_l, right_l)

    @classmethod
    def _Single(cls, left_f: Filter) -> Logic:
        return cls(cls.SINGLE, left_f)

    @property
    def type(self) -> str:
        return self._type

    def get_left_filter_or_logic(self) -> Filter | Logic | None:
        return self._left_f if self._left_f is not None else self._left_l

    def get_right_filter_or_logic(self) -> Filter | Logic | None:
        return self._right_f if self._right_f is not None else self._right_l

    def __bool__(self) -> bool:
        raise TypeError(_NO_TRUTH)

    def __and__(self, other: Filter | Logic) -> Logic:
        if isinstance(other, Filter):
            return Logic._And(left_l=self, right_f=other)
        if isinstance(other, Logic):
            return Logic._And(left_l=self, right_l=other)
        raise TypeError(f"Operator `&` expected type `Filter` or `Logic`, got `{type(other)}`")

    def __or__(self, other: Filter | Logic) -> Logic:
        if isinstance(other, Filter):
            return Logic._Or(left_l=self, right_f=other)
        if isinstance(other, Logic):
            return Logic._Or(left_l=self, right_l=other)
        raise TypeError(f"Operator `|` expected type `Filter` or `Logic`, got `{type(other)}`")

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self._type,
            "leftFilter": None if self._left_f is None else self._left_f.to_dict(),
            "rightFilter": None if self._right_f is None else self._right_f.to_dict(),
            "leftLogic": None if self._left_l is None else self._left_l.to_dict(),
            "rightLogic": None if self._right_l is None else self._right_l.to_dict(),
        }

    @classmethod
    def from_dict(
        cls, value: Mapping[str, Any] | None, tables: Tables | None = None
    ) -> Logic | None:
        if value is None:
            return None

        def filter_of(key: str) -> Filter | None:
            part = value.get(key)
            return None if part is None else Filter.from_dict(part, tables)

        return cls(
            value["type"],
            left_f=filter_of("leftFilter"),
            right_f=filter_of("rightFilter"),
            left_l=Logic.from_dict(value.get("leftLogic"), tables),
            right_l=Logic.from_dict(value.get("rightLogic"), tables),
        )

    def __repr__(self) -> str:
        return (
            f"Logic({self._type!r}, {self._left_f!r}, {self._right_f!r}, "
            f"{self._left_l!r}, {self._right_l!r})"
        )


# A value that JSON has no type for is written as an object with one key that
# names its type, so that it reads back as the same Python value.
def _encode_value(value: Any) -> Any:
    from hops.feature import Feature
    from hops.sql.literals import plain_value

    if isinstance(value, Feature):
        return {"feature": value.to_dict()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_encode_value(item) for item in value]
    if value is None:
        return None
    value = plain_value(value)
    if isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Decimal):
        return {"decimal": str(value)}
    if isinstance(value, datetime):
        return {"timestamp": value.isoformat()}
    if isinstance(value, date):
        return {"date": value.isoformat()}
    raise TypeError(f"a filter value of type {type(value).__name__} cannot be saved")


def _decode_value(value: Any, tables: Tables | None) -> Any:
    from hops.feature import Feature

    if isinstance(value, list):
        return [_decode_value(item, tables) for item in value]
    if isinstance(value, Mapping):
        if "feature" in value:
            return Feature.from_dict(value["feature"], tables)
        if "decimal" in value:
            return Decimal(value["decimal"])
        if "timestamp" in value:
            return datetime.fromisoformat(value["timestamp"])
        if "date" in value:
            return date.fromisoformat(value["date"])
        raise ValueError(f"cannot read the filter value {dict(value)!r}")
    return value
