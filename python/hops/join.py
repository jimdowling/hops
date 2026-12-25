# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""A join of one query onto another."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from hops.errors import JoinKeyConflictError, JoinPrefixError, UnsupportedJoinTypeError
from hops.feature import Feature

if TYPE_CHECKING:
    from hops.filter import Tables
    from hops.query import Query

# The backend's grammar for names (FeaturestoreConstants.FEATURESTORE_REGEX)
# with upper case allowed, since RonDB column names can have it.
_PREFIX = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,62}")


def check_prefix(prefix: str | None) -> str | None:
    """`prefix` if it can start an output name, None for an empty one. Raises
    `JoinPrefixError` otherwise. Ported from QueryController.validateJoinPrefix."""
    if not prefix:
        return None
    if not isinstance(prefix, str) or not _PREFIX.fullmatch(prefix):
        raise JoinPrefixError(
            f"join prefix {prefix!r} must be a letter or underscore followed by letters, "
            "digits and underscores, 63 characters at most"
        )
    return prefix


def _names(features: Sequence[str | Feature] | str | Feature | None) -> list[str]:
    if features is None:
        return []
    if isinstance(features, (str, Feature)):
        features = [features]
    names = []
    for feature in features:
        if isinstance(feature, Feature):
            names.append(feature.name)
        elif isinstance(feature, str):
            names.append(feature)
        else:
            raise TypeError(f"a join key is a feature name or a Feature, got {feature!r}")
    return names


class Join:
    """The right side of a join: the query joined in, the keys, the type and
    the prefix of its output names.

    The keys are column names: `on` for names both tables have, or `left_on`
    and `right_on` pair by pair. With none of them the join is on the primary
    key columns the two tables share. Whether the names exist is checked when
    the query is resolved.

    Raises `UnsupportedJoinTypeError` for a type other than inner and left,
    `JoinPrefixError` for a prefix that is not a valid start of a name, and
    `JoinKeyConflictError` for `on` together with `left_on` or `right_on`.
    """

    INNER = "INNER"
    LEFT = "LEFT"

    def __init__(
        self,
        query: Query,
        on: Sequence[str | Feature] | None = None,
        left_on: Sequence[str | Feature] | None = None,
        right_on: Sequence[str | Feature] | None = None,
        join_type: str | None = None,
        prefix: str | None = None,
    ) -> None:
        join_type = (join_type or self.LEFT).upper()
        if join_type not in (self.INNER, self.LEFT):
            raise UnsupportedJoinTypeError(
                f"a {join_type} join is not supported; use an inner or a left join"
            )
        self._query = query
        self._on = _names(on)
        self._left_on = _names(left_on)
        self._right_on = _names(right_on)
        if self._on and (self._left_on or self._right_on):
            # The backend takes `on` and drops the other two without a word.
            raise JoinKeyConflictError(
                "give the join keys with on, or with left_on and right_on, not both"
            )
        self._join_type = join_type
        self._prefix = check_prefix(prefix)

    @property
    def query(self) -> Query:
        return self._query

    @property
    def on(self) -> list[str]:
        return self._on

    @property
    def left_on(self) -> list[str]:
        return self._left_on

    @property
    def right_on(self) -> list[str]:
        return self._right_on

    @property
    def join_type(self) -> str:
        return self._join_type

    @property
    def prefix(self) -> str | None:
        return self._prefix

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self._query.to_dict(),
            "on": list(self._on),
            "leftOn": list(self._left_on),
            "rightOn": list(self._right_on),
            "type": self._join_type,
            "prefix": self._prefix,
        }

    @classmethod
    def _from_dict(cls, value: Mapping[str, Any], tables: Tables) -> Join:
        from hops.query import Query

        return cls(
            Query._from_dict(value["query"], tables),
            on=value.get("on"),
            left_on=value.get("leftOn"),
            right_on=value.get("rightOn"),
            join_type=value.get("type"),
            prefix=value.get("prefix"),
        )

    def __repr__(self) -> str:
        return f"Join({self._query!r}, {self._join_type}, prefix={self._prefix!r})"
