# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""The data of the feature store benchmark and the replies it expects.

Every value is computed from the number of its row, so each system under test holds the same
rows and any reply can be checked without reading another store.

`customer_features` has one row per customer: the key `customer_id` and 64 features, 40
doubles, 16 integers and 8 strings of 16 to 32 ASCII characters. `events` has
`EVENTS_PER_ENTITY` rows for each of the first `ENTITIES` customers, one a minute back from
`NEWEST`, with the key `(customer_id, ts)`. Times are UTC without a zone.

Doubles have at most three decimals and amounts are multiples of a quarter, so that a value
survives being printed and read, and the sum of amounts is exact in any order.
"""

from __future__ import annotations

import math
import random
from collections.abc import Iterator, Sequence
from datetime import datetime, timedelta, timezone
from typing import Any

CUSTOMERS = 1_000_000
ENTITIES = 2_000
EVENTS_PER_ENTITY = 10_000
NEWEST = datetime(2026, 12, 1)

KEY = "customer_id"
DOUBLES = tuple(f"f_d{n:02d}" for n in range(40))
INTEGERS = tuple(f"f_i{n:02d}" for n in range(16))
STRINGS = tuple(f"f_s{n:02d}" for n in range(8))
FEATURES = (*DOUBLES, *INTEGERS, *STRINGS)

# Column names with their types, in table order: `bigint`, `double`, `int`, `varchar(n)` and
# `timestamp(3)`, which a loader writes as its store spells them.
CUSTOMER_COLUMNS = {
    KEY: "bigint",
    **dict.fromkeys(DOUBLES, "double"),
    **dict.fromkeys(INTEGERS, "bigint"),
    **dict.fromkeys(STRINGS, "varchar(32)"),
}
EVENT_COLUMNS = {
    KEY: "bigint",
    "ts": "timestamp(3)",
    "amount": "double",
    "quantity": "int",
    "merchant_id": "int",
    "category": "varchar(16)",
}
EVENT_KEY = (KEY, "ts")
LATEST_COLUMNS = ("ts", "amount", "quantity", "category")
# The filter of a share of the events, by its percent: `merchant_id` below this. The
# merchants are uniform in 0 to 4,999.
MERCHANT_BELOW = {1: 50, 10: 500, 50: 2500}

# The features a projection reads, by their number. 16 has the proportion of the whole row;
# 4 is the closest to it that has every type.
COLUMNS = {
    4: (DOUBLES[0], DOUBLES[20], INTEGERS[0], STRINGS[0]),
    16: (*DOUBLES[::4], *INTEGERS[::4], *STRINGS[::4]),
    64: FEATURES,
}

CATEGORIES = (
    "grocery",
    "fuel",
    "restaurant",
    "travel",
    "electronics",
    "clothing",
    "health",
    "entertainment",
    "utilities",
    "other",
)

_MASK = 0xFFFFFFFF
_UNIQUE = random.SystemRandom()
_POSITION = {name: position for position, name in enumerate(CUSTOMER_COLUMNS)}


def _mix(a: int, b: int) -> int:
    """32 bits that depend on every bit of `a` and `b`, the same on every platform."""
    x = (a * 0x9E3779B1 + b * 0x85EBCA77 + 0x165667B1) & _MASK
    x ^= x >> 15
    x = (x * 0x2C1B3C6D) & _MASK
    x ^= x >> 12
    x = (x * 0x297A2D39) & _MASK
    return x ^ (x >> 15)


def customer_row(i: int) -> tuple[Any, ...]:
    """Row `i` of `customer_features`, in the order of `CUSTOMER_COLUMNS`."""
    row: list[Any] = [i]
    row.extend((_mix(i, c) % 2_000_001 - 1_000_000) / 1000 for c in range(40))
    # Within the integers a double holds exactly, for clients that read JSON numbers.
    row.extend(_mix(i, c) * 1_000_003 - 2**51 for c in range(40, 56))
    for c in range(56, 64):
        text = "".join(f"{_mix(i, c * 4 + part):08x}" for part in range(4))
        row.append(text[: 16 + _mix(i, c) % 17])
    return tuple(row)


def event_row(i: int, j: int) -> tuple[Any, ...]:
    """Event `j` of entity `i`, in the order of `EVENT_COLUMNS`. Event 0 is the newest."""
    seed = i * EVENTS_PER_ENTITY + j
    return (
        i,
        NEWEST - timedelta(minutes=j),
        (_mix(seed, 1) % 40_000) / 4,
        1 + _mix(seed, 2) % 20,
        _mix(seed, 3) % 5_000,
        CATEGORIES[_mix(seed, 4) % len(CATEGORIES)],
    )


def new_events(rng: random.Random, count: int) -> list[dict[str, Any]]:
    """Events of now for random customers, with a random `event_id` that no other call
    gives, whatever the seed of `rng`."""
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    now = now.replace(microsecond=now.microsecond // 1000 * 1000)
    return [
        {
            KEY: rng.randrange(CUSTOMERS),
            "ts": now,
            "event_id": _UNIQUE.getrandbits(63),
            "amount": rng.randrange(40_000) / 4,
            "quantity": 1 + rng.randrange(20),
            "merchant_id": rng.randrange(5_000),
            "category": rng.choice(CATEGORIES),
        }
        for _ in range(count)
    ]


def bound(n: int) -> datetime:
    """The time from which on an entity has exactly its newest `n` events."""
    return NEWEST - timedelta(minutes=n - 1)


def customer_rows(start: int = 0, stop: int = CUSTOMERS) -> Iterator[tuple[Any, ...]]:
    """The rows `start` up to `stop` of `customer_features`, for a loader."""
    return (customer_row(i) for i in range(start, stop))


def event_rows(start: int = 0, stop: int = ENTITIES) -> Iterator[tuple[Any, ...]]:
    """The events of the entities `start` up to `stop`, each entity's oldest first: in the
    order of the primary key."""
    for i in range(start, stop):
        for j in range(EVENTS_PER_ENTITY - 1, -1, -1):
            yield event_row(i, j)


def expected_vectors(keys: Sequence[int], columns: Sequence[str]) -> list[tuple[Any, ...]]:
    """What `Backend.vectors` returns."""
    positions = [_POSITION[name] for name in columns]
    rows = []
    for key in keys:
        row = customer_row(key)
        rows.append(tuple(row[position] for position in positions))
    return rows


def expected_latest(key: int, n: int) -> list[tuple[Any, ...]]:
    """What `Backend.latest` returns."""
    rows = []
    for j in range(n):
        _, ts, amount, quantity, _, category = event_row(key, j)
        rows.append((ts, amount, quantity, category))
    return rows


def expected_aggregate(key: int, n: int) -> tuple[Any, ...]:
    """What `Backend.aggregate` returns."""
    events = [event_row(key, j) for j in range(n)]
    amounts = [event[2] for event in events]
    total = math.fsum(amounts)
    return (
        n,
        total,
        min(amounts),
        max(amounts),
        total / n,
        sum(event[3] for event in events),
    )


def expected_filter_aggregate(key: int, n: int, pct: int) -> tuple[Any, ...]:
    """What `Backend.filter_aggregate` returns."""
    below = MERCHANT_BELOW[pct]
    events = [event for event in (event_row(key, j) for j in range(n)) if event[4] < below]
    if not events:
        return (0, 0.0, None, None, None, 0)
    amounts = [event[2] for event in events]
    total = math.fsum(amounts)
    return (
        len(events),
        total,
        min(amounts),
        max(amounts),
        total / len(events),
        sum(event[3] for event in events),
    )


def expected_filter_latest(key: int, pct: int, n: int = 100) -> list[tuple[Any, ...]]:
    """What `Backend.filter_latest` returns."""
    below = MERCHANT_BELOW[pct]
    rows: list[tuple[Any, ...]] = []
    for j in range(EVENTS_PER_ENTITY):
        _, ts, amount, quantity, merchant, category = event_row(key, j)
        if merchant < below:
            rows.append((ts, amount, quantity, category))
            if len(rows) == n:
                break
    return rows


def difference(reply: Any, expected: Any) -> str | None:
    """Where a reply differs from the expected one, None when it does not.

    Rows are compared in order and values by `==`, so 2 equals 2.0 and a list a tuple of
    the same values; two floats may differ in their last digits, as an average computed by
    another division does.
    """
    if isinstance(expected, (list, tuple)):
        if not isinstance(reply, (list, tuple)):
            return f"got a {type(reply).__name__} where {len(expected)} values were expected"
        if len(reply) != len(expected):
            return f"got {len(reply)} values where {len(expected)} were expected"
        for position, (got, wanted) in enumerate(zip(reply, expected)):
            found = difference(got, wanted)
            if found is not None:
                return f"at {position}: {found}"
        return None
    if isinstance(expected, float) and isinstance(reply, float):
        same = math.isclose(reply, expected, rel_tol=1e-12, abs_tol=1e-12)
    else:
        same = reply == expected
    return None if same else f"got {reply!r} where {expected!r} was expected"
