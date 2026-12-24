# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""Errors raised by the client."""


class RonDBError(Exception):
    """A request failed. `status` is the HTTP status, 0 if there was none."""

    def __init__(self, status: int, message: str):
        super().__init__(f"{status}: {message}" if status else message)
        self.status = status
        self.message = message
        # For a write of several rows of which some failed: (position, status)
        # of each failed row. Empty when the request failed as a whole.
        self.failed: list[tuple[int, int]] = []


class AuthError(RonDBError):
    """The login was refused, or the user lacks a privilege the request needs.

    The server does not say which, and does not say whether a table exists.
    """


class ConflictError(RonDBError):
    """A row to insert exists already."""


class NotFoundError(RonDBError):
    """A row to update or delete does not exist."""


class UnavailableError(RonDBError):
    """The server cannot serve the request now; it is safe to try again later.

    Also raised after too many failed logins (status 429).
    """


class UnknownOutcomeError(RonDBError):
    """A write was sent and no answer came back.

    The write may or may not have been applied. The client does not send it
    again: read the rows to find out.
    """


class FeatureViewError(ValueError):
    """A feature view cannot be made as asked: a role names something that is
    not a feature of its query, or the view cannot be served."""


class QueryError(ValueError):
    """A query cannot be turned into statements: a name does not resolve, a
    value does not fit its column, or the shape is one no read computes.

    `code` names the error the Hopsworks backend raises for the same rule, as
    its exported test cases spell it. It is None for a rule the backend does
    not have.
    """

    code: str | None = None


class FeatureNotFoundError(QueryError):
    """A selected, joined or filtered feature is not a column of its table, or
    its table is not part of the query."""

    code = "FEATURE_DOES_NOT_EXIST"


class AmbiguousFeatureError(QueryError):
    """A feature name matches columns of more than one table of the query."""


class UnsupportedJoinTypeError(QueryError):
    """The join type is not inner or left."""


class JoinPrefixError(QueryError):
    """A join prefix is not a letter or underscore followed by letters, digits
    and underscores, 63 characters at most."""

    code = "ILLEGAL_PREFIX_NAME"


class NoJoinKeysError(QueryError):
    """A join names no keys and the two tables share no primary key column."""

    code = "NO_PK_JOINING_KEYS"


class JoinKeyCountError(QueryError):
    """`left_on` and `right_on` differ in length."""

    code = "LEFT_RIGHT_ON_DIFF_SIZES"


class JoinKeyNotPrimaryKeyError(QueryError):
    """A join key on the right side is not part of that table's primary key."""

    code = "FOREIGN_KEY_NOT_PRIMARY_KEY"


class JoinKeyPartialPrimaryKeyError(QueryError):
    """The join keys leave out a primary key column of the right table."""

    code = "JOIN_ON_PARTIAL_PRIMARY_KEY"


class OutputNameCollisionError(QueryError):
    """Two features of the query end up with the same output name."""


class FilterError(QueryError):
    """A filter is malformed, or compares in a way its column does not allow."""

    code = "ILLEGAL_FILTER_ARGUMENTS"


class LiteralError(QueryError):
    """A value cannot be written as a literal of its column's type."""


class IdentifierError(QueryError):
    """A name cannot be written as a quoted identifier."""


class CollectError(QueryError):
    """A `collect` is refused."""


class CollectInvalidNError(CollectError):
    """N is not a positive integer."""

    code = "COLLECT_INVALID_N"


class CollectTooLargeError(CollectError):
    """N is above `hops.validate.MAX_COLLECT_N`."""

    code = "COLLECT_N_TOO_LARGE"


class CollectTooWideError(CollectError):
    """N times the number of selected features is above
    `hops.validate.MAX_COLLECT_CELLS`."""

    code = "COLLECT_TOO_WIDE"


class CollectNoOrderByError(CollectError):
    """No order column was given and the table has no event time."""

    code = "COLLECT_NO_ORDER_BY"


class CollectOrderByNotFoundError(CollectError):
    """The order column is not a column of the table."""

    code = "COLLECT_NO_SERVABLE_INDEX"


class CollectNoValueFeaturesError(CollectError):
    """Only key columns and the order column are selected: nothing to collect."""

    code = "COLLECT_INVALID_N"


class CollectComplexTypeError(CollectError):
    """A selected value column has a type that cannot be a field of the
    collected rows."""

    code = "COLLECT_INVALID_N"


class CollectKeyLayoutError(CollectError):
    """The order column is not the last primary key column, after at least one
    entity key column, so the table keeps no history per entity."""

    code = "COLLECT_NO_SERVABLE_INDEX"


class AggregateError(QueryError):
    """An `aggregate` is refused."""

    code = "AGGREGATE_INVALID"


class AggregateWithCollectError(AggregateError):
    """The same query node has a collect and an aggregate."""

    code = "AGGREGATE_WITH_COLLECT"


class AggregateNoFunctionsError(AggregateError):
    """A key of the aggregation has no functions."""


class AggregateFunctionError(AggregateError):
    """A function is unknown, or not allowed for its key: `*` takes `count`, a
    list of features `greatest` and `least`, one feature the other five."""


class AggregateKeyError(AggregateError):
    """A key with a comma lists fewer than two features."""


class AggregateFeatureNotFoundError(AggregateError):
    """An aggregated feature is not a column of the table."""


class AggregateTypeError(AggregateError):
    """The function does not apply to the column's type: `sum` and `avg` need
    a number, `min` and `max` a type that orders."""


class AggregateOperandTypeError(AggregateError):
    """An operand of `greatest` or `least` is not an integer column."""


class AggregateDuplicateOutputError(AggregateError):
    """Two outputs of the aggregation have the same name."""


class AggregateUncoveredFeatureError(AggregateError):
    """A selected feature that is not a key has no aggregation function."""


class AggregateWindowError(AggregateError):
    """The window is not a positive whole number of seconds."""


class AggregateWindowTooLongError(AggregateError):
    """The window is above `hops.validate.MAX_AGGREGATE_WINDOW_SECONDS`."""


class AggregateWindowEventTimeTypeError(AggregateError):
    """A window needs an event time column of type timestamp."""


class AggregateWindowExceedsTtlError(AggregateError):
    """The window is longer than the table keeps its rows."""

    code = "AGGREGATE_WINDOW_EXCEEDS_TTL"


class AggregateNoEventTimeError(AggregateError):
    """The table declares no event time, so its rows have no order to
    aggregate a history by."""


class AggregateKeyLayoutError(AggregateError):
    """The event time is not the last primary key column, after at least one
    entity key column, so the table keeps no history per entity."""


class PushdownShapeError(QueryError):
    """A collect or aggregate sits in a query shape no read computes."""

    code = "PUSHDOWN_PIT_UNSUPPORTED"


class NestedHistoryError(PushdownShapeError):
    """A collect or aggregate is under a nested join, or has joins of its own
    while it is joined to the root."""


class HistoryJoinKeyError(PushdownShapeError):
    """A collected or aggregated table is joined on a column outside its
    primary key."""


class HistorySiblingWithoutEventTimeError(PushdownShapeError):
    """A table joined beside a collect or aggregate has no event time, which
    turns point-in-time joins off for the query."""


class MixedHistoryFilterError(PushdownShapeError):
    """One condition combines columns of a collected or aggregated table with
    columns of another table."""


class FilterOnHistoryColumnsError(PushdownShapeError):
    """The root's filter reads columns of a joined collect or aggregate, whose
    rows are folded before that filter applies."""


class HistoryFilterForeignColumnsError(PushdownShapeError):
    """The filter of a joined collect or aggregate reads columns of another
    table, in a point-in-time query."""


class HistoryRootJoinKeyError(PushdownShapeError):
    """A collected or aggregated root is joined on a column outside its entity
    key, in a query that is not point-in-time."""


class CollectOrderNotEventTimeError(PushdownShapeError):
    """A collect in a point-in-time query orders by a column other than the
    table's event time."""


class HistoryRootWithNestedJoinsError(PushdownShapeError):
    """A collected or aggregated root has nested joins, in a point-in-time
    query."""


class WindowedAggregateWithHistoryRootError(PushdownShapeError):
    """An aggregate with a window or a time-to-live is joined to a collected or
    aggregated root, in a point-in-time query."""
