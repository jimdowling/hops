# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""Errors raised by the client."""

import sys
import warnings
from typing import Any


class RonDBError(Exception):
    """A request failed. `status` is the HTTP status, 0 if there was none."""

    def __init__(self, status: int, message: str):
        super().__init__(f"{status}: {message}" if status else message)
        self.status = status
        self.message = message
        # For a write of several rows of which some failed: (position, status)
        # of each failed row. Empty when the request failed as a whole.
        self.failed: list[tuple[int, int]] = []

    # An exception is pickled as its class and `args`, which hold only the text.
    def __reduce__(self) -> tuple[Any, ...]:
        return type(self), (self.status, self.message), self.__dict__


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
    """A write was sent and no answer came back, or its answer cannot be read.

    The write may or may not have been applied. The client does not send it
    again: read the rows to find out.
    """


class FeatureViewError(ValueError):
    """A feature view cannot be made as asked: a role names something that is
    not a feature of its query, or the view cannot be served."""


class SnapshotError(FeatureViewError):
    """A training dataset version cannot be read again: a snapshot of one of
    its tables is not there any more."""


class VersionWarning(Warning):
    """A version was not given and one was chosen."""


def warn_version(message: str) -> None:
    """Warns at the line that called into the library, which is at a different
    depth for each way a version is chosen."""
    level = 2
    frame = sys._getframe(1)
    while frame is not None and frame.f_globals.get("__name__", "").startswith("hops."):
        frame = frame.f_back
        level += 1
    warnings.warn(message, VersionWarning, stacklevel=level)


class NotSupportedError(NotImplementedError):
    """Something the Hopsworks feature view API has and this library does not."""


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


class JoinKeyConflictError(QueryError):
    """A join gives `on` together with `left_on` or `right_on`."""


class JoinKeyRepeatedError(QueryError):
    """The join keys name one column of the joined table twice."""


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
    """A filter written on one table's query reads columns of another table
    that is collected or aggregated, whose rows are folded before that filter
    applies."""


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


class HistoryTtlEmptyError(PushdownShapeError):
    """A collected or aggregated table has a time-to-live of zero seconds or
    less, which leaves its history empty for every row it is joined to."""


class HistoryTtlEventTimeTypeError(PushdownShapeError):
    """The time-to-live of a collected or aggregated table is counted back from
    the event time of each row it is joined to, and one of the two event time
    columns has a type that cannot be counted in: an aggregate needs
    timestamps, a collect timestamps or dates."""


class HistoryTtlColumnError(PushdownShapeError):
    """The time-to-live of a collected or aggregated table is on a column
    other than its event time. A point-in-time read tells the rows RonDB had
    expired at a row's time by their event time only."""

    code = None


class WindowedAggregateEventTimeTypeError(PushdownShapeError):
    """An aggregate with a window or a time-to-live is joined to a root whose
    event time is not a timestamp, so the window has no bound at the root
    row's time."""


class UnservableError(QueryError):
    """The query of a feature view cannot be read online as it is written. The
    classes under this one say why. Offline reads are not affected."""


class OnlineFilterError(UnservableError):
    """A filter on a collected or aggregated table cannot be part of its online
    statement, which would then fold rows the filter excludes."""

    code = "COLLECT_UNSUPPORTED_ONLINE_FILTER"


class FilterUnderOrError(OnlineFilterError):
    """A condition on a collected or aggregated table is an operand of an OR."""


class FilterComparesColumnsError(OnlineFilterError):
    """A condition on a collected or aggregated table compares two columns."""


class FilterNotRenderableError(OnlineFilterError):
    """A condition on a collected or aggregated table is not a comparison with
    a number, a date or a time: a list of values, a test for NULL, or a
    comparison with a boolean."""


class StringFilterOnlineError(OnlineFilterError):
    """A condition on a collected or aggregated table compares a string column.
    RonSQL compares strings by the collation of the column and the offline
    engines by their characters, so the two reads could fold different rows.

    The backend raises nothing for this rule: it leaves the RonSQL statement
    out and its client then refuses to serve the view over REST."""

    code = None


class GroupedStatementError(QueryError):
    """One statement cannot read a batch of entities: the key has more than one
    column, or a selected feature has the name of the key column that tells the
    rows of the entities apart. A view is not refused for it: its batches are
    read with one statement per entity."""


class MixedJoinSubtreeError(UnservableError):
    """The joins under a joined table are a mix of inner and left joins. One
    statement per chain of joins cannot drop the whole row when an inner join
    in another chain finds nothing."""


class PartialKeyHopError(UnservableError):
    """A join under a joined table does not cover the primary key of its
    table, so a row could find many rows instead of one."""

    code = "JOIN_ON_PARTIAL_PRIMARY_KEY"


class CrossDatabaseStatementError(UnservableError):
    """The tables joined under a joined table are in more than one database. A
    RonSQL statement reads one."""


class CollectNoOrderedIndexError(UnservableError):
    """The table of a collect has no ordered index on its entity key followed
    by the order column, which is what finds the most recent rows of an entity
    without reading all of them."""

    code = "COLLECT_NO_SERVABLE_INDEX"


class UnservableKeyError(UnservableError):
    """The key of a table cannot be given to an online read: a key column has a
    type without a literal, or the table's keys are not serving keys of the
    view."""


class EntryError(ValueError):
    """The entry of an online read does not fit the serving keys of the feature
    view: a name that is no serving key, some but not all key columns of one
    table, a missing key, or a value that is not of the key's type."""


class MissingFeaturesError(LookupError):
    """An online read without `allow_missing` found no row for some features."""


class TransformationError(FeatureViewError):
    """A transformation function is defined, attached to a feature view or
    used in a way that cannot work: an input no read can give, statistics that
    are not fitted, a result that is not what the function declares."""
