# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""Tables and feature views on RonDB, through its REST server."""

from hops.connection import Connection, connect
from hops.errors import (
    AuthError,
    ConflictError,
    NotFoundError,
    RonDBError,
    UnavailableError,
    UnknownOutcomeError,
)
from hops.feature import Feature
from hops.feature_view import FeatureView
from hops.filter import Filter, Logic
from hops.join import Join
from hops.offline import TableOffline, offline
from hops.query import Query
from hops.schema import Column, ColumnType, Index, Ring, TableSchema
from hops.table import Table
from hops.udf import TransformationStatistics, udf

__version__ = "5.5.0"

__all__ = [
    "AuthError",
    "Column",
    "ColumnType",
    "ConflictError",
    "Connection",
    "Feature",
    "FeatureView",
    "Filter",
    "Index",
    "Join",
    "Logic",
    "NotFoundError",
    "Query",
    "Ring",
    "RonDBError",
    "Table",
    "TableOffline",
    "TableSchema",
    "TransformationStatistics",
    "UnavailableError",
    "UnknownOutcomeError",
    "__version__",
    "connect",
    "offline",
    "udf",
]
