# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""The connection to RonDB's REST server."""

from __future__ import annotations

import copy
import importlib
import ipaddress
import json
import os
import uuid
import warnings
import weakref
from collections.abc import Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import pyarrow as pa

from hops._table_io import _arrow, column_spec, scan_body
from hops._unsupported import refuse
from hops.errors import (
    AuthError,
    FeatureViewError,
    NotSupportedError,
    RonDBError,
    warn_version,
)
from hops.registry import Registry, Taken
from hops.schema import ColumnType, TableSchema
from hops.table import Table

if TYPE_CHECKING:
    from typing_extensions import Self

    from hops.feature_view import FeatureView
    from hops.offline import Offline
    from hops.query import Query
    from hops.transformation import TransformationFunction
    from hops.udf import Udf

API_VERSION = "0.1.0"

_open: weakref.WeakSet[Connection] = weakref.WeakSet()


def _reopen_in_child() -> None:
    for connection in list(_open):
        connection._reopen()


# A forked child has the parent's TLS connections, and two processes on one break it for
# both. Windows has no fork.
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reopen_in_child)


def connect(
    host: str,
    user: str | None = None,
    password: str | None = None,
    database: str | None = None,
    *,
    port: int = 4406,
    ca_file: str | None = None,
    verify: bool = True,
    timeout: float = 30.0,
    batch_size: int = 256,
    pool_size: int = 32,
    max_request_bytes: int = 1024 * 1024,
    registry: str | os.PathLike[str] | None = None,
    offline: Offline | None = None,
) -> Connection:
    """Connects to a RonDB REST server.

    `user` and `password` are those of a MySQL user of the cluster, for a server that runs in
    MySQL authentication mode; what the connection may read and write is what that user's
    grants allow. Without them no login is sent, which only a server without authentication
    accepts.

    The connection is always TLS, and the password travels with every request. The server's
    certificate is verified against the certificate authorities in `ca_file`, a PEM file, or
    against the Mozilla root certificates built into the library. A self-signed certificate
    can be its own authority in `ca_file` unless it is marked as a CA, as `openssl req -x509`
    marks it by default: that is refused as a server's certificate. `verify=False` turns the
    verification off.

    `timeout`, in seconds, bounds each request from connecting to the last byte of its reply.
    A call with many rows is sent `batch_size` rows at a time.

    `pool_size` is how many idle connections are kept open, 8 at least. A connection is
    opened when a request needs one, so the default of 32 costs nothing in a program with
    one thread. Give the number of threads that share the connection plus 7 if that is
    more: a request beyond the pool opens a connection of its own, with its TLS handshake,
    and closes it again. `max_request_bytes`
    is the largest request the server takes, its `REST.MaxHttpReqSize`; a row that needs more
    raises ValueError before it is sent.

    A process started with `fork` gets connections of its own: those of its parent are not
    used in the child.

    `registry` is a directory that keeps feature views, their training dataset versions and
    transformation functions, for programs that share it: `create_feature_view` saves to it and
    `get_feature_view` reads from it. Reading a view runs the code of its transformation
    functions, so the directory is to be trusted like code: only those who may run code in the
    programs that read from it should be able to write to it.

    `offline`, made with `hops.offline`, says where the offline copies of the tables are, for
    the batch and training data of feature views.

    Nothing is sent until the first operation: call `ping()` to check the address, and any
    table operation to check the login.
    """
    connection = Connection(
        host,
        user,
        password,
        database,
        port,
        ca_file,
        verify,
        timeout,
        batch_size,
        pool_size,
        max_request_bytes,
    )
    connection.offline = offline
    if registry is not None:
        connection.registry = Registry(registry)
    return connection


class Connection:
    """A pool of connections to one REST server under one login. Safe to share between
    threads."""

    # Set by `connect`.
    registry: Registry | None = None
    offline: Offline | None = None

    def __init__(
        self,
        host: str,
        user: str | None,
        password: str | None,
        database: str | None,
        port: int,
        ca_file: str | None,
        verify: bool,
        timeout: float,
        batch_size: int,
        pool_size: int = 32,
        max_request_bytes: int = 1024 * 1024,
    ):
        if not host:
            raise ValueError("host is empty")
        if user is None and password is not None:
            raise ValueError("a password without a user")
        if user is not None and (not user or password is None):
            raise ValueError("user is empty" if not user else "a user without a password")
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        if max_request_bytes < 1024:
            raise ValueError("max_request_bytes must be at least 1024")
        ca_pem = None
        if ca_file is not None:
            with open(ca_file, "rb") as file:
                ca_pem = file.read()
        if not verify:
            warnings.warn(
                "the server's certificate is not verified: the login can go to another server",
                stacklevel=3,
            )
        if not host.startswith("["):
            try:
                ipaddress.IPv6Address(host)
            except ValueError:
                if ":" in host or "/" in host:
                    raise ValueError(
                        f"host is a name or an address, not {host!r}: the port goes in `port`"
                    ) from None
            else:
                host = f"[{host}]"
        self.database = database
        self._server = f"{host}:{port}"
        self._batch_size = batch_size
        # Imported here so that the rest of the library works without the compiled extension.
        self._native = importlib.import_module("hops._native")
        self._client = self._native.Client(
            f"https://{host}:{port}/{API_VERSION}",
            user,
            password,
            ca_pem,
            verify,
            float(timeout),
            batch_size,
            # A batch request is closed at half of what the server takes.
            max_request_bytes // 2,
            # Not fewer than the threads of `hops.serving` and their caller.
            max(int(pool_size), 8),
            max_request_bytes,
        )
        _open.add(self)

    def close(self) -> None:
        """Closes the connections. Operations raise RuntimeError afterwards."""
        self._client = None

    def _reopen(self) -> None:
        """Leaves the connections to the process they were made in."""
        if self._client is not None:
            self._client = self._client.reopened()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @property
    def _rest(self) -> Any:
        if self._client is None:
            raise RuntimeError("the connection is closed")
        return self._client

    def table(
        self,
        name: str,
        *,
        database: str | None = None,
        event_time: str | None = None,
        schema: TableSchema | Mapping[str, str | ColumnType] | None = None,
        primary_key: Sequence[str] | None = None,
    ) -> Table:
        """A table of the cluster.

        `name` is `table`, in `database` or else the connection's database, or
        `database.table`. `event_time` names the column that says when a row's values became
        true.

        Without `schema`, the table's definition is read from the server. That needs SELECT on
        every column of the table and a server with the schema call. AuthError is raised when
        the table does not exist or the user lacks the privilege, which a server with logins
        does not tell apart; NotFoundError when a server without logins has no such table;
        and RonDBError when the server has no schema call.

        With `schema`, nothing is asked: it is a `TableSchema`, or the columns as a mapping of
        name to DDL type (`{"id": "bigint", "price": "decimal(10,2)"}`) in table order, with
        `primary_key` naming the key columns. A declaration may name only the columns that are
        used. For a ring buffer table or its indexes, pass a `TableSchema.declare(...)`.
        """
        prefix, _, table = name.rpartition(".")
        if prefix and database and prefix != database:
            raise ValueError(f"table {name!r} is not in database {database!r}")
        database = database or prefix or self.database
        if not database:
            raise ValueError(f"no database given for table {name!r}")
        if isinstance(schema, TableSchema):
            if primary_key is not None:
                raise ValueError("primary_key belongs to the TableSchema that is given")
            if (schema.database, schema.table) != (database, table):
                raise ValueError(
                    f"the schema is of {schema.database}.{schema.table}, not {database}.{table}"
                )
        elif schema is not None:
            if not primary_key:
                raise ValueError("a schema given as columns needs primary_key")
            schema = TableSchema.declare(database, table, schema, primary_key)
        else:
            if primary_key is not None:
                raise ValueError("primary_key goes with a schema given as columns")
            declare = "declare the table's columns with schema= and primary_key="
            try:
                text = self._rest.schema(database, table)
            except AuthError as error:
                raise AuthError(
                    error.status,
                    f"{error.message}. Reading the schema of {database}.{table} needs the table "
                    f"to exist and SELECT on all its columns; without that, {declare}",
                ) from None
            if text is None:
                raise RonDBError(404, f"this REST server has no schema call: {declare}")
            definition = json.loads(text)
            if not definition.get("primaryKey"):
                raise ValueError(
                    f"{database}.{table} has no primary key: hops needs a table with a primary key"
                )
            schema = TableSchema.from_json(definition)
        return Table(schema, connection=self, event_time=event_time)

    def query(
        self,
        sql: str,
        database: str | None = None,
        *,
        arrow: bool = False,
        types: Mapping[str, str | ColumnType] | None = None,
        timeout: float | None = None,
    ) -> Any:
        """Runs a RonSQL statement, a SELECT with aggregates, and returns its rows as a list of
        dicts, or with `arrow` as a pyarrow Table.

        A RonSQL result names no types. `types` maps result columns to theirs, as DDL text or
        `ColumnType`, for the values that need one to be read exactly: a decimal as `Decimal`,
        a date as `date`, a binary as `bytes`. A column without a type is read by its JSON: an
        integer as int, a number with a fraction as float, text as str. RonSQL prints an AVG
        and a DECIMAL as a number with a fixed count of decimals.

        `timeout`, in seconds, bounds the request in place of the connection's timeout.
        UnavailableError is raised when no answer comes in that time.
        """
        database = database or self.database
        if not database:
            raise ValueError("no database given for the query")
        specs = None
        if types is not None:
            specs = [
                column_spec(name, kind if isinstance(kind, ColumnType) else ColumnType.parse(kind))
                for name, kind in types.items()
            ]
        found = self._rest.ronsql(database, sql, specs, arrow, timeout)
        return pa.Table.from_batches([found]) if arrow else found

    def ping(self) -> None:
        """Raises unless the server answers."""
        self._rest.ping()

    def _batch_read(
        self,
        operations: Sequence[tuple[Table, Mapping[str, Any], Sequence[str] | None]],
        *,
        timeout: float | None = None,
    ) -> list[dict[str, Any] | None]:
        """Reads rows of one or several tables by primary key, in one request per `batch_size`
        keys.

        An operation is `(table, key, columns)`: a `Table`, which names the database and the
        table and gives the column types; the key as a mapping that holds every primary key
        column; and the columns to read, none of them a key column, or None for the whole row.

        Returns one entry per operation, in the order given: the row as a dict of the columns
        read, or None when there is no such row. Raises as `Table.get_many` does: the request
        fails as a whole when the user may not read one of the tables or columns.

        `timeout`, in seconds, bounds the call: each request of it gets the time that is left,
        and UnavailableError is raised when none is. Without it, each request has the
        connection's timeout.
        """
        groups: dict[tuple[int, tuple[str, ...] | None], tuple[Table, list[int], list]] = {}
        for position, (table, key, columns) in enumerate(operations):
            wanted = None if columns is None else tuple(columns)
            _, positions, keys = groups.setdefault((id(table), wanted), (table, [], []))
            positions.append(position)
            keys.append(key)
        if not groups:
            return []
        parts = [
            (
                table._handle(self._native),
                _arrow(keys, table.schema, only=table.primary_key)[0][0],
                None if wanted is None else list(wanted),
            )
            for (_, wanted), (table, _, keys) in groups.items()
        ]
        rows: list[dict[str, Any] | None] = [None] * len(operations)
        found = self._rest.read(parts, False, timeout)
        for (_, positions, _), part in zip(groups.values(), found):
            for position, row in zip(positions, part):
                rows[position] = row
        return rows

    def _read_values(
        self,
        table: Table,
        keys: Sequence[tuple[Any, ...]],
        columns: Sequence[str],
        *,
        timeout: float | None = None,
    ) -> list[list[Any] | None]:
        """`_batch_read` of one table. A key is a tuple with the values of the primary key, each
        of its column's Python type. Returns per key the list of the values of `columns`, or
        None when there is no such row."""
        return self._rest.read_values(
            table._handle(self._native), self._native_keys(table, keys), columns, timeout
        )

    def _native_keys(self, table: Table, keys: Sequence[tuple[Any, ...]]) -> Any:
        """The keys as the native client takes them: the tuples for a primary key of integers
        and strings, a RecordBatch for another."""
        names = table.primary_key
        kinds = {table.schema.column(name).type.kind for name in names}
        if kinds <= {"integer", "string", "text"}:
            return keys
        return _arrow([dict(zip(names, key)) for key in keys], table.schema)[0][0]

    def _read_values_of(
        self,
        parts: Sequence[tuple[Table, Sequence[tuple[Any, ...]], Sequence[str]]],
        *,
        timeout: float | None = None,
    ) -> list[list[list[Any] | None]]:
        """`_read_values` of several tables, `(table, keys, columns)` each, in the requests of
        one read. Returns for each what `_read_values` returns."""
        given = [
            (table._handle(self._native), self._native_keys(table, keys), columns)
            for table, keys, columns in parts
        ]
        return self._rest.read_values_of(given, timeout)

    def _scan_rows(
        self,
        table: Table,
        columns: Sequence[str],
        limit: int,
        index: Mapping[str, Any],
        timeout: float | None,
    ) -> list[dict[str, Any]]:
        """`Table.scan` through this connection, whichever one `table` has."""
        body = scan_body(columns, limit, None, index)
        return self._rest.scan(table._handle(self._native), body, list(columns), False, timeout)

    # Feature views: the methods of the feature store of Hopsworks.

    def create_feature_view(
        self,
        name: str,
        query: Query,
        version: int | None = None,
        description: str | None = "",
        labels: Sequence[str] | None = None,
        inference_helper_columns: Sequence[str] | None = None,
        training_helper_columns: Sequence[str] | None = None,
        transformation_functions: Sequence[Udf | TransformationFunction] | None = None,
        logging_enabled: bool | None = False,
        max_feature_age: Any = None,
        extra_log_columns: Any = None,
        tags: Any = None,
        logging_materialization_interval: str | None = None,
        logging_transport: str | None = None,
        *,
        on_demand_functions: Sequence[Udf | TransformationFunction] | None = None,
        online: bool = True,
    ) -> FeatureView:
        """A feature view over `query` that reads through this connection, saved to the
        registry of the connection when it has one.

        The roles name features of the query. `transformation_functions` and
        `on_demand_functions` are functions made with `hops.udf` or got with
        `get_transformation_function`, as `hops.FeatureView` takes them. Hopsworks attaches
        on-demand functions to feature groups; a RonDB table has no place for them, so here
        they are given to the view. With `online`, the view is compiled for online reads now,
        and one that cannot be read online is refused here with a
        `hops.errors.UnservableError` that says why. Without it the view is for offline reads,
        and its first online read raises that error.

        Without a `version` it is the next one in the registry, or 1 for a connection without
        one, and a `hops.errors.VersionWarning` says which.

        Raises `hops.errors.QueryError` for a query that does not resolve and
        `hops.errors.FeatureViewError` for a role given to a name that is not a feature of
        the query, for transformation functions that cannot work on the view, or for a version
        that exists in the registry. Sends nothing.
        """
        from hops.feature_view import FeatureView

        refuse(
            "create_feature_view",
            logging_enabled=logging_enabled,
            max_feature_age=max_feature_age,
            extra_log_columns=extra_log_columns or None,
            tags=tags or None,
            logging_materialization_interval=logging_materialization_interval,
            logging_transport=logging_transport,
        )

        def made(version: int) -> FeatureView:
            view = FeatureView(
                name,
                query,
                version,
                labels=labels or (),
                inference_helper_columns=inference_helper_columns or (),
                training_helper_columns=training_helper_columns or (),
                transformation_functions=transformation_functions or (),
                on_demand_functions=on_demand_functions or (),
                description=description or "",
                connection=self,
            )
            if online:
                view._compile()
            return view

        view = made(1 if version is None else version)
        if self.registry is not None:
            view._document()
            identity = uuid.uuid4().hex
            taken = self.registry.claim_view(name, version)
            try:
                view = view if taken == view.version else made(taken)
                self.registry.publish_view(name, taken, {**view._document(), "id": identity})
            except BaseException:
                self.registry.release_view(name, taken)
                raise
            view._registry, view._registry_id = self.registry, identity
        if version is None:
            warn_version(
                f"No version provided for creating feature view `{name}`, incremented version to "
                f"`{view.version}`.",
            )
        return view

    def get_or_create_feature_view(
        self,
        name: str,
        query: Query,
        version: int,
        description: str | None = "",
        labels: Sequence[str] | None = None,
        inference_helper_columns: Sequence[str] | None = None,
        training_helper_columns: Sequence[str] | None = None,
        transformation_functions: Sequence[Udf | TransformationFunction] | None = None,
        logging_enabled: bool | None = False,
        max_feature_age: Any = None,
        extra_log_columns: Any = None,
        tags: Any = None,
        logging_materialization_interval: str | None = None,
        logging_transport: str | None = None,
        *,
        on_demand_functions: Sequence[Udf | TransformationFunction] | None = None,
        online: bool = True,
    ) -> FeatureView:
        """The view of that name and version in the registry, or else a new one. The other
        arguments are for a new one and are not compared with one that exists."""
        self._needs_registry("get_or_create_feature_view")
        view = self.get_feature_view(name, version)
        if view is not None:
            return view
        try:
            return self.create_feature_view(
                name,
                query,
                version,
                description,
                labels,
                inference_helper_columns,
                training_helper_columns,
                transformation_functions,
                logging_enabled,
                max_feature_age,
                extra_log_columns,
                tags,
                logging_materialization_interval,
                logging_transport,
                on_demand_functions=on_demand_functions,
                online=online,
            )
        except Taken:
            # Another program made it since: programs that start together all get one view.
            view = self.get_feature_view(name, version)
            if view is None:
                raise
            return view

    def get_feature_view(self, name: str, version: int | None = None) -> FeatureView | None:
        """A feature view from the registry of the connection, None when there is none of that
        name and version. Without a version it is version 1, with a
        `hops.errors.VersionWarning`.

        This runs the code of its transformation functions, and compares its tables with
        those on the server: see `load_feature_view`."""
        registry = self._needs_registry("get_feature_view")
        if version is None:
            warn_version(
                f"No version provided for getting feature view `{name}`, defaulting to `1`.",
            )
            version = 1
        document = registry.read_view(name, version)
        if document is None:
            return None
        view = self._loaded_view(
            document, f"the registry, {registry.view_directory(name, version)}"
        )
        view._registry, view._registry_id = registry, document.get("id")
        return view

    def get_feature_views(self, name: str) -> list[FeatureView]:
        """Every version of a feature view in the registry: see `get_feature_view`."""
        registry = self._needs_registry("get_feature_views")
        views = (self.get_feature_view(name, version) for version in registry.view_versions(name))
        return [view for view in views if view is not None]

    def search_feature_views(self, *args: Any, **kwargs: Any) -> Any:
        """Not supported: search is a service of Hopsworks."""
        raise NotSupportedError(
            "hops has no search_feature_views: search is a service of Hopsworks"
        )

    def _needs_registry(self, method: str) -> Registry:
        if self.registry is None:
            raise FeatureViewError(
                f"{method}() needs a registry: give hops.connect the directory that keeps feature "
                "views, as registry"
            )
        return self.registry

    # Transformation functions.

    def create_transformation_function(
        self, transformation_function: Udf, version: int | None = None
    ) -> TransformationFunction:
        """A transformation function to keep in the registry of the connection: its `save`
        writes it there, under `version` or the next one."""
        from hops.transformation import TransformationError, TransformationFunction
        from hops.udf import Udf

        if not isinstance(transformation_function, Udf):
            raise TransformationError(
                f"{transformation_function!r} is not a function made with hops.udf"
            )
        if version is not None:
            if not isinstance(version, int) or isinstance(version, bool) or version < 1:
                raise TransformationError(
                    f"the version of a transformation function is a positive integer, not {version!r}"
                )
            if version == 1 and transformation_function.name in _builtin_functions():
                raise TransformationError(
                    f"version 1 of {transformation_function.name} comes with hops: give the "
                    "function another version or another name"
                )
        return TransformationFunction(
            transformation_function, version=version, registry=self.registry
        )

    def get_transformation_function(self, name: str, version: int | None = None) -> Any:
        """A transformation function by its name: one of the registry, or one of
        `hops.builtin_transformations`, which have version 1. Without a version it is the only
        one, or a list when there are several or none, as in Hopsworks.

        This runs the code of a function from the registry."""
        found = {}
        builtin = _builtin_functions().get(name)
        if self.registry is not None:
            found = self._registered_functions(name)
        if builtin is not None:
            found[1] = builtin
        if version is not None:
            if version not in found:
                raise FeatureViewError(
                    f"there is no transformation function {name}, version {version}; its versions "
                    f"are {sorted(found)}"
                )
            return found[version]
        functions = [found[number] for number in sorted(found)]
        return functions[0] if len(functions) == 1 else functions

    def get_transformation_functions(self) -> list[TransformationFunction]:
        """Every transformation function of the registry and of
        `hops.builtin_transformations`."""
        functions = list(_builtin_functions().values())
        for name in self.registry.function_names() if self.registry is not None else ():
            registered = self._registered_functions(name)
            functions += [registered[version] for version in sorted(registered)]
        return functions

    def _registered_functions(self, name: str) -> dict[int, TransformationFunction]:
        from hops.transformation import TransformationFunction
        from hops.udf import Udf

        return {
            version: TransformationFunction(
                Udf.from_dict(document), version=version, registry=self.registry
            )
            for version, document in self.registry.read_functions(name).items()
        }

    def load_feature_view(self, path: str | os.PathLike[str]) -> FeatureView:
        """Reads a feature view from a file that `FeatureView.save` wrote, to read through
        this connection.

        Loading a view executes the code the file holds for its transformation functions:
        their import statements and definitions. A view file is to be trusted like code, and
        one from a source that is not trusted must not be loaded.

        The tables of the view are as the file describes them. Each is compared with the
        table on the server, in one schema request per table: a different primary key, a
        column that is gone or one of another kind raises `hops.errors.FeatureViewError`.
        A file whose schema came from the server has the table's id and schema version. A
        table that was altered or created again since is read as it is now: a column added
        since changes nothing, a saved column of another type raises, and one that is gone
        raises when the view reads it. On a server without logins a table that does not
        exist raises `hops.NotFoundError`.
        A table whose definition the server does not give, because it has no schema call or
        the user lacks SELECT on a column, is not compared, with a warning.
        """
        with open(path, encoding="utf-8") as file:
            document = json.load(file)
        return self._loaded_view(document, os.fspath(path))

    def _loaded_view(self, document: Mapping[str, Any], place: str) -> FeatureView:
        from hops.feature_view import FeatureView, check_format

        check_format(document)
        document = copy.deepcopy(dict(document))
        current: dict[tuple[str, str], dict[str, Any] | None] = {}
        gone: list[str] = []
        for table in _query_tables(document["query"]):
            saved = TableSchema.from_json(table["schema"])
            key = (saved.database, saved.table)
            if key not in current:
                current[key] = self._current_schema(saved, place, gone)
            if current[key] is not None:
                table["schema"] = current[key]
        try:
            return FeatureView.from_dict(document, connection=self)
        except (ValueError, LookupError) as error:
            if not gone:
                raise
            raise FeatureViewError(
                f"the feature view in {place} was saved with columns that are gone "
                f"({', '.join(gone)}) and it reads one of them: {error}"
            ) from error

    def _current_schema(
        self, saved: TableSchema, place: str, gone: list[str]
    ) -> dict[str, Any] | None:
        """The definition to read a table of a saved view with in place of the
        saved one: the server's, when the table was altered or created again
        since and still has the saved columns as they were. The names of those
        it lost are added to `gone`. None to keep the saved definition. Raises
        `FeatureViewError` for a table that differs in what was saved."""
        name = f"{saved.database}.{saved.table}"
        try:
            text = self._rest.schema(saved.database, saved.table)
            reason = "the server has no schema call"
        except AuthError:
            text = None
            reason = "it does not exist or the user may not read all its columns"
        if text is None:
            warnings.warn(
                f"table {name} is not compared with the one on the server: {reason}",
                stacklevel=4,
            )
            return None
        definition = json.loads(text)
        if not definition.get("primaryKey"):
            differences = ["it has no primary key"]
        else:
            server = TableSchema.from_json(definition)
            differences = server.check_declared(saved)
        if differences:
            raise FeatureViewError(
                f"table {name} is not as the feature view in {place} was saved "
                f"with: {'; '.join(differences)}"
            )
        if not saved.is_before(server):
            return None
        gone.extend(
            f"{name}.{column.name}"
            for column in saved.columns
            if not server.has_column(column.name)
        )
        return server.to_json()


def _query_tables(query: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """The table of each query in the document of a query, to change in place."""
    yield query["table"]
    for join in query.get("joins") or ():
        yield from _query_tables(join["query"])


def _builtin_functions() -> dict[str, TransformationFunction]:
    from hops import builtin_transformations
    from hops.transformation import TransformationFunction
    from hops.udf import Udf

    return {
        # A copy: `alias` changes a function in place.
        name: TransformationFunction(copy.copy(function), version=1)
        for name, function in vars(builtin_transformations).items()
        if isinstance(function, Udf)
    }
