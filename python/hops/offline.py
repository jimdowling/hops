# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""Where the offline copies of RonDB tables are read.

lakeSync copies RonDB tables into Apache Iceberg tables. `offline(...)` gives
an object that reaches them through an Iceberg REST catalog with an in-process
DuckDB, and `TableOffline` one over tables held in memory. A feature view reads
its batch and training data through either.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from dataclasses import replace
from datetime import datetime
from typing import TYPE_CHECKING, Any

from hops import errors
from hops.sql.dialect import DUCKDB
from hops.sql.literals import quote_identifier
from hops.sql.naming import APPEND, MIRROR, Naming, PlainNaming, Relation
from hops.sql.offline import generate
from hops.sql.source import OPERATION

if TYPE_CHECKING:
    import pyarrow as pa

    from hops.sql.model import ResolvedQuery
    from hops.table import Table

__all__ = ["CatalogOffline", "Offline", "TableOffline", "offline"]

TableKey = tuple[str, str]

# The name the catalog is attached under in the DuckDB session.
CATALOG = "lake"

# The table property in which lakeSync keeps the mode, `append` or `mirror`.
MODE_PROPERTY = "lakesync.mode"


def _duckdb():
    try:
        import duckdb
    except ImportError:
        raise ImportError(
            "offline reads need DuckDB; install hops with the extra: pip install 'hops[duckdb]'"
        ) from None
    return duckdb


def _text(value: str) -> str:
    """A value as a string literal of a DuckDB statement that takes no
    parameters, such as ATTACH. Raises `hops.errors.LiteralError` for what the
    literals of a query refuse too."""
    return DUCKDB.literal(value, "string")


class Offline:
    """Reads resolved queries from the offline tables with DuckDB.

    The session's time zone is UTC, which the timestamp literals of the
    generated statements assume. An object holds one DuckDB connection and is
    not meant for use from several threads at once.
    """

    dialect = DUCKDB

    def __init__(self) -> None:
        self._connection: Any = None
        self._snapshots: dict[TableKey, int | None] = {}

    @property
    def snapshots(self) -> dict[TableKey, int | None]:
        """The Iceberg snapshot each table was read at by the last `read`, by
        (database, table) of RonDB. None for a table that has no snapshot."""
        return dict(self._snapshots)

    @property
    def connection(self) -> Any:
        """The DuckDB connection, opened at first use."""
        if self._connection is None:
            connection = _duckdb().connect()
            connection.execute("SET TimeZone = 'UTC'")
            self._open(connection)
            self._connection = connection
        return self._connection

    def connect(self) -> None:
        """Opens the DuckDB session now, where it otherwise opens at the first
        read. Raises what DuckDB raises when the tables cannot be reached."""
        _ = self.connection

    def _open(self, connection: Any) -> None:
        raise NotImplementedError

    def relation(self, table: Table) -> Relation:
        """Where `table` is read from now: its relation, its mode and, for an
        Iceberg table, its current snapshot. Raises `hops.errors.QueryError`
        for a table that has no offline copy."""
        raise NotImplementedError

    def naming(self, tables: Iterable[Table]) -> Naming:
        """The relations of `tables` as they are now, for `hops.sql.offline.generate`."""
        return PlainNaming(self._lookup(tables))

    def _lookup(self, tables: Iterable[Table]) -> dict[TableKey, Relation]:
        """The relation of each table, looked up once. Tables of RonDB that
        are read from one offline table share what was looked up for the
        first of them, so that a statement reads it at one snapshot."""
        relations: dict[TableKey, Relation] = {}
        looked_up: dict[tuple[str, ...], Relation] = {}
        for table in tables:
            key = (table.database, table.name)
            if key not in relations:
                relation = self.relation(table)
                relations[key] = looked_up.setdefault(relation.parts, relation)
        return relations

    def execute(self, statement: str) -> pa.Table:
        return self.connection.sql(statement).to_arrow_table()

    def read(
        self,
        query: ResolvedQuery,
        *,
        start_time: Any = None,
        end_time: Any = None,
        now: datetime | None = None,
        features: Collection[str] | None = None,
        snapshots: Mapping[TableKey, int | None] | None = None,
    ) -> pa.Table:
        """The rows of `query` as an Arrow table. The arguments are those of
        `hops.sql.offline.generate`. Every table is read at the snapshot it has
        when the read starts, also where the statement reads it more than
        once; the property `snapshots` gives them afterwards.

        With the argument `snapshots`, what that property gave after another
        read, every table is read at the snapshot of that read. Raises
        `hops.errors.SnapshotError` for one that is not there any more."""
        relations = self._lookup(node.table for node in query.nodes)
        if snapshots is not None:
            relations = {
                key: self._at_snapshot(key, relation, snapshots)
                for key, relation in relations.items()
            }
        statement = generate(
            query,
            self.dialect,
            PlainNaming(relations),
            now=now,
            start_time=start_time,
            end_time=end_time,
            features=features,
        )
        result = self.execute(statement)
        self._snapshots = {key: relation.snapshot for key, relation in relations.items()}
        return result

    def _at_snapshot(
        self, key: TableKey, relation: Relation, snapshots: Mapping[TableKey, int | None]
    ) -> Relation:
        name = ".".join(key)
        if key not in snapshots:
            raise errors.SnapshotError(f"no snapshot is recorded for table {name}")
        snapshot = snapshots[key]
        if snapshot is None:
            # A table that has snapshots now had none then: it was empty.
            return (
                relation
                if relation.snapshot is None
                else replace(relation, snapshot=None, empty=True)
            )
        if snapshot == relation.snapshot:
            return relation
        if not self._has_snapshot(relation, snapshot):
            raise errors.SnapshotError(
                f"snapshot {snapshot} of table {name} is not in its offline copy any more: "
                "snapshots that have expired cannot be read"
            )
        return replace(relation, snapshot=snapshot, empty=False)

    def _has_snapshot(self, relation: Relation, snapshot: int) -> bool:
        return False

    def close(self) -> None:
        if self._connection is not None:
            self._connection.close()
            self._connection = None


class CatalogOffline(Offline):
    """The Iceberg tables of one warehouse of a REST catalog. Made by `offline`."""

    def __init__(
        self,
        catalog_uri: str,
        warehouse: str,
        *,
        client_id: str | None = None,
        client_secret: str | None = None,
        oauth2_scope: str | None = None,
        oauth2_server_uri: str | None = None,
        token: str | None = None,
        access_delegation_mode: str | None = None,
        s3_endpoint: str | None = None,
        s3_access_key: str | None = None,
        s3_secret_key: str | None = None,
        s3_session_token: str | None = None,
        s3_region: str | None = None,
        s3_url_style: str | None = None,
        namespaces: Mapping[str, str] | None = None,
        tables: Mapping[TableKey, tuple[str, str]] | None = None,
        install_extensions: bool = True,
    ) -> None:
        super().__init__()
        if (client_id is None) != (client_secret is None):
            raise ValueError("client_id and client_secret are given together")
        if (s3_access_key is None) != (s3_secret_key is None):
            raise ValueError("s3_access_key and s3_secret_key are given together")
        self._catalog_uri = catalog_uri.rstrip("/")
        self._warehouse = warehouse
        self._client = (client_id, client_secret)
        self._oauth2_scope = oauth2_scope
        self._oauth2_server_uri = oauth2_server_uri
        self._token = token
        self._access_delegation_mode = access_delegation_mode
        self._s3_endpoint = s3_endpoint
        self._s3_keys = (s3_access_key, s3_secret_key, s3_session_token)
        self._s3_region = s3_region
        self._s3_url_style = s3_url_style
        self._namespaces = dict(namespaces or {})
        self._tables = dict(tables or {})
        self._install_extensions = install_extensions
        self._modes: dict[TableKey, str] = {}
        self._has_refs: bool | None = None

    def _open(self, connection: Any) -> None:
        for extension in ("iceberg", "httpfs"):
            if self._install_extensions:
                connection.execute(f"INSTALL {extension}")
            connection.execute(f"LOAD {extension}")
        access_key, secret_key, session_token = self._s3_keys
        if access_key is not None:
            options = {"KEY_ID": access_key, "SECRET": secret_key}
            if session_token is not None:
                options["SESSION_TOKEN"] = session_token
            if self._s3_region is not None:
                options["REGION"] = self._s3_region
            if self._s3_url_style is not None:
                options["URL_STYLE"] = self._s3_url_style
            use_ssl = ""
            if self._s3_endpoint is not None:
                # DuckDB takes the endpoint without its scheme, and the scheme as a flag.
                scheme, _, host = self._s3_endpoint.rpartition("://")
                options["ENDPOINT"] = host.rstrip("/")
                if scheme:
                    use_ssl = f", USE_SSL {'true' if scheme == 'https' else 'false'}"
            self._create_secret(connection, "hops_store", "s3", options, use_ssl)
        client_id, client_secret = self._client
        secret = ""
        if client_id is not None:
            options = {
                "CLIENT_ID": client_id,
                "CLIENT_SECRET": client_secret,
                "OAUTH2_SERVER_URI": self._oauth2_server_uri
                or self._catalog_uri + "/v1/oauth/tokens",
            }
            if self._oauth2_scope is not None:
                options["OAUTH2_SCOPE"] = self._oauth2_scope
            self._create_secret(connection, "hops_catalog", "iceberg", options)
            secret = ", SECRET hops_catalog"
        elif self._token is not None:
            self._create_secret(connection, "hops_catalog", "iceberg", {"TOKEN": self._token})
            secret = ", SECRET hops_catalog"
        delegation = ""
        if self._access_delegation_mode is not None:
            delegation = f", ACCESS_DELEGATION_MODE {_text(self._access_delegation_mode)}"
        connection.execute(
            f"ATTACH {_text(self._warehouse)} AS {CATALOG} "
            f"(TYPE iceberg, ENDPOINT {_text(self._catalog_uri)}{secret}{delegation})"
        )

    @staticmethod
    def _create_secret(
        connection: Any, name: str, kind: str, options: Mapping[str, str], more: str = ""
    ) -> None:
        # The values go in as parameters, so that no credential is part of a
        # statement text that an error message or a log could repeat.
        listed = ", ".join(f"{option} ?" for option in options)
        connection.execute(
            f"CREATE OR REPLACE SECRET {name} (TYPE {kind}, {listed}{more})", list(options.values())
        )

    def identifier(self, table: Table) -> tuple[str, str]:
        """Namespace and name of the Iceberg table of a RonDB table: the
        database and the table's name unless the object was told otherwise."""
        key = (table.database, table.name)
        if key in self._tables:
            return self._tables[key]
        return self._namespaces.get(table.database, table.database), table.name

    def relation(self, table: Table) -> Relation:
        key = (table.database, table.name)
        parts = (CATALOG, *self.identifier(table))
        name = ".".join(quote_identifier(part, DUCKDB.name) for part in parts)
        connection = self.connection
        duckdb = _duckdb()
        try:
            if key not in self._modes:
                columns = {row[0] for row in connection.sql(f"DESCRIBE {name}").fetchall()}
                self._modes[key] = self._mode(name) if OPERATION in columns else MIRROR
            newest = self._current_snapshot(name)
        except duckdb.CatalogException as err:
            raise errors.QueryError(
                f"table {table.database}.{table.name} has no offline copy at "
                f"{'.'.join(parts[1:])}: {err}"
            ) from err
        if not newest:
            return Relation(parts, self._modes[key], empty=True)
        return Relation(parts, self._modes[key], int(newest[0][0]))

    def _current_snapshot(self, name: str) -> list[Any]:
        """The snapshot that the main branch of a table is at, in a list that
        is empty for a table without one. After a rollback it is not the
        snapshot with the highest sequence number."""
        connection = self.connection
        if self._has_refs is None:
            # A DuckDB 2 relation has fetchall() only.
            self._has_refs = bool(
                connection.sql(
                    "SELECT 1 FROM duckdb_functions() WHERE function_name = 'iceberg_refs' LIMIT 1"
                ).fetchall()
            )
        if self._has_refs:
            return connection.sql(
                f"SELECT snapshot_id FROM iceberg_refs({name}) WHERE name = 'main'"
            ).fetchall()
        # A DuckDB without the function: the newest snapshot, which is the current one
        # of a table that was never rolled back.
        return connection.sql(
            f"SELECT snapshot_id FROM iceberg_snapshots({name}) "
            "ORDER BY sequence_number DESC LIMIT 1"
        ).fetchall()

    def _mode(self, name: str) -> str:
        """The mode of a table with the column `_op`, which every append-mode
        table has: a mirrored RonDB table can have a column of that name too.
        lakeSync writes the mode as a property of the table."""
        try:
            properties = self.connection.sql(
                f"SELECT key, value FROM iceberg_table_properties({name})"
            ).fetchall()
        except _duckdb().CatalogException:
            # An older DuckDB does not have the function.
            return APPEND
        return MIRROR if dict(properties).get(MODE_PROPERTY) == MIRROR else APPEND

    def _has_snapshot(self, relation: Relation, snapshot: int) -> bool:
        name = ".".join(quote_identifier(part, DUCKDB.name) for part in relation.parts)
        found = self.connection.sql(
            f"SELECT 1 FROM iceberg_snapshots({name}) WHERE snapshot_id = {int(snapshot)}"
        ).fetchall()
        return bool(found)


class TableOffline(Offline):
    """Offline tables held in memory, for tests and small data.

    `tables` maps (database, table) of RonDB to the rows: a pyarrow Table or a
    DuckDB relation, or a pair of that and the mode, `"mirror"` or `"append"`.
    Without a mode it is told as for an Iceberg table: rows with the column
    `_op` are the changes of an append-mode table. A DuckDB relation is read
    once, when the object is made.
    """

    def __init__(self, tables: Mapping[TableKey, Any]) -> None:
        super().__init__()
        self._data: list[tuple[str, Any]] = []
        self._relations: dict[TableKey, Relation] = {}
        for key, value in tables.items():
            data, mode = value if isinstance(value, tuple) else (value, None)
            if not hasattr(data, "column_names"):
                data = data.to_arrow_table()
            if mode is None:
                mode = APPEND if OPERATION in data.column_names else MIRROR
            name = f"hops_table_{len(self._data)}"
            self._data.append((name, data))
            self._relations[key] = Relation((name,), mode)

    def _open(self, connection: Any) -> None:
        for name, data in self._data:
            connection.register(name, data)

    def relation(self, table: Table) -> Relation:
        try:
            return self._relations[(table.database, table.name)]
        except KeyError:
            raise errors.QueryError(
                f"no offline table was given for {table.database}.{table.name}"
            ) from None


def offline(
    catalog_uri: str,
    warehouse: str,
    *,
    client_id: str | None = None,
    client_secret: str | None = None,
    oauth2_scope: str | None = None,
    oauth2_server_uri: str | None = None,
    token: str | None = None,
    access_delegation_mode: str | None = None,
    s3_endpoint: str | None = None,
    s3_access_key: str | None = None,
    s3_secret_key: str | None = None,
    s3_session_token: str | None = None,
    s3_region: str | None = None,
    s3_url_style: str | None = None,
    namespaces: Mapping[str, str] | None = None,
    tables: Mapping[TableKey, tuple[str, str]] | None = None,
    install_extensions: bool = True,
) -> CatalogOffline:
    """The offline tables of `warehouse` in the Iceberg REST catalog at `catalog_uri`.

    The catalog is logged in to with `client_id` and `client_secret` (OAuth2
    client credentials, at `oauth2_server_uri` or the catalog's own token
    endpoint, with `oauth2_scope`), or with a bearer `token`, or not at all.
    `access_delegation_mode` is passed to the catalog; `"none"` is for a
    catalog that hands out no storage credentials, and then the `s3_` arguments
    say how the data files are reached: endpoint (with `http://` or `https://`
    for a store that is not AWS), keys, region, and `"path"` as `s3_url_style`
    for a store without bucket host names.

    The table of RonDB table `db.t` is `t` in namespace `db`. `namespaces` maps
    a database to another namespace and `tables` maps (database, table) to
    (namespace, table).

    Nothing is contacted until the first read. Then a DuckDB session is opened,
    its `iceberg` and `httpfs` extensions are installed (unless
    `install_extensions` is false: they are then expected to be there) and
    loaded, and the catalog is attached. The credentials are kept in this
    object and in that session's memory.
    """
    return CatalogOffline(
        catalog_uri,
        warehouse,
        client_id=client_id,
        client_secret=client_secret,
        oauth2_scope=oauth2_scope,
        oauth2_server_uri=oauth2_server_uri,
        token=token,
        access_delegation_mode=access_delegation_mode,
        s3_endpoint=s3_endpoint,
        s3_access_key=s3_access_key,
        s3_secret_key=s3_secret_key,
        s3_session_token=s3_session_token,
        s3_region=s3_region,
        s3_url_style=s3_url_style,
        namespaces=namespaces,
        tables=tables,
        install_extensions=install_extensions,
    )
