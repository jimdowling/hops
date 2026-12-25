# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""A stand-in for the REST server: an HTTP server on a local port that answers from a list of
replies and keeps the requests it got. It speaks plain HTTP, so a test hands a native client
for it to a `Connection`, whose own client would insist on TLS."""

from __future__ import annotations

import json
import socket
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import hops
from hops import _native

HANGUP = object()


@dataclass
class Request:
    method: str
    path: str
    headers: dict[str, str]
    body: bytes

    @property
    def json(self) -> Any:
        return json.loads(self.body)

    @property
    def operations(self) -> list[dict[str, Any]]:
        """The operations as the server reads them: columns named beside the operations are
        those of every read that names none."""
        request = self.json
        operations = request["operations"]
        if "readColumns" in request:
            for operation in operations:
                operation["body"].setdefault("readColumns", request["readColumns"])
        return operations


class Standin:
    def __init__(self) -> None:
        self.requests: list[Request] = []
        self._replies: list[tuple[int, bytes, float] | object] = []
        standin = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def answer(self) -> None:
                length = int(self.headers.get("Content-Length", 0))
                headers = {name.lower(): value for name, value in self.headers.items()}
                standin.requests.append(
                    Request(self.command, self.path, headers, self.rfile.read(length))
                )
                queued = standin._replies
                reply = queued.pop(0) if queued else (500, b"no reply queued", 0.0)
                if reply is HANGUP:
                    self.close_connection = True
                    self.connection.shutdown(socket.SHUT_RDWR)
                    return
                status, body, delay = reply
                time.sleep(delay)
                self.send_response(status)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            do_GET = do_POST = do_DELETE = answer

            def log_message(self, *args: Any) -> None:
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._server.server_address[1]
        # A short poll, since close() waits for one.
        serving = threading.Thread(target=self._server.serve_forever, args=(0.01,), daemon=True)
        serving.start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()

    def reply(self, body: Any = None, status: int = 200, delay: float = 0.0) -> None:
        """Queues the answer to the next request: JSON for a dict or a list, text as it is,
        sent `delay` seconds after the request came."""
        if isinstance(body, (dict, list)):
            body = json.dumps(body)
        self._replies.append((status, (body or "").encode(), delay))

    def hang_up(self) -> None:
        """Queues the loss of a reply: the next request is read and the connection closed."""
        self._replies.append(HANGUP)

    def written(self, *codes: int) -> None:
        """Queues the answer to a write or delete with one status per row."""
        self.reply({"result": [{"code": code, "body": {"data": {}}} for code in codes]})

    def found(self, *rows: dict[str, Any] | None) -> None:
        """Queues the answer to a batch read: a row, or None for a row that does not exist."""
        self.reply(
            {
                "result": [
                    {"code": 404 if row is None else 200, "body": {"data": row or {}}}
                    for row in rows
                ]
            }
        )

    def client(self, batch_rows: int = 256, **options: Any) -> _native.Client:
        return _native.Client(
            f"http://127.0.0.1:{self.port}/0.1.0",
            "app",
            "secret",
            None,
            True,
            5.0,
            batch_rows,
            **options,
        )

    def connection(self, database: str | None = "shop", **options: Any) -> hops.Connection:
        connection = hops.connect("db.example", "app", "secret", database=database)
        connection._client = self.client(**options)
        return connection


def closed_port() -> int:
    """A local port nothing listens on."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]
