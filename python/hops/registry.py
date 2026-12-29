# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""A directory that keeps feature views, their training dataset versions and
transformation functions, by name and version.

    <registry>/feature_views/<name>/<version>/view.json
    <registry>/feature_views/<name>/<version>/training_datasets/<version>.json
    <registry>/transformation_functions/<name>/<version>.json

A version is taken by creating its directory or its file, which only one
writer can do, and a document is published by a rename, so a reader finds
whole documents only. A program that changes or deletes a view that exists
holds the lock of `<registry>/feature_views/<name>/.<version>.lock` while it
checks that the view is still the one it knows and makes the change. Loading a view or a function runs the code its document
holds: whoever can write to the directory can run code in every program that
reads from it.
"""

from __future__ import annotations

import contextlib
import errno
import json
import os
import re
import uuid
from collections.abc import Iterator, Mapping
from typing import Any

try:
    import fcntl
except ImportError:
    # Windows: as on a file system without locks, nothing is held.
    fcntl = None  # type: ignore[assignment]

from hops import errors

VIEWS = "feature_views"
FUNCTIONS = "transformation_functions"
TRAINING_DATASETS = "training_datasets"
VIEW_FILE = "view.json"

_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,62}")


def write_document(path: str, document: Mapping[str, Any]) -> None:
    """Writes the JSON of `document` to `path`, whole or not at all. A file at
    `path` is replaced."""
    text = json.dumps(document, indent=2) + "\n"
    temporary = f"{path}.{uuid.uuid4().hex}.tmp"
    try:
        with open(temporary, "x", encoding="utf-8") as file:
            file.write(text)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(temporary)
        raise


# What a link fails with on a file system that has none.
_NO_LINKS = (errno.EPERM, errno.ENOSYS, errno.ENOTSUP, errno.EOPNOTSUPP)


def publish_document(path: str, document: Mapping[str, Any]) -> None:
    """Writes the JSON of `document` to `path`, whole or not at all, unless a
    file is there: then raises FileExistsError and leaves it. On a file system
    without links two programs that publish at once can both succeed, and the
    file is that of one of them."""
    temporary = f"{path}.{uuid.uuid4().hex}.tmp"
    write_document(temporary, document)
    try:
        # A link, unlike a rename, does not replace a file.
        os.link(temporary, path)
    except OSError as error:
        if error.errno not in _NO_LINKS:
            raise
        if os.path.exists(path):
            raise FileExistsError(path) from None
        os.replace(temporary, path)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temporary)


def _read(path: str) -> dict[str, Any] | None:
    try:
        with open(path, encoding="utf-8") as file:
            return json.load(file)
    except FileNotFoundError:
        return None


def check_name(name: Any) -> str:
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise errors.FeatureViewError(
            f"{name!r} cannot name a directory: a name that is kept in files has at most 63 "
            "letters, digits and underscores and does not start with a digit"
        )
    return name


def check_version(version: Any) -> int:
    """A version becomes part of a path, so it is a number and nothing else."""
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise errors.FeatureViewError(
            f"{version!r} is no version: a version is a whole number from 1 on"
        )
    return version


class Taken(errors.FeatureViewError):
    """The version of a feature view is that of a view in the registry."""


class Registry:
    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = os.path.abspath(os.fspath(path))

    def _directory(self, kind: str, name: str) -> str:
        return os.path.join(self.path, kind, check_name(name))

    @staticmethod
    def _versions(directory: str) -> list[int]:
        """The versions taken in a directory, also those without a document."""
        try:
            entries = os.listdir(directory)
        except FileNotFoundError:
            return []
        numbers = (entry.removesuffix(".json") for entry in entries)
        return sorted(int(number) for number in numbers if number.isascii() and number.isdigit())

    # Feature views.

    def view_directory(self, name: str, version: int) -> str:
        return os.path.join(self._directory(VIEWS, name), str(check_version(version)))

    @contextlib.contextmanager
    def locked(self, name: str, version: int) -> Iterator[None]:
        """Keeps other programs and threads that take the lock of a view
        version from it. Not to be taken twice by one thread. The file is
        beside the view's directory, which can be deleted and made again, and
        stays. On a file system without locks nothing is held."""
        directory = self._directory(VIEWS, name)
        os.makedirs(directory, exist_ok=True)
        with open(os.path.join(directory, f".{check_version(version)}.lock"), "a") as file:
            if fcntl is not None:
                try:
                    fcntl.flock(file, fcntl.LOCK_EX)
                except OSError as error:
                    if error.errno not in (errno.ENOSYS, errno.ENOTSUP, errno.ENOLCK):
                        raise
            yield

    def claim_view(self, name: str, version: int | None) -> int:
        """Takes a version of a view to publish with `publish_view`, the next
        one for None. Raises `Taken` for the version of a view that is
        published. One that a program took and never published can be taken
        again."""
        directory = self._directory(VIEWS, name)
        os.makedirs(directory, exist_ok=True)
        if version is not None:
            os.makedirs(self.view_directory(name, version), exist_ok=True)
            if self.read_view(name, version) is not None:
                raise self._taken(name, version)
            return version
        while True:
            number = max(self._versions(directory), default=0) + 1
            with contextlib.suppress(FileExistsError):
                os.mkdir(os.path.join(directory, str(number)))
                return number

    def _taken(self, name: str, version: int) -> Taken:
        return Taken(
            f"feature view {name}, version {version}, exists already in "
            f"{self.view_directory(name, version)}"
        )

    def publish_view(self, name: str, version: int, document: Mapping[str, Any]) -> None:
        """Writes the document of a new view. Raises `Taken` when another
        program published that version first."""
        directory = self.view_directory(name, version)
        # Again: a program whose view failed gives its version back.
        os.makedirs(directory, exist_ok=True)
        try:
            publish_document(os.path.join(directory, VIEW_FILE), document)
        except FileExistsError:
            raise self._taken(name, version) from None

    def release_view(self, name: str, version: int) -> None:
        """Gives a taken version back, when nothing was written to it."""
        with contextlib.suppress(OSError):
            os.rmdir(self.view_directory(name, version))

    def write_view(self, name: str, version: int, document: Mapping[str, Any]) -> None:
        write_document(os.path.join(self.view_directory(name, version), VIEW_FILE), document)

    def read_view(self, name: str, version: int) -> dict[str, Any] | None:
        return _read(os.path.join(self.view_directory(name, version), VIEW_FILE))

    def view_versions(self, name: str) -> list[int]:
        return self._versions(self._directory(VIEWS, name))

    def delete_view(self, name: str, version: int) -> None:
        """Deletes a view whose training datasets are deleted."""
        directory = self.view_directory(name, version)
        with contextlib.suppress(FileNotFoundError):
            os.unlink(os.path.join(directory, VIEW_FILE))
        for number in self._versions(self._training_datasets(name, version)):
            self.forget_training_dataset(name, version, number)
        for each in (os.path.join(directory, TRAINING_DATASETS), directory):
            with contextlib.suppress(OSError):
                os.rmdir(each)

    # Training datasets.

    def _training_datasets(self, name: str, version: int) -> str:
        return os.path.join(self.view_directory(name, version), TRAINING_DATASETS)

    def claim_training_dataset(self, name: str, version: int) -> int:
        if self.read_view(name, version) is None:
            raise errors.FeatureViewError(
                f"feature view {name}, version {version}, is not in the registry any more"
            )
        directory = self._training_datasets(name, version)
        os.makedirs(directory, exist_ok=True)
        while True:
            number = max(self._versions(directory), default=0) + 1
            path = os.path.join(directory, f"{number}.json")
            with contextlib.suppress(FileExistsError), open(path, "x"):
                return number

    def last_training_dataset(self, name: str, version: int) -> int:
        """The highest version number given out, 0 before the first."""
        return max(self._versions(self._training_datasets(name, version)), default=0)

    def write_training_dataset(
        self, name: str, version: int, number: int, document: Mapping[str, Any]
    ) -> None:
        write_document(
            os.path.join(self._training_datasets(name, version), f"{check_version(number)}.json"),
            document,
        )

    def read_training_datasets(self, name: str, version: int) -> dict[int, dict[str, Any]]:
        directory = self._training_datasets(name, version)
        documents = {}
        for number in self._versions(directory):
            path = os.path.join(directory, f"{number}.json")
            # Empty while the version is taken and its data is being read, and
            # after it was deleted.
            with contextlib.suppress(FileNotFoundError):
                if os.path.getsize(path):
                    documents[number] = _read(path)
        return {number: document for number, document in documents.items() if document}

    def delete_training_dataset(self, name: str, version: int, number: int) -> None:
        """Empties the document of a version, so that its number stays taken."""
        with contextlib.suppress(FileNotFoundError):
            os.truncate(
                os.path.join(
                    self._training_datasets(name, version), f"{check_version(number)}.json"
                ),
                0,
            )

    def forget_training_dataset(self, name: str, version: int, number: int) -> None:
        """Gives back the number of a version that was not made."""
        with contextlib.suppress(FileNotFoundError):
            os.unlink(
                os.path.join(
                    self._training_datasets(name, version), f"{check_version(number)}.json"
                )
            )

    # Transformation functions.

    def add_function(
        self, name: str, version: int | None, document: Mapping[str, Any], first: int = 1
    ) -> int:
        """Keeps a function under the version given, or the next one from `first`."""
        directory = self._directory(FUNCTIONS, name)
        os.makedirs(directory, exist_ok=True)
        if version is not None:
            check_version(version)
        while True:
            number = version or max([first - 1, *self._versions(directory)]) + 1
            try:
                publish_document(os.path.join(directory, f"{number}.json"), document)
            except FileExistsError:
                if version is None:
                    continue
                raise errors.TransformationError(
                    f"transformation function {name}, version {version}, exists already"
                ) from None
            return number

    def read_functions(self, name: str) -> dict[int, dict[str, Any]]:
        directory = self._directory(FUNCTIONS, name)
        documents = {
            number: _read(os.path.join(directory, f"{number}.json"))
            for number in self._versions(directory)
        }
        return {number: document for number, document in documents.items() if document}

    def function_names(self) -> list[str]:
        try:
            entries = os.listdir(os.path.join(self.path, FUNCTIONS))
        except FileNotFoundError:
            return []
        return sorted(entry for entry in entries if _NAME.fullmatch(entry))

    def delete_function(self, name: str, version: int) -> None:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(
                os.path.join(self._directory(FUNCTIONS, name), f"{check_version(version)}.json")
            )
