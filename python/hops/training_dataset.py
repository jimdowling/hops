# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""Training dataset versions: what a feature view records of each read of
training data, so that the read can be repeated, and the files of the versions
that are written to storage."""

from __future__ import annotations

import base64
import os
import random
import re
import uuid
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from numbers import Real
from typing import TYPE_CHECKING, Any

from hops import errors
from hops.filter import Filter, Logic
from hops.sql.offline import _instant
from hops.udf import FeatureStatistics

if TYPE_CHECKING:
    import pyarrow as pa

    from hops.filter import Tables

TRAIN = "train"
VALIDATION = "validation"
TEST = "test"

IN_MEMORY = "IN_MEMORY_TRAINING_DATASET"
FILES = "FILES_TRAINING_DATASET"

DATA_FORMATS = ("parquet", "csv", "tsv")

# The getter for a version, by its number of splits.
GETTERS = {
    0: "get_training_data",
    2: "get_train_test_split",
    3: "get_train_validation_test_split",
}


@dataclass(frozen=True)
class TrainingDatasetFeature:
    """A feature of a feature view or of a training dataset. `type` is a
    Hopsworks feature type."""

    name: str
    type: str | None
    index: int
    label: bool = False
    inference_helper_column: bool = False
    training_helper_column: bool = False


@dataclass(frozen=True)
class TrainingDatasetSplit:
    """One part of a training dataset: a share of the rows, or the rows with
    an event time from `start_time` on and before `end_time`, both in UTC
    without a zone and None where the part has no bound."""

    name: str
    percentage: float | None = None
    start_time: datetime | None = None
    end_time: datetime | None = None

    @property
    def split_type(self) -> str:
        return "TIME_SERIES_SPLIT" if self.percentage is None else "RANDOM_SPLIT"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "percentage": self.percentage,
            "startTime": _text(self.start_time),
            "endTime": _text(self.end_time),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> TrainingDatasetSplit:
        return cls(
            value["name"],
            value.get("percentage"),
            _time(value.get("startTime")),
            _time(value.get("endTime")),
        )


@dataclass(frozen=True)
class TrainingDataset:
    """One version of the training data of a feature view: how it was read,
    not the rows.

    `event_start_time` and `event_end_time` bound the event time of its rows;
    a version with time splits has the bounds in `splits`. `snapshots` is the
    Iceberg snapshot of each table, by (database, table) of RonDB, None for a
    table that had none; `read_at` the instant, in UTC, that windows of
    aggregates are counted back from. `statistics` are those that the
    transformation functions were fitted with. `location` and `files` are set
    for a version that was written to storage. `transformed` is false for one
    that was read without the model-dependent functions.
    """

    name: str
    version: int = 0
    description: str = ""
    event_start_time: datetime | None = None
    event_end_time: datetime | None = None
    splits: tuple[TrainingDatasetSplit, ...] = ()
    seed: int | None = None
    extra_filter: Filter | Logic | None = None
    snapshots: Mapping[tuple[str, str], int | None] | None = None
    read_at: datetime | None = None
    statistics: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    location: str | None = None
    data_format: str | None = None
    files: Mapping[str, str] = field(default_factory=dict)
    # The roles of the columns in the files, and the Arrow schema of those that
    # a text file does not keep.
    columns: Mapping[str, Sequence[str]] = field(default_factory=dict)
    arrow_schema: str | None = None
    transformed: bool = True

    @property
    def training_dataset_type(self) -> str:
        return IN_MEMORY if self.location is None else FILES

    @property
    def train_split(self) -> str | None:
        """The split that statistics are computed on, None without splits."""
        return TRAIN if self.splits else None

    @property
    def time_splits(self) -> bool:
        return bool(self.splits) and self.splits[0].percentage is None

    def check_getter(self, splits: int) -> None:
        """Ported from FeatureViewEngine._get_training_data."""
        if len(self.splits) != splits:
            raise ValueError(
                f"Incorrect `get` method is used. Use `feature_view.{GETTERS[len(self.splits)]}` "
                "instead."
            )

    def to_dict(self) -> dict[str, Any]:
        """A JSON document that `from_dict` reads back. Raises TypeError for a
        filter value that has no JSON form."""
        extra_filter = self.extra_filter
        if isinstance(extra_filter, Filter):
            extra_filter = Logic(Logic.SINGLE, left_f=extra_filter)
        return {
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "eventStartTime": _text(self.event_start_time),
            "eventEndTime": _text(self.event_end_time),
            "splits": [split.to_dict() for split in self.splits],
            "seed": self.seed,
            "extraFilter": None if extra_filter is None else extra_filter.to_dict(),
            "snapshots": [
                {"database": database, "table": table, "snapshot": snapshot}
                for (database, table), snapshot in (self.snapshots or {}).items()
            ],
            "readAt": _text(self.read_at),
            "statistics": {name: dict(values) for name, values in self.statistics.items()},
            "location": self.location,
            "dataFormat": self.data_format,
            "files": dict(self.files),
            "columns": {role: list(names) for role, names in self.columns.items()},
            "arrowSchema": self.arrow_schema,
            "transformed": self.transformed,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any], tables: Tables | None = None) -> TrainingDataset:
        return cls(
            name=value["name"],
            version=value["version"],
            description=value.get("description") or "",
            event_start_time=_time(value.get("eventStartTime")),
            event_end_time=_time(value.get("eventEndTime")),
            splits=tuple(TrainingDatasetSplit.from_dict(split) for split in value["splits"]),
            seed=value.get("seed"),
            extra_filter=Logic.from_dict(value.get("extraFilter"), tables),
            snapshots={
                (each["database"], each["table"]): each["snapshot"] for each in value["snapshots"]
            },
            read_at=_time(value.get("readAt")),
            statistics=value.get("statistics") or {},
            location=value.get("location"),
            data_format=value.get("dataFormat"),
            files=value.get("files") or {},
            columns=value.get("columns") or {},
            arrow_schema=value.get("arrowSchema"),
            transformed=value.get("transformed", True),
        )


class Statistics:
    """The statistics of a training dataset version."""

    def __init__(
        self, version: int, before_transformation: bool, values: Mapping[str, Mapping[str, Any]]
    ) -> None:
        self.training_dataset_version = version
        self.before_transformation = before_transformation
        self.feature_descriptive_statistics = [
            FeatureStatistics(name, statistics) for name, statistics in values.items()
        ]

    def to_dict(self) -> dict[str, dict[str, Any]]:
        """The statistics of each feature, by its name."""
        return {each.feature_name: each.to_dict() for each in self.feature_descriptive_statistics}

    def __repr__(self) -> str:
        names = [each.feature_name for each in self.feature_descriptive_statistics]
        return f"Statistics(training dataset version {self.training_dataset_version}, {names})"


def _text(value: datetime | None) -> str | None:
    return None if value is None else value.isoformat()


def _time(value: str | None) -> datetime | None:
    return None if value is None else datetime.fromisoformat(value)


# Ported from _check_timestamp_format_from_date_string of hopsworks_common/util.py.
_DATE_FORMATS = {
    8: "%Y%m%d",
    10: "%Y%m%d%H",
    12: "%Y%m%d%H%M",
    14: "%Y%m%d%H%M%S",
    17: "%Y%m%d%H%M%S%f",
}


def event_time(value: Any) -> datetime | None:
    """A time as the Hopsworks API takes it, as a datetime in UTC without a
    zone; None for None and an empty string.

    A datetime without a zone is in UTC. A string is a date, optionally with
    hours, minutes, seconds and milliseconds, in the forms Hopsworks reads, or
    an ISO text. A number is seconds since the epoch when its whole part has at
    most ten digits, and milliseconds otherwise.
    Ported from _convert_event_time_to_timestamp.
    """
    if value is None or value == "":
        return None
    if isinstance(value, str):
        digits = re.sub(r"[/\- :.]", "", value)
        if digits.isascii() and digits.isdigit() and len(digits) in _DATE_FORMATS:
            return datetime.strptime(digits, _DATE_FORMATS[len(digits)])
    elif isinstance(value, Real) and not isinstance(value, bool):
        if value == 0:
            raise ValueError("Event time should be greater than 0.")
        value = value if isinstance(value, float) else int(value)
        if len(str(int(value))) <= 10:
            value *= 1000
    instant = _instant(value)
    if instant.tzinfo is not None:
        instant = instant.astimezone(timezone.utc).replace(tzinfo=None)
    return instant


def _apart(before: str, ends: datetime | None, after: str, starts: datetime | None) -> None:
    """Raises for a part that starts before the part before it ends: the rows
    between the two times would be in both."""
    if ends is not None and starts is not None and starts < ends:
        raise ValueError(
            f"`{after}_start` is before `{before}_end`: the rows between them would be in "
            f"the {before} part and in the {after} part"
        )


def two_splits(
    test_size: float | None,
    train_start: Any,
    train_end: Any,
    test_start: Any,
    test_end: Any,
) -> dict[str, Any]:
    """The bounds and splits of `TrainingDataset` for a train and a test part.
    Ported from FeatureView._validate_train_test_split and
    TrainingDataset._set_time_splits."""
    first, end, start, last = map(event_time, (train_start, train_end, test_start, test_end))
    if end or start:
        _apart(TRAIN, end, TEST, start)
        return {
            "splits": (
                TrainingDatasetSplit(TRAIN, None, first, end or start),
                TrainingDatasetSplit(TEST, None, start or end, last),
            )
        }
    if not _share(test_size):
        raise ValueError(
            "Invalid split input. You should specify either `test_size` or (`train_end` or "
            "`test_start`). `test_size` should be between 0 and 1 if specified."
        )
    return {
        "event_start_time": first,
        "event_end_time": last,
        "splits": (
            TrainingDatasetSplit(TRAIN, 1 - test_size),
            TrainingDatasetSplit(TEST, test_size),
        ),
    }


def three_splits(
    validation_size: float | None,
    test_size: float | None,
    train_start: Any,
    train_end: Any,
    validation_start: Any,
    validation_end: Any,
    test_start: Any,
    test_end: Any,
) -> dict[str, Any]:
    """As `two_splits`, with a validation part.
    Ported from FeatureView._validate_train_validation_test_split."""
    first, end, middle, middle_end, start, last = map(
        event_time, (train_start, train_end, validation_start, validation_end, test_start, test_end)
    )
    if (end or middle) and (middle_end or start):
        _apart(TRAIN, end, VALIDATION, middle)
        _apart(VALIDATION, middle_end, TEST, start)
        return {
            "splits": (
                TrainingDatasetSplit(TRAIN, None, first, end or middle),
                TrainingDatasetSplit(VALIDATION, None, middle or end, middle_end or start),
                TrainingDatasetSplit(TEST, None, start or middle_end, last),
            )
        }
    inner = end or middle or middle_end or start
    if inner or not (
        _share(validation_size) and _share(test_size) and validation_size + test_size < 1
    ):
        raise ValueError(
            "Invalid split input. You should specify either (`validation_size` and `test_size`) "
            "or ((`train_end` or `validation_start`) and (`validation_end` or `test_start`)). "
            "`validation_size`, `test_size` and the sum of both should be between 0 and 1 if "
            "specified."
        )
    return {
        "event_start_time": first,
        "event_end_time": last,
        "splits": (
            TrainingDatasetSplit(TRAIN, 1 - validation_size - test_size),
            TrainingDatasetSplit(VALIDATION, validation_size),
            TrainingDatasetSplit(TEST, test_size),
        ),
    }


def _share(size: Any) -> bool:
    return isinstance(size, (int, float)) and not isinstance(size, bool) and 0 < size < 1


def new_seed() -> int:
    return random.SystemRandom().randrange(2**31)


def random_parts(
    table: pa.Table, sizes: Sequence[float], seed: int, identity: Collection[str]
) -> list[pa.Table]:
    """`table` in random parts: the training part first, then one part per
    size, each with its share of the rows rounded to whole rows.

    The rows are shuffled from the order of their values in the columns of
    `identity`: a query gives its rows in no defined order, and a seed has to
    give the same parts whatever order they came in and whichever other
    columns were read with them.
    """
    order = _canonical_order(table, identity)
    random.Random(seed).shuffle(order)
    counts = [int(table.num_rows * size + 0.5) for size in sizes]
    start = table.num_rows - sum(counts)
    parts = [table.take(order[:start])]
    for count in counts:
        parts.append(table.take(order[start : start + count]))
        start += count
    return parts


def _canonical_order(table: pa.Table, identity: Collection[str]) -> list[int]:
    import pyarrow as pa
    import pyarrow.compute as pc

    columns = []
    for name in table.column_names:
        if name not in identity:
            continue
        column = table.column(name)
        if pa.types.is_nested(column.type):
            # Arrow sorts no nested values; their text orders them as well as
            # any order would.
            column = pa.array([repr(value) for value in column.to_pylist()], pa.large_string())
        columns.append(column)
    places = [f"c{at}" for at in range(len(columns))]
    keys = [(place, "ascending") for place in places]
    return pc.sort_indices(pa.table(columns, names=places), sort_keys=keys).to_pylist()


# The files of a version.


def _filesystem(location: str) -> tuple[Any, str]:
    from pyarrow import fs

    if "://" in location:
        return fs.FileSystem.from_uri(location)
    return fs.LocalFileSystem(), os.path.abspath(location)


def check_data_format(data_format: str) -> str:
    data_format = (data_format or "parquet").lower()
    if data_format not in DATA_FORMATS:
        raise errors.NotSupportedError(
            f"training data is written as {', '.join(DATA_FORMATS)}, not {data_format!r}"
        )
    return data_format


def directory_name(name: str, view_version: int, version: int, identity: str | None) -> str:
    """The directory of the files of one training dataset version. With
    `identity`, that of the view in its registry, it is of that view alone: a
    view made again under the name and version of a deleted one writes
    elsewhere, also where a write of the old one never finished and left
    files."""
    directory = f"{name}_{view_version}_{version}"
    return directory if identity is None else f"{directory}_{identity[:8]}"


def delete_unfinished(location: str, name: str, view_version: int, identity: str | None) -> None:
    """Deletes the directories under the local directory `location` that a
    view in a registry wrote training data to. Those of its versions are
    deleted with them; left are those of a write that ended before its version
    was kept."""
    import shutil

    if identity is None or not os.path.isdir(location):
        return
    start, end = f"{name}_{view_version}_", f"_{identity[:8]}"
    for entry in os.listdir(location):
        if entry.startswith(start) and entry.endswith(end):
            number = entry[len(start) : -len(end)]
            if number.isascii() and number.isdigit():
                shutil.rmtree(os.path.join(location, entry), ignore_errors=True)


def write_files(
    dataset: TrainingDataset, parts: Mapping[str, pa.Table], *, again: bool = False
) -> TrainingDataset:
    """Writes each part as one file under `dataset.location` and returns the
    dataset with its files. The directory has to be empty or not there, unless
    the files are written `again`; those that are there then stay. No two
    writes give a file the same name, so that a saved view whose files were
    deleted never takes those of another dataset for its own. A file has its
    name only once it is whole."""
    import pyarrow as pa
    from pyarrow import csv, fs, parquet

    filesystem, directory = _filesystem(dataset.location)
    if not again:
        selector = fs.FileSelector(directory, allow_not_found=True)
        if filesystem.get_file_info(selector):
            raise errors.FeatureViewError(
                f"{dataset.location} holds files already; training data is written to a "
                "directory of its own"
            )
    schema = next(iter(parts.values())).schema
    if dataset.data_format != "parquet":
        nested = [each.name for each in schema if pa.types.is_nested(each.type)]
        if nested:
            raise errors.FeatureViewError(
                f"a {dataset.data_format} file cannot hold the columns {nested}, whose values "
                "are lists or structs; write the training data as parquet"
            )
    files = {}
    written = []
    number = f"0-{uuid.uuid4().hex}"
    try:
        for name, part in parts.items():
            path = f"{directory}/{name}/part-{number}.{dataset.data_format}"
            filesystem.create_dir(f"{directory}/{name}", recursive=True)
            temporary = path + ".tmp"
            written += [temporary, path]
            with filesystem.open_output_stream(temporary) as stream:
                if dataset.data_format == "parquet":
                    parquet.write_table(part, stream)
                else:
                    csv.write_csv(part, stream, csv.WriteOptions(delimiter=_delimiter(dataset)))
            files[name] = path
        for path in files.values():
            filesystem.move(path + ".tmp", path)
    except BaseException:
        for path in written:
            if filesystem.get_file_info(path).type != fs.FileType.NotFound:
                filesystem.delete_file(path)
        raise
    return replace(
        dataset,
        files=files,
        arrow_schema=base64.b64encode(schema.serialize().to_pybytes()).decode("ascii"),
    )


def _delimiter(dataset: TrainingDataset) -> str:
    return "\t" if dataset.data_format == "tsv" else ","


def read_files(dataset: TrainingDataset) -> dict[str, pa.Table]:
    import pyarrow as pa
    from pyarrow import csv, parquet

    if not dataset.files:
        raise errors.FeatureViewError(
            f"the files of training dataset version {dataset.version} were purged; "
            "recreate_training_dataset writes them again"
        )
    filesystem, _ = _filesystem(dataset.location)
    schema = pa.ipc.read_schema(pa.py_buffer(base64.b64decode(dataset.arrow_schema)))
    parts = {}
    for name, path in dataset.files.items():
        with filesystem.open_input_file(path) as stream:
            if dataset.data_format == "parquet":
                parts[name] = parquet.read_table(stream)
            else:
                parts[name] = csv.read_csv(
                    stream,
                    parse_options=csv.ParseOptions(
                        delimiter=_delimiter(dataset), newlines_in_values=True
                    ),
                    convert_options=csv.ConvertOptions(
                        column_types=schema,
                        strings_can_be_null=True,
                        # A missing value is written as nothing and an empty
                        # string as two quotes.
                        null_values=[""],
                        quoted_strings_can_be_null=False,
                    ),
                )
    return parts


def delete_files(dataset: TrainingDataset) -> TrainingDataset:
    """Deletes the files that were written for the dataset, and the
    directories they leave empty. Nothing else under the location is touched."""
    from pyarrow import fs

    if not dataset.files:
        return dataset
    filesystem, directory = _filesystem(dataset.location)
    for path in dataset.files.values():
        if filesystem.get_file_info(path).type != fs.FileType.NotFound:
            filesystem.delete_file(path)
    for each in [*(path.rpartition("/")[0] for path in dataset.files.values()), directory]:
        selector = fs.FileSelector(each, allow_not_found=True)
        exists = filesystem.get_file_info(each).type == fs.FileType.Directory
        if exists and not filesystem.get_file_info(selector):
            filesystem.delete_dir(each)
    return replace(dataset, files={})


def now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


__all__ = [
    "Statistics",
    "TrainingDataset",
    "TrainingDatasetFeature",
    "TrainingDatasetSplit",
]
