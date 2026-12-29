# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""Training dataset versions of a feature view: what one records, reading it
again, its files, and the choice of its statistics for serving."""

import os
import statistics
import warnings
from datetime import date, datetime, timezone

import pyarrow as pa
import pytest

import hops
from hops import errors
from hops.errors import FeatureViewError, NotSupportedError, SnapshotError, VersionWarning
from hops.offline import MIRROR, Offline, Relation, TableOffline
from hops.training_dataset import event_time, two_splits
from hops.udf import TransformationStatistics, udf
from offline_cases import append_table, mirror_table
from test_feature_view_offline import (
    CASE_CHANGES,
    CASE_FIELDS,
    CASES,
    EXPECTED,
    LABELS,
    PROFILE_CHANGES,
    PROFILE_FIELDS,
    cases,
    hour,
    lake,
    profiles,
    view,
)

pytestmark = pytest.mark.filterwarnings("ignore::hops.errors.VersionWarning")
AT = {row["case_id"]: row["ts"] for row in CASES}


@udf(float, drop=["amount"])
def scaled(amount, statistics=TransformationStatistics("amount")):
    return (amount - statistics.amount.mean) / statistics.amount.std_dev


def scaled_view(**roles):
    return view(transformation_functions=[scaled], **roles)


def ids(part):
    return part.column("case_id").to_pylist()


def arrow(method, *args, **kwargs):
    return method(*args, offline=lake(), dataframe_type="arrow", **kwargs)


class TestTimes:
    @pytest.mark.parametrize(
        ("value", "wanted"),
        [
            (None, None),
            ("", None),
            ("20260131", datetime(2026, 1, 31)),
            ("2026-01-31", datetime(2026, 1, 31)),
            ("2026-01-31 12", datetime(2026, 1, 31, 12)),
            ("2026/01/31 12:30:05", datetime(2026, 1, 31, 12, 30, 5)),
            ("2026-01-31T12:30:05+02:00", datetime(2026, 1, 31, 10, 30, 5)),
            (1769860800, datetime(2026, 1, 31, 12)),
            (1769860800000, datetime(2026, 1, 31, 12)),
            (date(2026, 1, 31), datetime(2026, 1, 31)),
            (datetime(2026, 1, 31, 12, tzinfo=timezone.utc), datetime(2026, 1, 31, 12)),
        ],
    )
    def test_the_forms_of_a_time(self, value, wanted):
        assert event_time(value) == wanted

    def test_zero_is_refused(self):
        with pytest.raises(ValueError, match="greater than 0"):
            event_time(0)


class TestTimeSplits:
    def test_two_parts_at_a_time(self):
        x_train, x_test, y_train, y_test = arrow(view().train_test_split, test_start=hour(30))

        assert sorted(ids(x_train)) == [n for n in sorted(AT) if AT[n] < hour(30)]
        assert sorted(ids(x_test)) == [n for n in sorted(AT) if AT[n] >= hour(30)]
        for x, y in ((x_train, y_train), (x_test, y_test)):
            assert y.column("is_fraud").to_pylist() == [LABELS[n] for n in ids(x)]
            assert {n: row for n, row in zip(ids(x), x.to_pylist())} == {
                n: EXPECTED[n] for n in ids(x)
            }

    def test_a_gap_between_the_parts_is_in_neither(self):
        x_train, x_test, *_ = arrow(
            view().train_test_split,
            train_start=hour(2),
            train_end=hour(10),
            test_start=hour(20),
            test_end=hour(25),
        )

        assert sorted(ids(x_train)) == list(range(2, 10))
        assert sorted(ids(x_test)) == list(range(20, 25))

    def test_three_parts(self):
        parts = arrow(
            view().train_validation_test_split, train_end=hour(10), validation_end=hour(20)
        )

        assert [sorted(ids(part)) for part in parts[:3]] == [
            list(range(1, 10)),
            list(range(10, 20)),
            list(range(20, 40)),
        ]

    def test_sizes_between_two_times(self):
        x_train, x_test, *_ = arrow(
            view().train_test_split, 0.25, train_start=hour(5), test_end=hour(25), seed=3
        )

        assert sorted(ids(x_train) + ids(x_test)) == list(range(5, 25))
        assert x_test.num_rows == 5

    def test_a_split_needs_a_size_or_a_time_between_the_parts(self):
        with pytest.raises(ValueError, match="Invalid split input"):
            two_splits(None, hour(1), "", "", hour(9))
        with pytest.raises(ValueError, match="Invalid split input"):
            arrow(view().train_validation_test_split, train_end=hour(3))

    def test_a_part_does_not_start_before_the_one_before_it_ends(self):
        with pytest.raises(ValueError, match="`test_start` is before `train_end`"):
            arrow(view().train_test_split, train_end=hour(20), test_start=hour(10))
        with pytest.raises(ValueError, match="`validation_start` is before `train_end`"):
            arrow(
                view().train_validation_test_split,
                train_end=hour(20),
                validation_start=hour(10),
                validation_end=hour(30),
            )
        with pytest.raises(ValueError, match="`test_start` is before `validation_end`"):
            arrow(
                view().train_validation_test_split,
                train_end=hour(10),
                validation_end=hour(30),
                test_start=hour(20),
            )
        # A gap between the parts is what the times say, and stays.
        x_train, x_test, *_ = arrow(
            view().train_test_split, train_end=hour(10), test_start=hour(20)
        )
        assert sorted(ids(x_train)) == list(range(1, 10))
        assert sorted(ids(x_test)) == list(range(20, 40))


class TestExtras:
    def test_keys_event_times_and_helpers_are_added_after_the_features(self):
        features, _ = arrow(
            view().training_data, primary_key=True, event_time=True, training_helper_columns=True
        )

        assert features.column_names == [
            "case_id",
            "amount",
            "tier",
            "country",
            "shop_profiles_user_id",
            # Of the primary key, an event time and a helper column.
            "updated",
            "shop_chargebacks_ts",
        ]
        by_id = {row["case_id"]: row for row in features.to_pylist()}
        assert {n: row["shop_chargebacks_ts"] for n, row in by_id.items()} == AT

    def test_they_do_not_move_a_row_to_another_part(self):
        plain = arrow(view().train_test_split, 0.3, seed=4)
        more = arrow(
            view().train_test_split, 0.3, seed=4, primary_key=True, training_helper_columns=True
        )

        assert [ids(part) for part in plain[:2]] == [ids(part) for part in more[:2]]

    def test_the_helpers_of_batch_data(self):
        frame = arrow(view().get_batch_data, inference_helper_columns=True)

        reviewers = {row["case_id"]: row["reviewer"] for row in CASES}
        assert frame.column_names == ["case_id", "amount", "tier", "country", "reviewer"]
        assert dict(zip(ids(frame), frame.column("reviewer").to_pylist())) == reviewers

    def test_an_extra_filter(self):
        fv = view()
        small = fv.get_feature("amount") < 100
        batch = arrow(fv.get_batch_data, extra_filter=small)
        features, _ = arrow(fv.training_data, extra_filter=small & (fv.get_feature("tier") > 1))

        wanted = {n for n, row in EXPECTED.items() if row["amount"] < 100}
        assert set(ids(batch)) == wanted
        assert set(ids(features)) == {n for n in wanted if (EXPECTED[n]["tier"] or 0) > 1}

    @pytest.mark.parametrize("kind", ["numpy", "python", "default", "PANDAS"])
    def test_the_other_dataframe_types(self, kind):
        data = view().get_batch_data(offline=lake(), dataframe_type=kind)

        rows = data if kind == "python" else (data if kind == "numpy" else data.values)
        assert len(rows) == 39 and {row[0] for row in rows} == set(EXPECTED)

    def test_there_is_no_spark(self):
        with pytest.raises(NotSupportedError, match="no Spark"):
            view().get_batch_data(offline=lake(), dataframe_type="spark")

    @pytest.mark.parametrize("name", ["spine", "spine_df", "lookback"])
    def test_what_is_not_supported_is_refused(self, name):
        with pytest.raises(NotSupportedError, match=f"does not support `{name}`"):
            view().training_data(offline=lake(), **{name: object()})
        with pytest.raises(TypeError, match="unexpected keyword argument 'no_such'"):
            view().training_data(offline=lake(), no_such=1)


class TestVersions:
    def test_each_read_makes_one_and_says_so(self):
        fv = view()
        with pytest.warns(VersionWarning, match="Incremented version to `1`") as caught:
            fv.training_data(offline=lake())
        assert caught[0].filename == __file__
        fv.train_test_split(0.2, offline=lake(), description="second")

        first, second = fv.get_training_datasets()
        assert (first.version, second.version, second.description) == (1, 2, "second")
        assert first.splits == () and [each.name for each in second.splits] == ["train", "test"]
        assert isinstance(second.seed, int)
        assert fv.get_last_accessed_training_dataset() == 2

    def test_a_random_split_is_read_again(self):
        fv = scaled_view()
        first = arrow(fv.train_validation_test_split, 0.2, 0.1)
        arrow(fv.train_test_split, 0.5)
        again = arrow(fv.get_train_validation_test_split, 1)

        assert [part.to_pylist() for part in again] == [part.to_pylist() for part in first]
        assert fv.get_last_accessed_training_dataset() == 1

    def test_a_filtered_read_with_bounds_is_read_again(self):
        fv = view()
        first = arrow(fv.training_data, hour(3), hour(30), extra_filter=fv.get_feature("tier") >= 2)
        again = arrow(hops.FeatureView.from_dict(fv.to_dict()).get_training_data, 1)

        assert first[0].num_rows > 0
        for before, after in zip(first, again):
            assert sorted(map(str, after.to_pylist())) == sorted(map(str, before.to_pylist()))

    def test_the_getter_has_to_fit(self):
        fv = view()
        arrow(fv.train_test_split, 0.2)

        with pytest.raises(ValueError, match=r"Use `feature_view.get_train_test_split` instead"):
            arrow(fv.get_training_data, 1)
        with pytest.raises(FeatureViewError, match=r"no training dataset version 7; it has \[1\]"):
            arrow(fv.get_train_test_split, 7)

    def test_a_read_that_fails_makes_none(self):
        fv = view()
        with pytest.raises(errors.QueryError):
            arrow(fv.training_data, extra_filter=profiles.updated > "no time")

        assert fv.get_training_datasets() == []

    def test_the_schema_and_the_statistics(self):
        fv = scaled_view()
        x_train, *_ = arrow(fv.train_test_split, 0.3, seed=2)

        schema = fv.get_training_dataset_schema(1)
        assert [(each.name, each.label) for each in schema] == [
            ("case_id", False),
            ("tier", False),
            ("country", False),
            ("scaled_amount_", False),
            ("is_fraud", True),
        ]
        amounts = [EXPECTED[n]["amount"] for n in ids(x_train)]
        fitted = fv.get_training_dataset_statistics(1, before_transformation=True).to_dict()
        assert set(fitted) == {"amount"}
        assert fitted["amount"]["mean"] == pytest.approx(statistics.mean(amounts))
        after = fv.get_training_dataset_statistics(1, offline=lake()).to_dict()
        assert after["scaled_amount_"]["mean"] == pytest.approx(0, abs=1e-9)
        assert after["scaled_amount_"]["std_dev"] == pytest.approx(1)
        assert set(after) == {each.name for each in schema}

    def test_deleting(self):
        fv = view()
        for _ in range(3):
            fv.training_data(offline=lake())
        fv.delete_training_dataset(2)
        assert [each.version for each in fv.get_training_datasets()] == [1, 3]
        fv.delete_all_training_datasets()
        assert fv.get_training_datasets() == []
        assert fv.get_last_accessed_training_dataset() is None


class TestStatisticsOfAVersion:
    def fitted(self):
        """Version 1 of the first rows and version 2 of the last."""
        fv = scaled_view()
        arrow(fv.training_data, end_time=hour(10))
        arrow(fv.training_data, start_time=hour(30))
        return fv

    @staticmethod
    def of(numbers):
        amounts = [EXPECTED[n]["amount"] for n in numbers]
        return statistics.mean(amounts), statistics.stdev(amounts)

    def scaled_batch(self, fv):
        batch = arrow(fv.get_batch_data)
        return dict(zip(ids(batch), batch.column("scaled_amount_").to_pylist()))

    @pytest.mark.parametrize("method", ["init_serving", "init_batch_scoring"])
    def test_the_version_chosen_is_used(self, method):
        fv = self.fitted()
        for version, numbers in ((1, range(1, 10)), (2, range(30, 40))):
            getattr(fv, method)(version)
            mean, deviation = self.of(numbers)
            assert self.scaled_batch(fv)[20] == pytest.approx((200 - mean) / deviation)

    def test_batch_scoring_does_not_change_what_vectors_use(self):
        fv = self.fitted()
        fv.init_serving(1)
        fv.init_batch_scoring(2)

        assert fv.statistics["amount"]["mean"] == pytest.approx(self.of(range(1, 10))[0])
        mean, deviation = self.of(range(30, 40))
        assert self.scaled_batch(fv)[20] == pytest.approx((200 - mean) / deviation)

    def test_without_a_choice_it_is_version_1_with_a_warning_once(self):
        fv = self.fitted()
        with pytest.warns(VersionWarning, match="Defaulting to version 1") as caught:
            first = self.scaled_batch(fv)
        assert caught[0].filename == __file__
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert self.scaled_batch(fv) == first

        mean, deviation = self.of(range(1, 10))
        assert first[20] == pytest.approx((200 - mean) / deviation)

    def test_statistics_set_by_hand_are_used_until_a_version_is_chosen(self):
        fv = self.fitted()
        fv.init_serving(2)
        fv.statistics = {"amount": {"mean": 0.0, "std_dev": 10.0}}
        assert self.scaled_batch(fv)[20] == 20.0
        fv.init_serving(1)
        assert self.scaled_batch(fv)[20] != 20.0

    def test_a_version_that_is_not_there(self):
        with pytest.raises(FeatureViewError, match="no training dataset version 3"):
            self.fitted().init_serving(3)

    def test_a_view_without_a_version_has_no_statistics(self):
        with pytest.raises(errors.TransformationError, match="fit"):
            arrow(scaled_view().get_batch_data)

    def test_the_choice_is_saved(self):
        fv = self.fitted()
        fv.init_serving(2)

        assert hops.FeatureView.from_dict(fv.to_dict()).statistics == fv.statistics


class TestFiles:
    @pytest.mark.parametrize("data_format", ["parquet", "csv", "tsv"])
    def test_what_is_written_is_what_a_read_in_memory_gives(self, tmp_path, data_format):
        fv = scaled_view()
        wanted = arrow(fv.train_test_split, 0.25, seed=9)
        version, job = fv.create_train_test_split(
            0.25, seed=9, location=str(tmp_path), data_format=data_format, offline=lake()
        )
        # From the files alone.
        found = fv.get_train_test_split(version, dataframe_type="arrow")

        assert (version, job) == (2, None)
        for before, after in zip(wanted, found):
            assert after.schema.equals(before.schema)
            for old, new in zip(before.to_pylist(), after.to_pylist()):
                assert new == pytest.approx(old)
        assert sorted(os.listdir(tmp_path / "fraud_1_2")) == ["test", "train"]

    def test_keys_and_helpers_are_in_the_files_and_given_when_asked(self, tmp_path):
        fv = view()
        version, _ = fv.create_training_data(location=str(tmp_path), offline=lake())
        features, labels = fv.get_training_data(version, dataframe_type="arrow")
        more, _ = fv.get_training_data(
            version, dataframe_type="arrow", event_time=True, training_helper_columns=True
        )

        assert features.column_names == ["case_id", "amount", "tier", "country"]
        assert labels.column_names == ["is_fraud"]
        assert more.column_names[4:] == ["shop_chargebacks_ts", "updated"]
        assert dict(zip(ids(more), more.column("shop_chargebacks_ts").to_pylist())) == AT

    def test_values_that_text_can_lose(self, tmp_path):
        texts = hops.Table.declare("shop", "t", {"id": "bigint", "s": "varchar(9)"}, ["id"])
        rows = [
            {"id": 1, "s": ""},
            {"id": 2, "s": None},
            {"id": 3, "s": 'a,"b'},
            {"id": 4, "s": "x\ny"},
            {"id": 5, "s": "NA"},
        ]
        offline = TableOffline(
            {("shop", "t"): mirror_table({"id": pa.int64(), "s": pa.string()}, rows)}
        )
        fv = hops.FeatureView("texts", texts.select(["id", "s"]))
        version, _ = fv.create_training_data(
            location=str(tmp_path), data_format="csv", offline=offline
        )

        features, labels = fv.get_training_data(version, dataframe_type="arrow")
        assert labels is None
        assert sorted(features.to_pylist(), key=lambda row: row["id"]) == rows

    def test_purge_recreate_and_delete(self, tmp_path):
        fv = scaled_view()
        version, _ = fv.create_training_data(location=str(tmp_path), offline=lake())
        before = fv.get_training_data(version, dataframe_type="arrow")
        (tmp_path / "of_somebody_else.txt").write_text("kept")

        fv.purge_training_data(version)
        assert os.listdir(tmp_path) == ["of_somebody_else.txt"]
        with pytest.raises(FeatureViewError, match="were purged"):
            fv.get_training_data(version)

        fv.recreate_training_dataset(version, offline=lake())
        after = fv.get_training_data(version, dataframe_type="arrow")
        assert sorted(map(str, after[0].to_pylist())) == sorted(map(str, before[0].to_pylist()))

        fv.delete_training_dataset(version)
        assert os.listdir(tmp_path) == ["of_somebody_else.txt"]
        assert fv.get_training_datasets() == []

    def test_a_place_that_holds_files_is_refused(self, tmp_path):
        (tmp_path / "fraud_1_1").mkdir()
        (tmp_path / "fraud_1_1" / "mine.txt").write_text("kept")
        fv = view()

        with pytest.raises(FeatureViewError, match="holds files already"):
            fv.create_training_data(location=str(tmp_path), offline=lake())
        assert fv.get_training_datasets() == []
        assert os.listdir(tmp_path / "fraud_1_1") == ["mine.txt"]

    def test_a_version_in_memory_has_no_files_to_write_again(self):
        fv = view()
        fv.training_data(offline=lake())
        with pytest.raises(ValueError, match="no files to write again"):
            fv.recreate_training_dataset(1, offline=lake())

    def test_a_location_or_a_registry_is_needed_and_the_format_known(self, tmp_path):
        with pytest.raises(FeatureViewError, match="give a location"):
            view().create_training_data(offline=lake())
        with pytest.raises(NotSupportedError, match="'tfrecord'"):
            view().create_training_data(
                location=str(tmp_path), data_format="tfrecord", offline=lake()
            )


class Growing(Offline):
    """Offline tables that get a snapshot at every read. A read gives the rows
    its snapshots had, and the first snapshot may expire."""

    def __init__(self):
        super().__init__()
        self.newest = 1
        self.expired = set()
        self.statements = []

    def relation(self, table):
        return Relation(("lake", table.database, table.name), MIRROR, self.newest)

    def execute(self, statement):
        self.statements.append(statement)
        fields = {"case_id": pa.int64(), "amount": pa.int32(), "is_fraud": pa.int32()}
        fields = {name: kind for name, kind in fields.items() if f'AS "{name}"' in statement}
        return pa.table({name: pa.array([1, 2], kind) for name, kind in fields.items()})

    def _has_snapshot(self, relation, snapshot):
        return snapshot not in self.expired


class TestSnapshots:
    def setup_method(self):
        query = cases.select(["case_id", "amount", "is_fraud"])
        self.fv = hops.FeatureView("fraud", query, labels=["is_fraud"])
        self.offline = Growing()

    def test_a_version_is_read_at_its_snapshots(self):
        self.fv.training_data(offline=self.offline)
        self.offline.newest = 2
        self.fv.training_data(offline=self.offline)
        self.fv.get_training_data(1, offline=self.offline)

        versions = [
            text.partition("VERSION => ")[2].partition(")")[0] for text in self.offline.statements
        ]
        assert versions == ["1", "2", "1"]
        assert self.fv.training_snapshots == {("shop", "chargebacks"): 1}

    def test_the_parts_of_a_time_split_are_read_at_one(self):
        read = self.offline.execute

        def grows(statement):
            self.offline.newest += 1
            return read(statement)

        self.offline.execute = grows
        self.fv.train_test_split(test_start=hour(9), offline=self.offline)

        assert len(self.offline.statements) == 2
        assert all("VERSION => 1)" in text for text in self.offline.statements)

    def test_a_snapshot_that_expired_is_named(self):
        self.fv.training_data(offline=self.offline)
        self.offline.newest, self.offline.expired = 2, {1}

        with pytest.raises(SnapshotError, match=r"snapshot 1 of table shop\.chargebacks"):
            self.fv.get_training_data(1, offline=self.offline)

    def test_a_table_that_was_empty_is_read_as_empty(self):
        self.offline.newest = None
        self.fv.training_data(offline=self.offline)
        self.offline.newest = 5
        self.fv.get_training_data(1, offline=self.offline)

        assert "1 = 0" in self.offline.statements[1]


def test_the_offline_tables_of_the_connection_are_the_default():
    connection = hops.connect("localhost", offline=lake())
    fv = hops.FeatureView("fraud", cases.select(["case_id"]), connection=connection)

    assert len(fv.get_batch_data()) == 39
    with pytest.raises(FeatureViewError, match=r"pass offline=hops\.offline"):
        hops.FeatureView("fraud", cases.select(["case_id"])).get_batch_data()


def test_tables_in_append_mode_are_read_as_their_newest_rows():
    offline = TableOffline(
        {
            ("shop", "chargebacks"): append_table(CASE_FIELDS, CASE_CHANGES),
            ("shop", "profiles"): append_table(PROFILE_FIELDS, PROFILE_CHANGES),
        }
    )
    assert view().training_data(offline=offline)[0].shape == (39, 4)
