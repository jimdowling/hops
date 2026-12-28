# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""What has to stay the same across the ways to one result: a version read
again, files and memory, a view that was saved, one that was deleted."""

import json
import os
import warnings

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

import hops
from hops import training_dataset
from hops._feature_view_offline import _convert
from hops.builtin_transformations import one_hot_encoder, standard_scaler
from hops.errors import FeatureViewError, TransformationError, VersionWarning
from hops.training_dataset import event_time, random_parts
from hops.udf import udf
from test_feature_view_offline import cases, hour, lake, view
from test_feature_view_online import ACCOUNTS, db, flat_view, requests_in_turn  # noqa: F401
from test_registry import answer, connect, create, server  # noqa: F401
from test_serving import accounts, owners

pytestmark = pytest.mark.filterwarnings("ignore::hops.errors.VersionWarning")


@udf(float, mode="python")
def times(amount, context):
    return float(amount * context.get("factor", 1))


@udf(int, mode="python")
def total(account_id, balance):
    return account_id + balance


@udf(int, mode="python")
def _doubled(amount):
    return amount * 2


def arrow(method, *args, **kwargs):
    return method(*args, offline=lake(), dataframe_type="arrow", **kwargs)


def rows(part):
    return part.sort_by("case_id").to_pylist()


def ids(part):
    return sorted(part.column("case_id").to_pylist())


def files_under(path):
    return {
        os.path.relpath(os.path.join(root, name), path): open(os.path.join(root, name), "rb").read()
        for root, _, names in os.walk(path)
        for name in names
    }


class TestFiles:
    def test_parts_keep_their_names_when_the_json_is_sorted(self, tmp_path):
        fv = view()
        fv.create_train_test_split(0.25, location=str(tmp_path), seed=1, offline=lake())
        loaded = hops.FeatureView.from_dict(json.loads(json.dumps(fv.to_dict(), sort_keys=True)))

        x_train, x_test, *_ = arrow(loaded.get_train_test_split, 1)

        assert x_train.num_rows > x_test.num_rows
        assert ids(x_train) == ids(arrow(fv.get_train_test_split, 1)[0])

    def test_a_recreation_that_fails_leaves_the_version_as_it_was(self, tmp_path, monkeypatch):
        fv = view(transformation_functions=[times("amount")])
        fv.create_train_test_split(0.25, location=str(tmp_path), seed=1, offline=lake())
        before = arrow(fv.get_train_test_split, 1)
        files = files_under(tmp_path)

        def full(*_):
            raise OSError("no space")

        monkeypatch.setattr(fv, "_keep_training_dataset", full)
        with pytest.raises(OSError, match="no space"):
            fv.recreate_training_dataset(1, transformation_context={"factor": 9}, offline=lake())

        assert files_under(tmp_path) == files
        assert arrow(fv.get_train_test_split, 1) == before

    def test_recreation_removes_the_files_before_it(self, tmp_path):
        fv = view(transformation_functions=[times("amount")])
        fv.create_train_test_split(0.25, location=str(tmp_path), seed=1, offline=lake())
        fv.recreate_training_dataset(1, transformation_context={"factor": 9}, offline=lake())

        assert len(files_under(tmp_path)) == 2
        amounts = arrow(fv.get_train_test_split, 1)[0].column("times_amount_").to_pylist()
        assert all(value % 9 == 0 for value in amounts)

    def test_recreation_after_a_purge_leaves_files_of_others(self, tmp_path):
        fv = view()
        fv.create_training_data(location=str(tmp_path), offline=lake())
        [path] = fv.get_training_datasets()[0].files.values()
        fv.purge_training_data(1)
        os.makedirs(os.path.dirname(path))
        with open(path, "w") as file:
            file.write("of another")

        fv.recreate_training_dataset(1, offline=lake())

        assert files_under(tmp_path)[os.path.relpath(path, tmp_path)] == b"of another"
        assert arrow(fv.get_training_data, 1)[0].num_rows == 39

    def test_a_saved_view_does_not_take_the_files_of_a_later_dataset(self, tmp_path):
        fv = view()
        fv.create_training_data(location=str(tmp_path), offline=lake())
        old = hops.FeatureView.from_dict(fv.to_dict())
        fv.delete_training_dataset(1)
        new = view()
        new.create_training_data(location=str(tmp_path), offline=lake())
        files = files_under(tmp_path)

        old.delete_training_dataset(1)

        assert files and files_under(tmp_path) == files
        assert arrow(new.get_training_data, 1)[0].num_rows == 39

    def test_a_warning_that_is_an_error_leaves_no_version(self, tmp_path):
        fv = view()
        for read, given in (
            (fv.create_training_data, {"location": str(tmp_path)}),
            (fv.training_data, {}),
        ):
            with warnings.catch_warnings():
                warnings.simplefilter("error", VersionWarning)
                with pytest.raises(VersionWarning):
                    read(offline=lake(), **given)
        assert fv.get_training_datasets() == [] and files_under(tmp_path) == {}

    def test_a_name_that_is_no_directory_is_refused(self, tmp_path):
        fv = hops.FeatureView("sales/daily", cases.select(["amount"]))
        with pytest.raises(FeatureViewError, match="sales/daily"):
            fv.create_training_data(location=str(tmp_path), offline=lake())


class TestVersions:
    def test_raw_training_data_is_read_again_raw(self):
        fv = view(transformation_functions=[standard_scaler("amount")])
        first, _ = arrow(fv.training_data, transformed=False)
        again, _ = arrow(fv.get_training_data, 1)
        loaded = hops.FeatureView.from_dict(json.loads(fv.json()))

        assert rows(again) == rows(first)
        assert rows(arrow(loaded.get_training_data, 1)[0]) == rows(first)
        names = fv.get_training_dataset_statistics(1, offline=lake()).to_dict()
        assert "standard_scaler_amount_" in names

    def test_statistics_after_transformation_take_the_context(self):
        fv = view(transformation_functions=[times("amount")])
        x, _ = arrow(fv.training_data, transformation_context={"factor": 10})
        found = fv.get_training_dataset_statistics(
            1, transformation_context={"factor": 10}, offline=lake()
        ).to_dict()
        assert found["times_amount_"]["mean"] == pytest.approx(
            np.mean(x.column("times_amount_").to_pylist())
        )

    def test_labels_are_in_the_order_they_were_declared(self, tmp_path):
        query = cases.select(["case_id", "is_fraud", "amount"])
        fv = hops.FeatureView("two", query, labels=["amount", "is_fraud"])
        _, memory = arrow(fv.training_data)
        fv.create_training_data(location=str(tmp_path), offline=lake())
        _, files = arrow(fv.get_training_data, 2)

        assert memory.column_names == files.column_names == ["amount", "is_fraud"]

    def test_an_output_does_not_stand_in_for_a_key(self, tmp_path):
        query = cases.select(["amount", "is_fraud"])
        fv = hops.FeatureView(
            "named",
            query,
            labels=["is_fraud"],
            transformation_functions=[times("amount").alias("shop_chargebacks_case_id")],
        )
        with pytest.raises(FeatureViewError, match="shop_chargebacks_case_id"):
            arrow(fv.training_data, primary_key=True)
        fv.create_training_data(location=str(tmp_path), offline=lake())
        with pytest.raises(FeatureViewError, match="shop_chargebacks_case_id"):
            arrow(fv.get_training_data, 1, primary_key=True)
        assert arrow(fv.get_training_data, 1)[0].num_rows == 39

    def test_a_deleted_version_gives_its_number_to_no_other(self):
        fv = view(transformation_functions=[standard_scaler("amount")])
        fv.training_data(offline=lake())
        fv.init_serving(1)
        fv.delete_training_dataset(1)
        fv.training_data(end_time=hour(5), offline=lake())

        assert [each.version for each in fv.get_training_datasets()] == [2]

    def test_a_saved_view_gives_the_number_of_a_deleted_version_to_no_other(self):
        fv = view(transformation_functions=[standard_scaler("amount")])
        fv.training_data(offline=lake())
        fv.init_serving(1)
        fv.delete_training_dataset(1)
        loaded = hops.FeatureView.from_dict(json.loads(json.dumps(fv.to_dict())))
        assert loaded.get_training_datasets() == []

        loaded.training_data(end_time=hour(5), offline=lake())

        assert [each.version for each in loaded.get_training_datasets()] == [2]
        # The version it served with is gone, and version 2 has other statistics.
        with pytest.raises(TransformationError, match="fit"):
            arrow(loaded.get_batch_data)
        loaded.init_serving(2)
        assert arrow(loaded.get_batch_data).num_rows

    def test_a_chosen_version_ends_the_statistics_set_by_hand(self):
        fv = view(transformation_functions=[standard_scaler("amount")])
        fv.training_data(offline=lake())
        fitted = fv.get_training_datasets()[0].statistics
        fv.statistics = {"amount": {"mean": 1000.0, "std_dev": 1.0}}
        fv.init_serving(1)
        fv.training_data(offline=lake())

        assert fv.get_training_datasets()[1].statistics == fitted

    def test_a_version_for_batch_data_leaves_those_of_vectors(self):
        fv = view(transformation_functions=[standard_scaler("amount")])
        fv.training_data(offline=lake())
        by_hand = {"amount": {"mean": 1000.0, "std_dev": 1.0}}
        fv.statistics = by_hand
        fv.init_batch_scoring(1)

        assert fv.statistics == by_hand

    def test_a_function_that_is_changed_later_does_not_change_the_view(self):
        given = times("amount")
        given.transformation_context = {"factor": 2}
        fv = view(transformation_functions=[given, one_hot_encoder("country")])
        first, _ = arrow(fv.training_data)
        given.transformation_context = {"factor": 10}

        assert rows(arrow(fv.get_training_data, 1)[0]) == rows(first)

    def test_a_saved_encoder_keeps_its_alias(self):
        fv = view(transformation_functions=[one_hot_encoder("country").alias("region")])
        first, _ = arrow(fv.training_data)
        by_hand = fv.get_training_datasets()[0].statistics
        for each in (None, by_hand):
            fv.statistics = each
            loaded = hops.FeatureView.from_dict(json.loads(fv.json()))
            assert rows(arrow(loaded.get_training_data, 1)[0]) == rows(first)
        assert "region_0" in first.column_names

    def test_columns_asked_for_besides_do_not_change_a_split(self):
        rows = {"x": [1, 1], "audit": [2, 1], "amount": [10, 20]}
        order = ["x", "amount"]
        for seed in range(8):
            with_audit = random_parts(pa.table(rows), [0.5], seed, order)
            without = random_parts(pa.table(rows).select(order), [0.5], seed, order)
            assert [part.select(order) for part in with_audit] == without

    def test_a_time_is_the_same_as_a_float(self):
        assert event_time(1769860800.0) == event_time(1769860800)
        assert event_time(1769860800000.0) == event_time(1769860800000)
        assert event_time(np.int64(1769860800)) == event_time(1769860800)


def test_the_split_orders_by_inputs_and_row_identity_only(monkeypatch):
    seen = []
    parts = random_parts

    def noted(table, sizes, seed, identity):
        seen.append(set(identity))
        return parts(table, sizes, seed, identity)

    monkeypatch.setattr(training_dataset, "random_parts", noted)
    query = cases.select(["case_id", "user_id", "amount", "is_fraud"])
    fv = hops.FeatureView(
        "helped",
        query,
        labels=["is_fraud"],
        training_helper_columns=["user_id", "amount"],
        on_demand_functions=[times("amount")],
    )
    x_train, *_ = arrow(fv.train_test_split, 0.5, seed=1, training_helper_columns=True)
    identity = {name for name in seen[0] if name.startswith("__hops_row_")}
    assert seen[0] - identity == {"case_id", "amount", "is_fraud"} and len(identity) == 2
    assert not identity & {*x_train.column_names}


class TestConversion:
    def test_large_integers_stay_exact(self):
        table = pa.table({"id": [2**53 + 1, 5], "x": [1.5, None]})

        assert _convert(table, "python") == [[2**53 + 1, 1.5], [5, None]]
        assert _convert(table, "numpy").tolist()[0] == [2**53 + 1, 1.5]

    def test_large_integers_stay_exact_beside_a_missing_one(self):
        table = pa.table({"id": pa.array([2**53 + 1, None], pa.int64()), "n": [1, None]})

        frame = _convert(table, "pandas")
        assert frame["id"].tolist() == [2**53 + 1, pd.NA] and frame["n"].dtype == float
        assert _convert(table, "numpy")[:, 0].tolist() == [2**53 + 1, None]

    def test_large_integers_beside_text_in_an_array(self):
        table = pa.table({"id": [2**53 + 1, 5], "s": ["a", "b"]})
        assert _convert(table, "numpy").tolist() == [[2**53 + 1, "a"], [5, "b"]]

    def test_a_missing_number_is_nan_in_an_array_of_numbers(self):
        found = _convert(pa.table({"id": [1, 5], "x": [1.5, None]}), "numpy")
        assert found.dtype == float and np.isnan(found[1, 1])


class TestOnline:
    def view(self, db, **roles):  # noqa: F811
        return hops.FeatureView(
            "plain", accounts.select(["account_id", "balance"]), 1, connection=db, **roles
        )

    def test_a_dataframe_is_read_by_name(self, db):  # noqa: F811
        fv = self.view(db, transformation_functions=[total])
        frame = pd.DataFrame({"note": ["x"], "balance": [2], "account_id": [1]})

        assert fv.transform(frame, return_type="list") == [1, 2, 3]
        assert list(fv.transform(frame).columns) == [
            "account_id",
            "balance",
            "total_account_id_balance_",
        ]
        with pytest.raises(FeatureViewError, match="account_id"):
            fv.transform(frame.drop(columns=["account_id"]))

    def test_on_demand_features_of_a_dataframe(self, db):  # noqa: F811
        fv = self.view(db, on_demand_functions=[total])
        frame = pd.DataFrame({"balance": [2], "account_id": [1]})

        assert fv.compute_on_demand_features(frame, return_type="list") == [1, 2, 3]
        assert fv.compute_on_demand_features(
            frame.drop(columns=["balance"]), {"balance": 5}, return_type="list"
        ) == [1, 5, 6]

    def test_a_raw_vector_has_the_passed_value(self, db):  # noqa: F811
        for roles in ({}, {"transformation_functions": [total]}):
            vector = self.view(db, **roles).get_feature_vector(
                {"account_id": 1},
                passed_features={"balance": 2},
                request_parameters={"balance": 3},
                transform=False,
                on_demand_features=False,
            )
            assert vector == [1, 2]

    def test_a_request_parameter_of_one_row_leaves_the_others(self, db):  # noqa: F811
        fv = self.view(db, on_demand_functions=[total])
        frame = pd.DataFrame({"account_id": [1, 2], "balance": [1, 2]})
        parameters = [{"balance": 10}, {}]

        assert fv.execute_odts(frame, request_parameters=parameters)["total"].tolist() == [11, 4]
        rows = fv.execute_odts(frame.to_dict("records"), request_parameters=parameters)
        assert [row["total"] for row in rows] == [11, 4]

    def test_a_joined_view_that_is_passed_whole_needs_no_key(self, db):  # noqa: F811
        query = accounts.select(["plan"]).join(
            owners.select(["country", "tier"]), on=["owner_id"], prefix="o_"
        )
        fv = hops.FeatureView("joined", query, 1, connection=db)

        passed = {"plan": "gold", "o_country": "se", "o_tier": 1}
        assert fv.get_feature_vector(passed_features=passed) == ["gold", "se", 1]
        assert db.requests == []

    def test_a_function_whose_name_starts_with_an_underscore(self):
        fv = view(transformation_functions=[_doubled])
        assert fv._doubled is fv["_doubled"]
        with pytest.raises(AttributeError):
            fv._no_such()


class TestRegistry:
    def test_a_view_that_was_replaced_is_not_changed_by_the_old_one(self, server, connect):  # noqa: F811
        create(connect(), 1)
        answer(server)
        old = connect().get_feature_view("fraud", 1)
        answer(server)
        connect().get_feature_view("fraud", 1).delete()
        new = create(connect(), 1)
        new.training_data()

        for change in (old.delete, old.update, old.training_data, old.get_training_datasets):
            with pytest.raises(FeatureViewError, match="replaced"):
                change()
        assert len(new.get_training_datasets()) == 1

    def test_an_update_writes_the_description_only(self, server, connect):  # noqa: F811
        create(connect(), 1)
        answer(server)
        fv = connect().get_feature_view("fraud", 1)
        fv.statistics = {"amount": {"mean": 1000.0, "std_dev": 1.0}}
        fv.description = "new"
        fv.update()
        answer(server)
        again = connect().get_feature_view("fraud", 1)

        assert again.description == "new" and again.statistics == {}

    def test_a_number_is_not_used_again(self, connect):  # noqa: F811
        fv = create(connect(), 1)
        fv.training_data()
        fv.delete_training_dataset(1)
        fv.training_data()

        assert [each.version for each in fv.get_training_datasets()] == [2]
        fv.delete()
        assert connect().registry.view_versions("fraud") == []

    def test_versions_of_functions(self, connect):  # noqa: F811
        connection = connect()
        for version in (0, -1, True):
            with pytest.raises(TransformationError, match="positive"):
                connection.create_transformation_function(times, version)

        @udf(int, mode="python")
        def standard_scaler(value):
            return value

        with pytest.raises(TransformationError, match="version 1"):
            connection.create_transformation_function(standard_scaler, 1)
        made = [connection.create_transformation_function(standard_scaler) for _ in range(2)]
        for each in made:
            each.save()
        assert [each.version for each in made] == [2, 3]


class TestSplitMembership:
    def tied(self):
        """Rows that differ in their key and their time only, the later the
        lower the key."""
        rows = pa.table(
            {
                "case_id": pa.array(range(1, 21), pa.int64()),
                "user_id": pa.array([1] * 20, pa.int64()),
                "ts": pa.array([hour(20 - n) for n in range(20)], pa.timestamp("us")),
                "amount": pa.array([7] * 20, pa.int32()),
                "is_fraud": pa.array([0] * 20, pa.int32()),
                "reviewer": pa.array(["r"] * 20),
            }
        )
        fv = hops.FeatureView("tied", cases.select(["amount", "is_fraud"]), 1, labels=["is_fraud"])
        return fv, hops.TableOffline({("shop", "chargebacks"): rows})

    def test_keys_and_times_that_are_asked_for_do_not_change_the_parts(self):
        fv, offline = self.tied()
        more = {"offline": offline, "dataframe_type": "arrow"}
        time = "shop_chargebacks_ts"
        first, *_ = fv.train_test_split(0.5, seed=7, event_time=True, **more)
        both, *_ = fv.get_train_test_split(1, event_time=True, primary_key=True, **more)
        bare, *_ = fv.get_train_test_split(1, **more)

        assert first.column(time) == both.column(time)
        assert bare.column_names == ["amount"]
        assert set(both.column_names) == {"amount", time, "shop_chargebacks_case_id"}

    def test_a_query_with_a_limit_makes_no_version(self):
        fv = hops.FeatureView("some", cases.select(["amount"]).limit(5), 1)

        with pytest.raises(FeatureViewError, match="has a limit"):
            fv.training_data(offline=lake())
        assert fv.get_training_datasets() == []
        assert arrow(fv.get_batch_data).num_rows == 5


def test_a_label_is_not_returned_with_the_keys_or_times_of_batch_data():
    fv = hops.FeatureView(
        "timed", cases.select(["case_id", "ts", "amount"]), 1, labels=["case_id", "ts"]
    )

    batch = arrow(fv.get_batch_data, primary_key=True, event_time=True)

    assert batch.column_names == ["amount"]


def test_a_recreation_whose_cleanup_fails_is_made(tmp_path, monkeypatch):
    fv = view(transformation_functions=[times("amount")])
    fv.create_training_data(location=str(tmp_path), offline=lake())
    [old] = fv.get_training_datasets()[0].files.values()

    def refused(dataset):
        raise PermissionError("cannot delete")

    monkeypatch.setattr(training_dataset, "delete_files", refused)
    with pytest.warns(UserWarning, match="could not all be deleted: cannot delete") as warned:
        fv.recreate_training_dataset(1, transformation_context={"factor": 9}, offline=lake())

    assert old in str(warned[0].message)
    amounts = arrow(fv.get_training_data, 1)[0].column("times_amount_").to_pylist()
    assert all(value % 9 == 0 for value in amounts)
