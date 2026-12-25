# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pandas as pd
import polars as pl
import pytest

import hops
from hops import errors, serving
from hops._feature_view_online import _vectors
from test_serving import (
    ACCOUNTS,
    LIMITS,
    TX,
    FakeConnection,
    accounts,
    expected_spend,
    limits,
    tx,
)

NAMES = ["account_id", "plan", "daily_limit", "h_count", "h_amount_sum", "h_amount_avg"]


@pytest.fixture(autouse=True)
def requests_in_turn(monkeypatch):
    monkeypatch.setattr(serving, "_at_once", lambda calls: [call() for call in calls])


@pytest.fixture
def db():
    connection = FakeConnection(accounts, limits, tx)
    connection.insert(accounts, ACCOUNTS)
    connection.insert(limits, LIMITS)
    connection.insert(tx, TX)
    return connection


def flat_query():
    return (
        accounts.select(["account_id", "plan", "balance"])
        .join(limits.select(["daily_limit"]), on=["account_id"])
        .join(
            tx.select([]).aggregate({"*": ["count"], "amount": ["sum", "avg"]}, window=3600),
            on=["account_id"],
            prefix="h_",
        )
    )


def flat_view(db, **roles):
    roles.setdefault("inference_helper_columns", ["balance"])
    return hops.FeatureView("accounts", 1, flat_query(), connection=db, **roles)


def flat_vector(account_id):
    account = next(row for row in ACCOUNTS if row["account_id"] == account_id)
    limit = next((row for row in LIMITS if row["account_id"] == account_id), {})
    recent = expected_spend(account_id)
    return [
        account_id,
        account["plan"],
        limit.get("daily_limit"),
        recent["count"],
        recent["amount_sum"],
        recent["amount_avg"],
    ]


def collect_view(db):
    query = accounts.select(["plan"]).join(
        tx.select(["amount"]).collect(2), on=["account_id"], prefix="last_"
    )
    return hops.FeatureView("recent", 1, query, connection=db)


class TestFeatureVector:
    def test_the_vector_features_in_order(self, db):
        fv = flat_view(db)

        assert [feature.name for feature in fv.vector_features] == NAMES
        assert (
            fv.get_feature_vector({"account_id": 1})
            == flat_vector(1)
            == [
                1,
                "gold",
                500,
                3,
                75,
                25.0,
            ]
        )

    def test_the_entry_can_be_named_serving_keys(self, db):
        fv = flat_view(db)

        assert fv.get_feature_vector(serving_keys={"account_id": 2}) == flat_vector(2)
        with pytest.raises(TypeError, match="two names of one argument"):
            fv.get_feature_vector({"account_id": 2}, serving_keys={"account_id": 2})
        with pytest.raises(TypeError, match="an entry is required"):
            fv.get_feature_vector()

    def test_as_numpy_pandas_and_polars(self, db):
        fv = flat_view(db)
        entry = {"account_id": 1}

        array = fv.get_feature_vector(entry, return_type="numpy")
        pandas = fv.get_feature_vector(entry, return_type="pandas")
        polars = fv.get_feature_vector(entry, return_type="polars")

        assert isinstance(array, np.ndarray) and array.tolist() == flat_vector(1)
        assert isinstance(pandas, pd.DataFrame) and list(pandas.columns) == NAMES
        assert pandas.iloc[0].tolist() == flat_vector(1)
        assert isinstance(polars, pl.DataFrame) and polars.columns == NAMES
        assert list(polars.row(0)) == flat_vector(1)

    def test_an_unknown_return_type_is_refused_before_anything_is_read(self, db):
        with pytest.raises(ValueError, match="return_type is one of list, pandas, polars, numpy"):
            flat_view(db).get_feature_vector({"account_id": 1}, return_type="dict")
        assert db.requests == []

    def test_a_missing_row_is_an_error_unless_allowed(self, db):
        fv = flat_view(db)

        with pytest.raises(errors.MissingFeaturesError, match="daily_limit"):
            fv.get_feature_vector({"account_id": 3})
        assert fv.get_feature_vector({"account_id": 3}, allow_missing=True) == flat_vector(3)

    def test_a_timeout_that_has_passed_is_an_error(self, db):
        fv = flat_view(db)
        entry = {"account_id": 1}

        for read in (
            lambda: fv.get_feature_vector(entry, timeout=0),
            lambda: fv.get_feature_vectors([entry], timeout=0),
            lambda: fv.get_inference_helper(entry, timeout=0),
            lambda: fv.get_inference_helpers([entry], timeout=0),
            lambda: collect_view(db).scan_vectors(entry, timeout=0),
        ):
            with pytest.raises(hops.UnavailableError, match="within its timeout of 0 seconds"):
                read()
        assert db.requests == []

    def test_every_read_gives_its_requests_the_time_that_is_left(self, db):
        fv = flat_view(db)
        entry = {"account_id": 1}

        fv.get_feature_vector(entry, timeout=5)
        fv.get_feature_vectors([entry], timeout=5)
        fv.get_inference_helper(entry, timeout=5)
        fv.get_inference_helpers([entry], timeout=5)
        collect_view(db).scan_vectors(entry, timeout=5)

        assert len(db.timeouts) == 7 and all(0 < timeout <= 5 for timeout in db.timeouts)

    def test_a_collected_feature_is_a_list_of_dicts(self, db):
        fv = collect_view(db)
        newest = [{"ts": row["ts"], "amount": row["amount"]} for row in TX[:2]]

        assert fv.get_feature_vector({"account_id": 1}) == ["gold", newest]
        # TestNumpyOfCollectedFeatures of hopsworks-api: the list is one element.
        array = fv.get_feature_vector({"account_id": 1}, return_type="numpy")
        assert array.shape == (2,) and array.dtype == object and array[1] == newest
        frame = fv.get_feature_vector({"account_id": 1}, return_type="pandas")
        assert frame["last_tx_collect"].iloc[0] == newest
        polars = fv.get_feature_vector({"account_id": 1}, return_type="polars")
        assert polars["last_tx_collect"].to_list() == [newest]


class TestNumpy:
    """An array of numbers only where NumPy holds every value as it is."""

    BIG = 2**53 + 1

    def test_an_integer_beside_a_float_keeps_its_digits(self, db):
        db.insert(accounts, [{"account_id": self.BIG, "plan": "big", "balance": 0.5}])
        query = accounts.select(["account_id", "balance"])
        fv = hops.FeatureView("big", 1, query, connection=db)

        assert fv.get_feature_vector({"account_id": self.BIG}) == [self.BIG, 0.5]
        array = fv.get_feature_vector({"account_id": self.BIG}, return_type="numpy")
        batch = fv.get_feature_vectors([{"account_id": self.BIG}], return_type="numpy")

        assert array.dtype == object and array.tolist() == [self.BIG, 0.5]
        assert type(array[0]) is int and batch[0, 0] == self.BIG

    @pytest.mark.parametrize(
        ("values", "kind"),
        [
            ([[1, 2], [3, 4]], "i"),
            ([[2**63 - 1, -(2**63)]], "i"),
            ([[1.5, 2.5]], "f"),
            ([[2**53, 0.5]], "f"),
            ([[True, 2]], "i"),
            ([[2**53 + 1, 0.5]], "O"),
            ([[2**64 - 1, 1]], "O"),
            ([[2**63, -1]], "O"),
            ([[1, None]], "O"),
            ([[1, "a"]], "O"),
        ],
    )
    def test_the_array_is_of_numbers_when_they_all_fit(self, values, kind):
        rows = [dict(zip("ab", row)) for row in values]

        array = _vectors(rows, ["a", "b"], "numpy", batch=True)

        assert array.dtype.kind == kind and array.tolist() == values


class TestFeatureVectors:
    ENTRIES = ({"account_id": 2}, {"account_id": 1})

    def test_one_vector_per_entry_in_order(self, db):
        fv = flat_view(db)

        assert fv.get_feature_vectors(self.ENTRIES) == [flat_vector(2), flat_vector(1)]
        assert fv.get_feature_vectors(serving_keys=self.ENTRIES) == [flat_vector(2), flat_vector(1)]

    def test_as_numpy_pandas_and_polars(self, db):
        fv = flat_view(db)

        array = fv.get_feature_vectors(self.ENTRIES, return_type="numpy")
        pandas = fv.get_feature_vectors(self.ENTRIES, return_type="pandas")
        polars = fv.get_feature_vectors(self.ENTRIES, return_type="polars")

        assert array.shape == (2, 6) and array[1].tolist() == flat_vector(1)
        assert list(pandas.columns) == NAMES and pandas["plan"].tolist() == ["free", "gold"]
        assert pandas["h_count"].tolist() == [0, 3]
        assert polars.columns == NAMES and polars["h_amount_sum"].to_list() == [None, 75]

    def test_a_batch_of_collects_as_numpy(self, db):
        array = collect_view(db).get_feature_vectors(
            [{"account_id": 1}, {"account_id": 2}], return_type="numpy"
        )

        assert array.shape == (2, 2)
        assert [len(rows) for rows in array[:, 1]] == [2, 1]

    def test_no_entries_read_nothing(self, db):
        fv = flat_view(db)

        assert fv.get_feature_vectors([]) == []
        assert fv.get_feature_vectors([], return_type="numpy").shape == (0, 6)
        assert list(fv.get_feature_vectors([], return_type="pandas").columns) == NAMES
        assert fv.get_feature_vectors([], return_type="polars").columns == NAMES
        assert db.requests == []

    def test_an_entry_is_named_in_an_error_by_its_position(self, db):
        with pytest.raises(errors.MissingFeaturesError, match="entry at 1"):
            flat_view(db).get_feature_vectors([{"account_id": 1}, {"account_id": 3}])


class TestInferenceHelpers:
    def test_the_helper_columns_of_one_entry(self, db):
        fv = flat_view(db)

        assert fv.get_inference_helper({"account_id": 1}, return_type="dict") == {"balance": 100.5}
        pandas = fv.get_inference_helper({"account_id": 1})
        assert isinstance(pandas, pd.DataFrame) and pandas.to_dict("records") == [
            {"balance": 100.5}
        ]
        polars = fv.get_inference_helper(serving_keys={"account_id": 1}, return_type="polars")
        assert polars.to_dicts() == [{"balance": 100.5}]
        assert all(len(batch) == 1 for batch in db.batches()) and db.statements() == []

    def test_the_helper_columns_of_a_batch(self, db):
        fv = flat_view(db)
        entries = [{"account_id": 2}, {"account_id": 99}]

        assert fv.get_inference_helpers(entries, return_type="dict") == [
            {"balance": 0.0},
            {"balance": None},
        ]
        assert fv.get_inference_helpers(entries)["balance"].tolist()[0] == 0.0
        assert fv.get_inference_helpers(entries, return_type="polars").columns == ["balance"]
        assert fv.get_inference_helpers([], return_type="dict") == []

    def test_a_view_without_helpers_has_none(self, db):
        fv = flat_view(db, inference_helper_columns=[])

        assert fv.get_inference_helper({"account_id": 1}, return_type="dict") == {}
        assert db.requests == []

    def test_a_list_is_not_a_return_type_of_helpers(self, db):
        with pytest.raises(ValueError, match="return_type is one of pandas, dict, polars"):
            flat_view(db).get_inference_helper({"account_id": 1}, return_type="list")


class TestScanVectors:
    def test_the_rows_of_a_collect(self, db):
        fv = collect_view(db)

        rows = fv.scan_vectors({"account_id": 1}, return_type="list")
        pandas = fv.scan_vectors(serving_keys={"account_id": 1}, limit=1)
        polars = fv.scan_vectors({"account_id": 1}, return_type="polars")

        assert [row["amount"] for row in rows] == [30, 50]
        assert list(rows[0]) == ["account_id", "ts", "amount"]
        assert isinstance(pandas, pd.DataFrame) and pandas["amount"].tolist() == [30]
        assert polars.columns == ["account_id", "ts", "amount"] and polars.height == 2

    def test_an_entity_without_rows_gives_an_empty_frame_with_the_columns(self, db):
        frame = collect_view(db).scan_vectors({"account_id": 99})

        assert list(frame.columns) == ["account_id", "ts", "amount"] and frame.empty

    def test_a_view_that_cannot_be_scanned_says_so(self, db):
        with pytest.raises(errors.FeatureViewError, match="one collected table"):
            flat_view(db).scan_vectors({"account_id": 1}, limit=5)


class TestPlan:
    def test_the_view_is_compiled_once(self, db, monkeypatch):
        compiled = []
        compile_plan = serving.compile_plan

        def counting(*arguments):
            compiled.append(arguments)
            return compile_plan(*arguments)

        monkeypatch.setattr(serving, "compile_plan", counting)
        fv = flat_view(db)
        assert compiled == []

        fv.get_feature_vector({"account_id": 1})
        fv.get_feature_vectors([{"account_id": 1}])
        fv.get_inference_helper({"account_id": 1})
        fv.get_inference_helper({"account_id": 2})

        assert len(compiled) == 2

    def test_init_serving_compiles_without_a_request(self, db):
        fv = flat_view(db)

        fv.init_serving()

        assert [type(read).__name__ for read in fv._vector_plan().reads] == [
            "PointRead",
            "PointRead",
            "AggregateRead",
        ]
        assert db.requests == []

    def test_a_view_that_cannot_be_served_is_refused_with_the_reason(self, db):
        query = tx.select([]).filter(tx.category == "food").aggregate({"*": ["count"]})
        fv = hops.FeatureView("food", 1, query, connection=db)

        with pytest.raises(errors.UnservableError, match="string column category"):
            fv.init_serving()
        with pytest.raises(errors.StringFilterOnlineError):
            fv.get_feature_vector({"account_id": 1})
        assert db.requests == []

    def test_labels_and_helpers_are_not_in_a_vector(self, db):
        fv = flat_view(
            db, labels=["plan"], inference_helper_columns=[], training_helper_columns=["balance"]
        )

        assert fv.get_feature_vector({"account_id": 1}) == [1, 500, 3, 75, 25.0]
        assert db.batches() == [[("limits", {"account_id": 1}, ("daily_limit",))]]

    def test_a_view_needs_a_connection(self):
        fv = hops.FeatureView("accounts", 1, flat_query())

        with pytest.raises(errors.FeatureViewError, match="no connection"):
            fv.get_feature_vector({"account_id": 1})

    def test_the_connection_of_the_root_table_serves_a_view_without_one(self, db):
        shared = hops.Table(accounts.schema, connection=db)
        fv = hops.FeatureView("plans", 1, shared.select(["plan"]))

        assert fv.get_feature_vector({"account_id": 1}) == ["gold"]


class TestTransformationHook:
    def test_rows_pass_through_the_hook_before_the_return_type(self, db):
        seen = []

        class Scaled(hops.FeatureView):
            def _transform_rows(self, rows, online=True):
                seen.append((online, [dict(row) for row in rows]))
                return [{"plan": row["plan"], "limit_x2": row["daily_limit"] * 2} for row in rows]

        fv = Scaled("accounts", 1, flat_query(), connection=db)

        assert fv.get_feature_vector({"account_id": 1}) == ["gold", 1000]
        frame = fv.get_feature_vectors([{"account_id": 1}, {"account_id": 2}], return_type="pandas")

        assert list(frame.columns) == ["plan", "limit_x2"] and frame["limit_x2"].tolist() == [
            1000,
            100,
        ]
        online, rows = seen[0]
        assert online is True and list(rows[0]) == [*NAMES[:2], "balance", *NAMES[2:]]
