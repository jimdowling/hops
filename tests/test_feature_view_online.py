# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
import asyncio
import threading

import numpy as np
import pandas as pd
import polars as pl
import pytest

import hops
from hops import errors, serving
from hops._feature_view_online import _vectors
from hops.udf import udf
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


@udf(float, mode="python")
def share(balance, daily_limit):
    return balance / daily_limit


@udf(int, mode="python")
def events_in(tx_collect):
    return len(tx_collect)


@udf(float, mode="python")
def halved(balance):
    return balance / 2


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
    return hops.FeatureView("accounts", flat_query(), 1, connection=db, **roles)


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
    return hops.FeatureView("recent", query, 1, connection=db)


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
        with pytest.warns(DeprecationWarning, match="`entry` is deprecated"):
            assert fv.get_feature_vector(entry={"account_id": 2}) == flat_vector(2)
        with pytest.raises(TypeError, match="both serving_keys and entry"):
            fv.get_feature_vector({"account_id": 2}, entry={"account_id": 2})
        with pytest.raises(TypeError, match="needs serving_keys"):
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
        fv = hops.FeatureView("big", query, 1, connection=db)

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
        fv = hops.FeatureView("food", query, 1, connection=db)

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
        fv = hops.FeatureView("accounts", flat_query(), 1)

        with pytest.raises(errors.FeatureViewError, match="no connection"):
            fv.get_feature_vector({"account_id": 1})

    def test_the_connection_of_the_root_table_serves_a_view_without_one(self, db):
        shared = hops.Table(accounts.schema, connection=db)
        fv = hops.FeatureView("plans", shared.select(["plan"]), 1)

        assert fv.get_feature_vector({"account_id": 1}) == ["gold"]


class TestPassedFeatures:
    def test_they_replace_what_is_read(self, db):
        fv = flat_view(db)
        vector = fv.get_feature_vector({"account_id": 1}, {"plan": "trial", "daily_limit": 7})

        assert vector == [1, "trial", 7, *flat_vector(1)[3:]]

    def test_a_table_whose_features_are_all_passed_is_not_read(self, db):
        fv = flat_view(db)
        missing = next(
            row["account_id"] for row in ACCOUNTS if flat_vector(row["account_id"])[2] is None
        )
        with pytest.raises(errors.MissingFeaturesError):
            fv.get_feature_vector({"account_id": missing})
        db.requests.clear()

        vector = fv.get_feature_vector({"account_id": missing}, {"daily_limit": 5})

        assert vector[2] == 5
        read = [name for kind, *rest in db.requests if kind == "batch" for name, *_ in rest[0]]
        assert not any("limits" in str(name) for name in read)

    def test_without_an_entry_when_everything_is_passed(self, db):
        fv = hops.FeatureView("plans", accounts.select(["plan"]), connection=db)

        assert fv.get_feature_vector(passed_features={"plan": "gold"}) == ["gold"]
        assert fv.get_feature_vectors(passed_features=[{"plan": "a"}, {"plan": "b"}]) == [
            ["a"],
            ["b"],
        ]
        assert db.requests == []
        with pytest.raises(errors.EntryError):
            fv.get_feature_vector(passed_features={"no_feature": 1})

    def test_one_dict_for_each_entry(self, db):
        fv = flat_view(db)
        entries = [{"account_id": 1}, {"account_id": 2}]

        first, second = fv.get_feature_vectors(entries, [None, {"plan": "trial"}])
        assert first == flat_vector(1) and second == [2, "trial", *flat_vector(2)[2:]]
        with pytest.raises(errors.EntryError, match="1 were given for 2 entries"):
            fv.get_feature_vectors(entries, [{"plan": "trial"}])


class TestHopsworksArguments:
    def test_the_async_reads(self, db):
        fv = flat_view(db)
        seen = []
        fv.get_feature_vector = lambda **given: seen.append((threading.get_ident(), given)) or [1]
        fv.get_feature_vectors = lambda **given: seen.append((threading.get_ident(), given)) or [2]

        async def both():
            return await asyncio.gather(
                fv.get_feature_vector_async(serving_keys={"account_id": 1}),
                fv.get_feature_vectors_async(serving_keys=[{"account_id": 1}]),
            )

        assert asyncio.run(both()) == [[1], [2]]
        assert all(thread != threading.get_ident() for thread, _ in seen)

    def test_what_chooses_a_client_of_hopsworks_has_no_effect(self, db):
        fv = flat_view(db)
        fv.init_serving(external=True, init_rest_client=True, default_client="rest", n_processes=4)

        assert fv.get_feature_vector(
            {"account_id": 1}, external=False, force_rest_client=True, n_processes=2
        ) == flat_vector(1)
        with pytest.raises(errors.NotSupportedError, match="`force_sql_client`"):
            fv.get_feature_vector({"account_id": 1}, force_sql_client=True)
        with pytest.raises(errors.NotSupportedError, match="`logging_data`"):
            fv.get_feature_vectors([{"account_id": 1}], logging_data=True)
        with pytest.raises(errors.NotSupportedError, match="`feature_logger`"):
            fv.init_serving(feature_logger=object())
        with pytest.raises(TypeError, match="no_such"):
            fv.init_serving(no_such=1)

    def test_large_integers_stay_exact_beside_a_missing_one(self):
        rows = [{"id": 2**53 + 1, "n": 1}, {"id": None, "n": None}]
        frame = _vectors(rows, ["id", "n"], "pandas", batch=True)

        assert frame["id"].tolist() == [2**53 + 1, pd.NA]
        assert frame["n"].dtype == float
        rows[0]["id"] = 2**64 - 1
        assert _vectors(rows, ["id"], "pandas", batch=True)["id"][0] == 2**64 - 1


class TestStages:
    """What a read with a stage of the functions left out reads and returns."""

    def view(self, db, **roles):
        query = accounts.select(["plan", "balance"]).join(
            limits.select(["daily_limit"]), on=["account_id"]
        )
        roles.setdefault("transformation_functions", [share])
        return hops.FeatureView(
            "staged", query, 1, connection=db, inference_helper_columns=["daily_limit"], **roles
        )

    def test_the_helper_of_a_function_that_does_not_run_is_not_read(self, db):
        fv = self.view(db)

        # Account 3 has no row in limits.
        for more in ({"on_demand_features": False}, {}):
            vector = fv.get_feature_vector({"account_id": 3}, transform=False, **more)
            assert vector == ["free", 7.25]
        with pytest.raises(errors.MissingFeaturesError, match="daily_limit"):
            fv.get_feature_vector({"account_id": 3})
        assert fv.get_feature_vector({"account_id": 1})[-1] == 100.5 / 500

    def test_a_request_parameter_replaces_nothing_when_no_function_runs(self, db):
        vector = self.view(db).get_feature_vector(
            {"account_id": 1}, request_parameters={"balance": 3.0}, transform=False
        )

        assert vector == ["gold", 100.5]


class TestCollectedAlone:
    """Vectors with collected features only, which are lists of lists too."""

    @pytest.mark.parametrize("role", ["transformation_functions", "on_demand_functions"])
    def test_a_vector_is_not_a_batch(self, db, role):
        fv = hops.FeatureView(
            "events",
            tx.select(["amount"]).collect(2),
            1,
            connection=db,
            **{role: [events_in]},
        )
        apply = fv.transform if role == "transformation_functions" else None
        apply = apply or fv.compute_on_demand_features
        raw = {"transform": False, "on_demand_features": False}
        entries = [{"account_id": key} for key in (1, 2, 99)]

        singles = [fv.get_feature_vector(entry, **raw, allow_missing=True) for entry in entries]
        batch = fv.get_feature_vectors(entries, **raw, allow_missing=True)

        assert [len(vector[0]) for vector in singles] == [2, 1, 0]
        assert [apply(vector)[-1] for vector in singles] == [2, 1, 0]
        assert [vector[-1] for vector in apply(batch)] == [2, 1, 0]
        assert [vector[-1] for vector in apply(batch[:1])] == [2]

    def test_a_batch_of_one_vector_stays_a_batch(self, db):
        fv = hops.FeatureView(
            "plain", accounts.select(["balance"]), 1, connection=db, on_demand_functions=[halved]
        )

        assert fv.compute_on_demand_features([[2.0]]) == [[2.0, 1.0]]
        assert fv.compute_on_demand_features([2.0]) == [2.0, 1.0]
