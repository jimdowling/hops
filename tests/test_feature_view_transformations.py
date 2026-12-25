# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""Transformation functions on a feature view: one view, read online from a
stand-in for RonDB and offline from a table in memory, gives a model the same
values in both, with the statistics of its training rows, also after it was
saved and loaded."""

import json
import os
import statistics
from datetime import datetime
from decimal import Decimal

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pytest

import hops
from hops import errors, serving
from hops.offline import TableOffline
from hops.transformation import (
    MODEL_DEPENDENT,
    ON_DEMAND,
    TransformationError,
    TransformationStatistics,
    TransformedFeature,
)
from hops.udf import udf
from offline_cases import mirror_table
from rest_standin import Standin
from test_serving import FakeConnection

OF_AGE = TransformationStatistics("age")
OF_COUNTRY = TransformationStatistics("country")

customers = hops.Table.declare(
    "shop",
    "customers",
    {
        "customer_id": "bigint",
        "country": "varchar(2)",
        "age": "int",
        "credit": "decimal(10,2)",
        "joined": "datetime(6)",
        "segment": "varchar(8)",
        "basket": "double",
        "churned": "boolean",
    },
    ["customer_id"],
)
FIELDS = {
    "customer_id": pa.int64(),
    "country": pa.string(),
    "age": pa.int32(),
    "credit": pa.decimal128(10, 2),
    "joined": pa.timestamp("us"),
    "segment": pa.string(),
    "basket": pa.float64(),
    "churned": pa.bool_(),
}
CUSTOMERS = [
    {
        "customer_id": n,
        "country": ("se", "no", "dk", "se", "fi")[n % 5],
        "age": 20 + 3 * n,
        "credit": Decimal(f"{n * 100}.50"),
        "joined": datetime(2026, 1, n),
        "segment": "ab"[n % 2],
        "basket": 12.5 * n,
        "churned": n % 3 == 0,
    }
    for n in range(1, 13)
]
CUSTOMERS.append({**dict.fromkeys(FIELDS), "customer_id": 13, "churned": False})
BY_ID = {row["customer_id"]: row for row in CUSTOMERS}
NAMES = ["customer_id", "credit", "basket_per_year", "tag", "age_scaled", "country", "tenure"]


# The value of the basket at hand divided by the age: the basket comes with
# the request online, and is a column of the training rows.
@udf(float, mode="arrow")
def basket_per_year(basket, age):
    return pc.divide(basket, pc.cast(age, pa.float64()))


@udf(str, mode="python")
def tag(segment, country):
    return None if segment is None or country is None else f"{segment}-{country}"


@udf(float, drop=["age"])
def scaled_age(age, statistics=OF_AGE):
    if age is None:
        return None
    return (age - statistics.age.mean) / statistics.age.std_dev


@udf(int, mode="python")
def country(country, statistics=OF_COUNTRY):
    known = statistics.country.unique_values
    if country is None:
        return None
    return known.index(country) if country in known else -1


@udf(int, drop=["joined"], mode="arrow")
def days_since(joined):
    return pc.days_between(joined, pa.scalar(datetime(2026, 2, 1), pa.timestamp("us")))


@udf(int, drop=["churned"], mode="python")
def as_number(churned):
    return None if churned is None else int(churned)


@pytest.fixture(autouse=True)
def requests_in_turn(monkeypatch):
    monkeypatch.setattr(serving, "_at_once", lambda calls: [call() for call in calls])


@pytest.fixture
def db():
    connection = FakeConnection(customers)
    connection.insert(customers, CUSTOMERS)
    return connection


def lake():
    return TableOffline({("shop", "customers"): mirror_table(FIELDS, CUSTOMERS)})


def view(connection=None, **changed):
    given = {
        "labels": ["churned"],
        "inference_helper_columns": ["segment"],
        "training_helper_columns": ["basket"],
        "on_demand_functions": [basket_per_year, tag],
        "transformation_functions": [
            scaled_age("age").alias("age_scaled"),
            country,
            days_since("joined").alias("tenure"),
            as_number("churned").alias("target"),
        ],
        **changed,
    }
    return hops.FeatureView("churn", 1, customers.select_all(), connection=connection, **given)


def expected(customer_id, train_ids):
    """The transformed vector of a customer, computed here from the rows,
    with the statistics of the customers `train_ids`."""
    row = BY_ID[customer_id]
    train = [BY_ID[n] for n in train_ids]
    ages = [each["age"] for each in train if each["age"] is not None]
    countries = sorted({each["country"] for each in train if each["country"] is not None})
    if row["age"] is None:
        return [customer_id, None, None, None, None, None, None]
    return [
        customer_id,
        row["credit"],
        row["basket"] / row["age"],
        f"{row['segment']}-{row['country']}",
        (row["age"] - statistics.mean(ages)) / statistics.stdev(ages),
        countries.index(row["country"]) if row["country"] in countries else -1,
        (datetime(2026, 2, 1) - row["joined"]).days,
    ]


def baskets(*ids):
    return [{"basket": BY_ID[n]["basket"]} for n in ids]


def by_customer(table):
    return {row["customer_id"]: list(row.values()) for row in table.to_pylist()}


class TestTheView:
    def test_its_functions_with_the_names_of_their_outputs(self):
        fv = view()

        assert [(f.name, f.kind, f.output_names) for f in fv.on_demand_functions] == [
            ("basket_per_year", ON_DEMAND, ("basket_per_year",)),
            ("tag", ON_DEMAND, ("tag",)),
        ]
        assert [(f.name, f.kind, f.output_names) for f in fv.transformation_functions] == [
            ("scaled_age", MODEL_DEPENDENT, ("age_scaled",)),
            ("country", MODEL_DEPENDENT, ("country",)),
            ("days_since", MODEL_DEPENDENT, ("tenure",)),
            ("as_number", MODEL_DEPENDENT, ("target",)),
        ]
        assert fv.request_parameters == ("basket",)

    def test_the_features_of_a_transformed_vector(self):
        fv = view()

        assert fv.transformed_features == (
            TransformedFeature("customer_id", "bigint"),
            TransformedFeature("credit", "decimal(10,2)"),
            TransformedFeature("basket_per_year", "double"),
            TransformedFeature("tag", "string"),
            TransformedFeature("age_scaled", "double"),
            TransformedFeature("country", "bigint"),
            TransformedFeature("tenure", "bigint"),
        )
        assert [feature.name for feature in fv.vector_features] == [
            "customer_id",
            "country",
            "age",
            "credit",
            "joined",
        ]

    def test_a_view_without_functions_has_its_vector_features(self):
        fv = hops.FeatureView("plain", 1, customers.select(["customer_id", "age"]))

        assert fv.transformation_functions == fv.on_demand_functions == ()
        assert fv.request_parameters == () and fv.statistics == {}
        assert [(f.name, f.type) for f in fv.transformed_features] == [
            (f.name, f.type) for f in fv.vector_features
        ]

    def test_functions_that_cannot_work_on_the_view_are_refused_when_it_is_made(self):
        with pytest.raises(TransformationError, match="'height', which the transformation"):
            view(transformation_functions=[scaled_age("height")])
        with pytest.raises(errors.FeatureViewError, match="reads the label 'churned'"):
            view(on_demand_functions=[as_number])
        with pytest.raises(TransformationError, match="define one with the decorator hops.udf"):
            view(transformation_functions=[len])

    def test_a_collected_or_aggregated_feature_is_an_input_like_any_other(self):
        orders = hops.Table.declare(
            "shop",
            "orders",
            {"customer_id": "bigint", "ts": "datetime(6)", "amount": "int"},
            ["customer_id", "ts"],
            event_time="ts",
        )

        @udf(float, mode="python")
        def mean_order(amount_sum, count):
            return amount_sum / count if count else None

        query = customers.select(["customer_id"]).join(
            orders.select([]).aggregate({"amount": ["sum"], "*": ["count"]}), on=["customer_id"]
        )
        fv = hops.FeatureView("orders", 1, query, transformation_functions=[mean_order])

        assert [feature.name for feature in fv.transformed_features] == [
            "customer_id",
            "amount_sum",
            "count",
            "mean_order_amount_sum_count_",
        ]


class TestOnline:
    def test_a_vector_is_transformed(self, db):
        fv = view(db)
        fv.fit_statistics(pa.Table.from_pylist(CUSTOMERS, schema=pa.schema(list(FIELDS.items()))))

        vector = fv.get_feature_vector({"customer_id": 3}, request_parameters={"basket": 37.5})

        assert vector == pytest.approx(expected(3, BY_ID))
        assert [type(value) for value in vector] == [int, Decimal, float, str, float, int, int]

    def test_an_inference_helper_that_a_function_reads_is_read_with_the_vector(self, db):
        fv = view(db)
        fv.statistics = {"age": {"mean": 0.0, "std_dev": 1.0}, "country": {"unique_values": []}}

        fv.get_feature_vector({"customer_id": 3}, request_parameters={"basket": 1.0})

        assert db.batches() == [
            [("customers", {"customer_id": 3}, ("country", "age", "credit", "joined", "segment"))]
        ]
        assert fv.get_inference_helper({"customer_id": 3}, "dict") == {"segment": "b"}

    def test_vectors_as_frames_and_arrays_have_the_transformed_columns(self, db):
        fv = view(db)
        fv.fit_statistics(lake().read(fv.resolved))
        entries = [{"customer_id": 2}, {"customer_id": 13}, {"customer_id": 5}]
        parameters = [*baskets(2), {"basket": None}, *baskets(5)]

        vectors = fv.get_feature_vectors(entries, request_parameters=parameters)
        frame = fv.get_feature_vectors(entries, request_parameters=parameters, return_type="pandas")
        array = fv.get_feature_vectors(entries, request_parameters=parameters, return_type="numpy")

        assert vectors == [pytest.approx(expected(n, BY_ID)) for n in (2, 13, 5)]
        assert list(frame.columns) == NAMES and frame["tenure"].tolist()[::2] == [30, 27]
        assert array.shape == (3, 7) and array[0].tolist() == vectors[0]
        empty = fv.get_feature_vectors([], return_type="pandas")
        assert list(empty.columns) == NAMES and len(empty) == 0

    def test_one_set_of_parameters_is_for_every_entry(self, db):
        fv = view(db, transformation_functions=[])
        entries = [{"customer_id": 1}, {"customer_id": 2}]

        vectors = fv.get_feature_vectors(entries, request_parameters={"basket": 46.0})

        assert [vector[-2] for vector in vectors] == [2.0, 46.0 / 26]

    def test_without_transform_the_vector_has_the_on_demand_features(self, db):
        fv = view(db)

        vector = fv.get_feature_vector(
            {"customer_id": 4}, request_parameters={"basket": 64.0}, transform=False
        )
        frame = fv.get_feature_vector(
            {"customer_id": 4},
            request_parameters={"basket": 64.0},
            transform=False,
            return_type="pandas",
        )

        assert vector == [4, "fi", 32, Decimal("400.50"), datetime(2026, 1, 4), 2.0, "a-fi"]
        assert list(frame.columns) == [
            "customer_id",
            "country",
            "age",
            "credit",
            "joined",
            "basket_per_year",
            "tag",
        ]

    def test_a_parameter_that_the_request_does_not_give_is_named(self, db):
        fv = view(db)

        with pytest.raises(TransformationError, match=r"basket_per_year reads \['basket'\]"):
            fv.get_feature_vector({"customer_id": 3})
        with pytest.raises(TransformationError, match="2 were given for 1 feature vectors"):
            fv.get_feature_vectors([{"customer_id": 3}], request_parameters=baskets(1, 2))

    def test_an_entry_gives_what_the_vector_does_not_hold(self, db):
        @udf(int, mode="python")
        def key_plus_age(customer_id, age):
            return customer_id + age

        query = customers.select(["age"])
        fv = hops.FeatureView("ages", 1, query, connection=db, on_demand_functions=[key_plus_age])

        assert fv.request_parameters == ("customer_id",)
        assert fv.get_feature_vector({"customer_id": 2}) == [26, 28]

    def test_statistics_that_are_not_fitted_are_an_error_at_the_read(self, db):
        fv = view(db)

        with pytest.raises(TransformationError, match=r"statistics of \['age'\].*not fitted"):
            fv.get_feature_vector({"customer_id": 3}, request_parameters={"basket": 1.0})

    def test_a_context_reaches_the_functions(self, db):
        @udf(float, mode="python")
        def discounted(credit, context):
            return float(credit) * context["factor"]

        query = customers.select(["customer_id", "credit"])
        fv = hops.FeatureView(
            "credit", 1, query, connection=db, transformation_functions=[discounted("credit")]
        )
        entries = [{"customer_id": 1}, {"customer_id": 2}]

        one = fv.get_feature_vector(entries[0], transformation_context={"factor": 2})
        many = fv.get_feature_vectors(entries, transformation_context={"factor": 0.5})

        assert one == [1, Decimal("100.5"), 201.0]
        assert [vector[-1] for vector in many] == [50.25, 100.25]


class TestOffline:
    def test_batch_data_is_what_the_vectors_are(self, db):
        fv = view(db)
        fv.fit_statistics(lake().read(fv.resolved))

        batch = fv.get_batch_data(offline=lake(), return_type="arrow")
        vectors = fv.get_feature_vectors(
            [{"customer_id": n} for n in BY_ID],
            request_parameters=[{"basket": row["basket"]} for row in CUSTOMERS],
        )

        assert batch.column_names == NAMES
        assert by_customer(batch) == {vector[0]: vector for vector in vectors}
        assert by_customer(batch) == {n: pytest.approx(expected(n, BY_ID)) for n in BY_ID}

    def test_return_types(self):
        fv = view()
        fv.fit_statistics(lake().read(fv.resolved))

        frame = fv.get_batch_data(offline=lake())
        polars = fv.get_batch_data(offline=lake(), return_type="polars")

        assert isinstance(frame, pd.DataFrame) and list(frame.columns) == NAMES
        assert polars.columns == NAMES and polars.height == 13

    def test_untransformed_data_has_the_on_demand_features(self):
        fv = view()

        batch = fv.get_batch_data(offline=lake(), return_type="arrow", transformed=False)
        features, labels = fv.training_data(offline=lake(), return_type="arrow", transformed=False)

        assert (
            batch.column_names
            == features.column_names
            == [
                "customer_id",
                "country",
                "age",
                "credit",
                "joined",
                "basket_per_year",
                "tag",
            ]
        )
        assert labels.column_names == ["churned"]
        assert by_customer(batch)[4][-2:] == [50.0 / 32, "a-fi"]
        # Nothing was fitted for a read that applies no function with statistics.
        assert fv.statistics == {}

    def test_training_data_fits_the_statistics_on_its_rows(self):
        fv = view()

        features, labels = fv.training_data(offline=lake(), return_type="arrow")

        assert features.column_names == NAMES and labels.column_names == ["target"]
        assert by_customer(features) == {n: pytest.approx(expected(n, BY_ID)) for n in BY_ID}
        ids = features.column("customer_id").to_pylist()
        assert labels.column("target").to_pylist() == [int(BY_ID[n]["churned"]) for n in ids]
        assert fv.statistics["age"]["count"] == 12 and fv.statistics["age"]["num_null_values"] == 1
        assert fv.statistics["country"]["unique_values"] == ["dk", "fi", "no", "se"]

    def test_a_split_fits_the_statistics_on_the_training_part(self, db):
        fv = view(db)

        x_train, x_test, y_train, y_test = fv.train_test_split(
            0.25, offline=lake(), seed=5, return_type="arrow"
        )
        train_ids = x_train.column("customer_id").to_pylist()
        test_ids = x_test.column("customer_id").to_pylist()
        ages = [BY_ID[n]["age"] for n in train_ids if BY_ID[n]["age"] is not None]

        assert (len(train_ids), len(test_ids)) == (10, 3)
        assert fv.statistics["age"]["mean"] == pytest.approx(statistics.mean(ages))
        assert fv.statistics["age"]["std_dev"] == pytest.approx(statistics.stdev(ages))
        assert fv.statistics["age"]["count"] == len(ages)
        assert set(fv.statistics) == {"age", "country"}
        # Both parts are transformed with the statistics of the training part.
        assert by_customer(x_train) == {n: pytest.approx(expected(n, train_ids)) for n in train_ids}
        assert by_customer(x_test) == {n: pytest.approx(expected(n, train_ids)) for n in test_ids}
        assert y_train.column_names == y_test.column_names == ["target"]
        # And so is a vector read online afterwards.
        for n in test_ids:
            vector = fv.get_feature_vector({"customer_id": n}, request_parameters=baskets(n)[0])
            assert vector == pytest.approx(expected(n, train_ids))

    def test_statistics_that_are_there_are_kept(self):
        fv = view()
        fv.train_test_split(0.25, offline=lake(), seed=5)
        fitted = fv.statistics

        x_train, _, _, _ = fv.train_test_split(0.5, offline=lake(), seed=6, return_type="arrow")
        fv.training_data(offline=lake())

        assert fv.statistics == fitted
        assert x_train.num_rows == 6
        # Fitting again is asked for.
        fv.fit_statistics(pa.table({"age": pa.array([1, 3], pa.int32()), "country": ["se", "se"]}))
        assert fv.statistics["age"]["mean"] == 2.0
        assert fv.statistics["country"]["unique_values"] == ["se"]

    def test_three_parts(self):
        fv = view()

        parts = fv.train_validation_test_split(
            0.25, 0.25, offline=lake(), seed=2, return_type="arrow"
        )
        train_ids = parts[0].column("customer_id").to_pylist()

        assert [part.num_rows for part in parts] == [7, 3, 3, 7, 3, 3]
        for features in parts[:3]:
            ids = features.column("customer_id").to_pylist()
            assert by_customer(features) == {n: pytest.approx(expected(n, train_ids)) for n in ids}
        assert [labels.column_names for labels in parts[3:]] == [["target"]] * 3

    def test_statistics_set_by_hand_are_used_and_not_fitted_over(self):
        fv = view()
        fv.statistics = {
            "age": {"mean": 20.0, "std_dev": 3.0},
            "country": {"unique_values": ["se"]},
        }

        x_train, _, _, _ = fv.train_test_split(0.25, offline=lake(), seed=5, return_type="arrow")

        rows = {row["customer_id"]: row for row in x_train.to_pylist()}
        assert all(row["age_scaled"] == pytest.approx(n) for n, row in rows.items() if n != 13)
        assert {row["country"] for row in rows.values()} <= {0, -1, None}
        assert fv.statistics["age"] == {"mean": 20.0, "std_dev": 3.0}

    def test_a_parameter_of_the_request_that_is_no_feature_of_the_view(self):
        fv = hops.FeatureView(
            "no_basket",
            1,
            customers.select(["customer_id", "age"]),
            on_demand_functions=[basket_per_year],
        )

        assert fv.request_parameters == ("basket",)
        with pytest.raises(TransformationError, match="training helper column") as error:
            fv.get_batch_data(offline=lake())
        assert "basket_per_year reads ['basket']" in str(error.value)

    def test_the_batch_query_is_the_statement_that_batch_data_runs(self):
        class Recording(TableOffline):
            statements = ()

            def execute(self, statement):
                self.statements = (*self.statements, statement)
                return super().execute(statement)

        offline = Recording({("shop", "customers"): mirror_table(FIELDS, CUSTOMERS)})
        fv = view(transformation_functions=[])

        fv.get_batch_data(offline=offline)
        statement = fv.get_batch_query(offline=offline)

        assert statement == offline.statements[-1]
        # The helper columns that the on-demand functions read are selected.
        assert '"basket"' in statement and '"segment"' in statement
        assert '"churned"' not in statement

    def test_the_batch_query_of_a_view_whose_vector_is_computed(self):
        fv = hops.FeatureView(
            "basket",
            1,
            customers.select(["basket", "age"]),
            training_helper_columns=["basket", "age"],
            on_demand_functions=[basket_per_year],
        )

        assert [feature.name for feature in fv.transformed_features] == ["basket_per_year"]
        assert fv.get_batch_query().startswith(
            'SELECT "fg0"."basket" AS "basket", "fg0"."age" AS "age"\n'
        )
        batch = fv.get_batch_data(offline=lake(), return_type="arrow")
        assert batch.column_names == ["basket_per_year"] and batch.num_rows == 13

    def test_a_context_reaches_the_functions(self):
        @udf(float, mode="arrow")
        def discounted(credit, context):
            return pc.multiply(pc.cast(credit, pa.float64()), context["factor"])

        query = customers.select(["customer_id", "credit", "churned"])
        fv = hops.FeatureView(
            "credit", 1, query, labels=["churned"], transformation_functions=[discounted]
        )
        context = {"factor": 2.0}

        batch = fv.get_batch_data(
            offline=lake(), return_type="arrow", transformation_context=context
        )
        features, _ = fv.training_data(
            offline=lake(), return_type="arrow", transformation_context=context
        )
        parts = fv.train_test_split(
            0.5, offline=lake(), return_type="arrow", transformation_context=context
        )

        for table in (batch, features, parts[0], parts[1]):
            for customer_id, credit, discounted_credit in by_customer(table).values():
                if customer_id != 13:
                    assert discounted_credit == float(credit) * 2 == customer_id * 200 + 1.0


class TestSavedView:
    @staticmethod
    def fitted(connection=None):
        fv = view(connection)
        fv.train_test_split(0.25, offline=lake(), seed=5)
        return fv

    def test_what_a_file_holds_of_a_function(self, tmp_path):
        fv = self.fitted()
        fv.save(tmp_path / "churn.json")
        document = json.loads((tmp_path / "churn.json").read_text(encoding="utf-8"))

        assert document == fv.to_dict() and document["formatVersion"] == 2
        assert document["onDemandFunctions"][0] == {
            "name": "basket_per_year",
            "sourceCode": (
                "import pyarrow as pa\n"
                "import pyarrow.compute as pc\n"
                "\n"
                "\n"
                "def basket_per_year(basket, age):\n"
                "    return pc.divide(basket, pc.cast(age, pa.float64()))\n"
            ),
            "executionMode": "arrow",
            "outputTypes": ["double"],
            "transformationFunctionArgumentNames": ["basket", "age"],
            "transformationFeatures": ["basket", "age"],
            "droppedArgumentNames": [],
            "statisticsArgumentNames": [],
            "outputColumnNames": ["basket_per_year"],
        }
        scaled = document["transformationFunctions"][0]
        assert scaled["sourceCode"] == (
            "def scaled_age(age, statistics=OF_AGE):\n"
            "    if age is None:\n"
            "        return None\n"
            "    return (age - statistics.age.mean) / statistics.age.std_dev\n"
        )
        assert (scaled["executionMode"], scaled["droppedArgumentNames"]) == ("default", ["age"])
        assert (scaled["statisticsArgumentNames"], scaled["outputColumnNames"]) == (
            ["age"],
            ["age_scaled"],
        )
        assert [f["outputColumnNames"] for f in document["transformationFunctions"]] == [
            ["age_scaled"],
            ["country"],
            ["tenure"],
            ["target"],
        ]
        assert document["statistics"] == fv.statistics
        assert set(document["statistics"]) == {"age", "country"}

    def test_a_loaded_view_transforms_as_the_saved_one(self, db, tmp_path):
        fv = self.fitted(db)
        fv.save(tmp_path / "churn.json")
        document = json.loads((tmp_path / "churn.json").read_text(encoding="utf-8"))

        loaded = hops.FeatureView.from_dict(document, connection=db)

        assert loaded.to_dict() == fv.to_dict()
        assert loaded.statistics == fv.statistics
        assert loaded.transformed_features == fv.transformed_features
        assert loaded.request_parameters == fv.request_parameters
        assert loaded.transformation_functions[0].udf.function is not scaled_age.function
        entries = [{"customer_id": n} for n in BY_ID]
        parameters = [{"basket": row["basket"]} for row in CUSTOMERS]
        assert loaded.get_feature_vectors(
            entries, request_parameters=parameters
        ) == fv.get_feature_vectors(entries, request_parameters=parameters)
        assert by_customer(
            loaded.get_batch_data(offline=lake(), return_type="arrow")
        ) == by_customer(fv.get_batch_data(offline=lake(), return_type="arrow"))
        again = [
            part.to_pylist()
            for part in loaded.train_test_split(0.25, offline=lake(), seed=5, return_type="arrow")
        ]
        assert again == [
            part.to_pylist()
            for part in fv.train_test_split(0.25, offline=lake(), seed=5, return_type="arrow")
        ]

    def test_a_view_is_saved_before_its_statistics_are_fitted(self, db):
        fv = view(db)

        loaded = hops.FeatureView.from_dict(json.loads(json.dumps(fv.to_dict())), connection=db)

        assert loaded.statistics == {}
        loaded.statistics = self.fitted().statistics
        vector = loaded.get_feature_vector({"customer_id": 3}, request_parameters=baskets(3)[0])
        assert len(vector) == len(NAMES) and vector[3] == "b-se"

    def test_a_function_that_cannot_be_saved_leaves_no_file(self, tmp_path):
        factor = 2

        @udf(int, mode="python")
        def times(age):
            return age * factor

        fv = view(transformation_functions=[times])

        with pytest.raises(TransformationError, match=r"times reads the variables \['factor'\]"):
            fv.save(tmp_path / "churn.json")
        assert os.listdir(tmp_path) == []

    def test_a_view_of_the_first_format_is_read(self):
        document = view(on_demand_functions=[], transformation_functions=[]).to_dict()
        for key in ("transformationFunctions", "onDemandFunctions", "statistics"):
            del document[key]

        loaded = hops.FeatureView.from_dict(document | {"formatVersion": 1})

        assert loaded.transformation_functions == loaded.on_demand_functions == ()
        assert loaded.to_dict()["formatVersion"] == 2
        with pytest.raises(errors.FeatureViewError, match="format version 3"):
            hops.FeatureView.from_dict(document | {"formatVersion": 3})

    def test_loading_a_view_executes_the_imports_in_it(self):
        document = view().to_dict()
        document["onDemandFunctions"][1]["sourceCode"] = (
            "import a_module_that_is_not_there\n" + document["onDemandFunctions"][1]["sourceCode"]
        )

        with pytest.raises(ModuleNotFoundError, match="a_module_that_is_not_there"):
            hops.FeatureView.from_dict(document)

    def test_a_view_whose_file_holds_other_code_is_refused(self):
        document = view().to_dict()
        document["onDemandFunctions"][1]["sourceCode"] += "raise RuntimeError('this ran')\n"

        with pytest.raises(TransformationError, match="only import statements and"):
            hops.FeatureView.from_dict(document)

    def test_the_snapshots_of_a_training_read_are_saved(self):
        class Pinned(TableOffline):
            @property
            def snapshots(self):
                return {("shop", "customers"): 123}

        fv = view(on_demand_functions=[], transformation_functions=[])
        assert fv.to_dict()["trainingSnapshots"] == []
        fv.training_data(offline=Pinned({("shop", "customers"): mirror_table(FIELDS, CUSTOMERS)}))

        document = json.loads(json.dumps(fv.to_dict()))
        loaded = hops.FeatureView.from_dict(document)

        assert document["trainingSnapshots"] == [
            {"database": "shop", "table": "customers", "snapshot": 123}
        ]
        assert loaded.training_snapshots == fv.training_snapshots == {("shop", "customers"): 123}
        assert loaded.to_dict() == fv.to_dict()
        del document["trainingSnapshots"]
        assert hops.FeatureView.from_dict(document).training_snapshots == {}


class TestThroughAConnection:
    @pytest.fixture
    def server(self):
        standin = Standin()
        yield standin
        standin.close()

    def test_a_view_is_made_saved_and_loaded_with_its_functions(self, server, tmp_path):
        connection = server.connection()
        fv = connection.create_feature_view(
            "churn",
            2,
            customers.select(["customer_id", "age", "country", "segment"]),
            inference_helper_columns=["segment"],
            transformation_functions=[scaled_age("age").alias("age_scaled")],
            on_demand_functions=[tag],
        )
        fv.statistics = {"age": {"mean": 20.0, "std_dev": 4.0}}
        fv.save(tmp_path / "churn.json")
        server.reply(customers.schema.to_json())

        loaded = connection.load_feature_view(tmp_path / "churn.json")

        assert [f.name for f in loaded.transformation_functions] == ["scaled_age"]
        assert [f.name for f in loaded.on_demand_functions] == ["tag"]
        assert loaded.statistics == {"age": {"mean": 20.0, "std_dev": 4.0}}
        for served in (fv, loaded):
            server.found({"age": 32, "country": "no", "segment": "a"})
            assert served.get_feature_vector({"customer_id": 7}) == [7, "no", "a-no", 3.0]
        read = server.requests[-1].operations[0]["body"]["readColumns"]
        assert read == [{"column": "age"}, {"column": "country"}, {"column": "segment"}]
