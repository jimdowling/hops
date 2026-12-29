# Copyright 2026 Hopsworks AB
# SPDX-License-Identifier: Apache-2.0
"""Feature views, training dataset versions and transformation functions kept
in the registry of a connection, and read by another one."""

import errno
import os
import threading
from dataclasses import replace

import pytest

import hops
from hops import errors, training_dataset
from hops.builtin_transformations import standard_scaler
from hops.errors import FeatureViewError, TransformationError, VersionWarning
from hops.registry import Registry, Taken
from hops.table import Table
from hops.transformation import TransformationFunction
from hops.udf import TransformationStatistics, udf
from rest_standin import Standin
from test_feature_view_offline import cases, lake

pytestmark = pytest.mark.filterwarnings("ignore::hops.errors.VersionWarning")


@udf(float, drop=["amount"])
def scaled(amount, statistics=TransformationStatistics("amount")):
    return (amount - statistics.amount.mean) / statistics.amount.std_dev


@udf(int, mode="python")
def doubled(value):
    return value * 2


@pytest.fixture
def server():
    standin = Standin()
    yield standin
    standin.close()


@pytest.fixture
def connect(server, tmp_path):
    """Makes connections to one server with one registry, as two programs have."""

    def made():
        connection = server.connection()
        connection.registry, connection.offline = Registry(tmp_path / "registry"), lake()
        return connection

    return made


def query():
    return cases.select(["case_id", "amount", "is_fraud"])


def create(connection, version=None, **given):
    given = {"labels": ["is_fraud"], "transformation_functions": [scaled], **given}
    return connection.create_feature_view("fraud", query(), version, **given)


def answer(server, times=1):
    for _ in range(times):
        server.reply(cases.schema.to_json())


class TestViews:
    def test_another_program_gets_the_view(self, server, connect):
        fv = create(connect(), 1, description="of chargebacks")
        answer(server)
        again = connect().get_feature_view("fraud", 1)

        assert again.to_dict() == fv.to_dict() and again.description == "of chargebacks"
        assert sorted(again.get_batch_data(transformed=False)["case_id"]) == sorted(
            fv.get_batch_data(transformed=False)["case_id"]
        )

    def test_versions_count_up_and_a_warning_says_which(self, connect):
        connection = connect()
        assert create(connection).version == 1
        with pytest.warns(VersionWarning, match="incremented version to `2`") as caught:
            assert create(connection).version == 2
        assert caught[0].filename == __file__
        with pytest.raises(FeatureViewError, match="version 2, exists already"):
            create(connection, 2)

    def test_one_that_cannot_be_made_takes_no_version(self, connect):
        connection = connect()
        with pytest.raises(FeatureViewError, match="not a feature"):
            create(connection, labels=["no_such"])
        factor = 2

        @udf(int, mode="python")
        def closes_over(amount):
            return amount * factor

        with pytest.raises(TransformationError, match="factor"):
            create(connection, transformation_functions=[closes_over])

        assert create(connection).version == 1

    def test_getting_what_is_not_there(self, server, connect):
        connection = connect()
        assert connection.get_feature_view("fraud", 1) is None
        assert connection.get_feature_views("fraud") == []
        create(connection, 1)
        answer(server)
        with pytest.warns(VersionWarning, match="defaulting to `1`"):
            assert connection.get_feature_view("fraud").version == 1

    def test_every_version(self, server, connect):
        connection = connect()
        create(connection, 1), create(connection, 3)
        answer(server, 2)

        assert [fv.version for fv in connection.get_feature_views("fraud")] == [1, 3]

    def test_get_or_create(self, server, connect):
        connection = connect()
        first = connection.get_or_create_feature_view("fraud", query(), 1, description="first")
        answer(server)
        second = connection.get_or_create_feature_view("fraud", query(), 1, description="second")

        assert first.description == second.description == "first"

    def test_update_and_delete(self, server, connect):
        connection = connect()
        fv = create(connection, 1)
        fv.description = "changed"
        assert fv.update() is fv
        answer(server)
        assert connection.get_feature_view("fraud", 1).description == "changed"

        version, _ = fv.create_training_data()
        root = connection.registry.path
        [directory] = os.listdir(f"{root}/training_data")
        assert directory == f"fraud_1_{version}_{fv._registry_id[:8]}"
        fv.delete()
        assert connection.get_feature_view("fraud", 1) is None
        assert os.listdir(f"{root}/training_data") == []
        assert create(connection, 1).get_training_datasets() == []

    def test_a_changed_table_is_refused(self, server, connect):
        create(connect(), 1)
        server.reply(cases.schema.to_json() | {"primaryKey": ["user_id"]})

        with pytest.raises(FeatureViewError, match="in the registry, "):
            connect().get_feature_view("fraud", 1)

    def test_a_view_that_cannot_be_read_is_deleted_by_name(self, server, connect):
        connection = connect()
        fv = create(connection, 1)
        fv.create_training_data()
        root = connection.registry.path
        server.reply(cases.schema.to_json() | {"primaryKey": ["user_id"]})
        with pytest.raises(FeatureViewError):
            connect().get_feature_view("fraud", 1)

        hops.FeatureView.clean(connect(), "fraud", 1)

        assert os.listdir(f"{root}/training_data") == []
        assert connect().get_feature_view("fraud", 1) is None
        assert create(connect(), 1).get_training_datasets() == []
        hops.FeatureView.clean(connect(), "fraud", 7)
        with pytest.raises(TypeError, match="takes the connection"):
            hops.FeatureView.clean(1, "fraud", 1)


class TestAlteredTable:
    """A view whose schema came from the server, and a table that was altered
    or created again since."""

    SAVED = replace(cases.schema, table_id=12, schema_version=1)

    def saved(self, connect, features=("case_id", "amount", "is_fraud")):
        table = Table(self.SAVED, event_time="ts")
        return connect().create_feature_view(
            "fraud", table.select(list(features)), 1, labels=["is_fraud"]
        )

    def now(self, change, **more):
        definition = self.SAVED.to_json()
        definition["columns"] = change([dict(column) for column in definition["columns"]])
        return definition | {"schemaVersion": 2} | more

    def test_an_added_column_changes_nothing_and_is_there(self, server, connect):
        self.saved(connect)
        added = {"name": "channel", "type": {"kind": "integer", "bits": 32}, "nullable": True}
        server.reply(self.now(lambda columns: [*columns, added]))

        again = connect().get_feature_view("fraud", 1)

        [table] = again.query.tables
        assert table.schema.schema_version == 2 and table.schema.has_column("channel")
        assert [feature.name for feature in again.features] == ["case_id", "amount", "is_fraud"]

    def test_a_table_created_again_as_it_was(self, server, connect):
        self.saved(connect)
        server.reply(self.now(lambda columns: columns, tableId=40, schemaVersion=1))

        [table] = connect().get_feature_view("fraud", 1).query.tables

        assert table.schema.table_id == 40

    def test_a_column_of_another_type_is_refused(self, server, connect):
        self.saved(connect)

        def retyped(columns):
            return [
                dict(column, type={"kind": "string", "length": 20})
                if column["name"] == "amount"
                else column
                for column in columns
            ]

        server.reply(self.now(retyped))

        with pytest.raises(FeatureViewError, match="column 'amount' is .* saved as"):
            connect().get_feature_view("fraud", 1)

    def test_a_column_that_is_gone_matters_when_the_view_reads_it(self, server, connect):
        self.saved(connect)

        def without(name):
            return lambda columns: [column for column in columns if column["name"] != name]

        server.reply(self.now(without("reviewer")))
        assert connect().get_feature_view("fraud", 1).version == 1
        server.reply(self.now(without("amount")))
        with pytest.raises(FeatureViewError, match=r"shop\.chargebacks\.amount"):
            connect().get_feature_view("fraud", 1)


class TestUnfinishedTrainingData:
    """A program that ended after it wrote the files of a version and before
    it kept the version."""

    def ended_early(self, fv, monkeypatch):
        def ends(dataset):
            raise KeyboardInterrupt

        monkeypatch.setattr(training_dataset, "delete_files", lambda dataset: dataset)
        monkeypatch.setattr(fv, "_made", ends)
        with pytest.raises(KeyboardInterrupt):
            fv.create_training_data()
        monkeypatch.undo()

    def test_a_view_made_again_writes_its_first_version(self, server, connect, monkeypatch):
        connection = connect()
        fv = create(connection, 1)
        self.ended_early(fv, monkeypatch)
        root = f"{connection.registry.path}/training_data"
        [left] = os.listdir(root)
        registry = connection.registry
        # As a program does that cannot read the view: the files stay where they are.
        registry.delete_view("fraud", 1)

        again = create(connect(), 1)
        version, _ = again.create_training_data()

        assert version == 1
        assert sorted(os.listdir(root)) == sorted([left, f"fraud_1_1_{again._registry_id[:8]}"])

    def test_deleting_the_view_deletes_what_was_left(self, server, connect, monkeypatch):
        connection = connect()
        fv = create(connection, 1)
        other = connection.create_feature_view("fraud", query(), 2, labels=["is_fraud"])
        kept, _ = other.create_training_data()
        self.ended_early(fv, monkeypatch)
        root = f"{connection.registry.path}/training_data"
        assert len(os.listdir(root)) == 2

        fv.delete()

        assert os.listdir(root) == [f"fraud_2_{kept}_{other._registry_id[:8]}"]

    def test_clean_deletes_what_was_left(self, server, connect, monkeypatch):
        connection = connect()
        fv = create(connection, 1)
        self.ended_early(fv, monkeypatch)

        hops.FeatureView.clean(connection, "fraud", 1)

        assert os.listdir(f"{connection.registry.path}/training_data") == []


class TestClaims:
    """Programs that make one version of a view at once, and one that died
    while making it."""

    def test_a_version_that_was_taken_and_never_published(self, server, connect):
        connection = connect()
        assert connection.registry.claim_view("fraud", 1) == 1

        assert connection.get_feature_view("fraud", 1) is None
        assert create(connection, 1).version == 1
        with pytest.raises(Taken, match="version 1, exists already"):
            create(connection, 1)

    def test_get_or_create_of_two_programs_gives_one_view(self, server, connect, monkeypatch):
        connection = connect()
        publish = Registry.publish_view

        def late(self, name, version, document):
            monkeypatch.setattr(Registry, "publish_view", publish)
            create(connect(), 1, description="of the other program")
            publish(self, name, version, document)

        monkeypatch.setattr(Registry, "publish_view", late)
        answer(server)
        fv = connection.get_or_create_feature_view(
            "fraud", query(), 1, description="mine", labels=["is_fraud"]
        )

        assert fv.description == "of the other program"
        assert connection.registry.read_view("fraud", 1)["description"] == "of the other program"

    def test_a_file_system_without_links(self, connect, monkeypatch):
        def no_link(source, target):
            raise OSError(errno.EPERM, "Operation not permitted")

        monkeypatch.setattr(os, "link", no_link)
        connection = connect()
        assert create(connection, 1).version == 1
        with pytest.raises(Taken):
            create(connection, 1)
        first = connection.create_transformation_function(doubled, 1)
        first.save()
        with pytest.raises(TransformationError, match="exists already"):
            connection.create_transformation_function(doubled, 1).save()
        views = os.listdir(f"{connection.registry.path}/feature_views/fraud/1")
        assert views == ["view.json"]

    @pytest.mark.parametrize("name", ["../fraud", "a/b", "", "1st", "x" * 64])
    def test_a_name_is_no_path(self, connect, name):
        with pytest.raises(FeatureViewError):
            connect().get_feature_view(name, 1)

    @pytest.mark.parametrize("version", ["../../elsewhere", "1", "1/..", 0, -1, 1.0, True])
    def test_a_version_is_a_number_and_no_path(self, connect, tmp_path, version):
        connection = connect()
        with pytest.raises(FeatureViewError, match="is no version"):
            connection.get_feature_view("fraud", version)
        with pytest.raises(FeatureViewError, match="is no version"):
            connection.registry.delete_function("scaler", version)
        with pytest.raises(FeatureViewError, match="is no version"):
            connection.registry.write_training_dataset("fraud", 1, version, {})

    def test_a_connection_without_a_registry_says_what_it_needs(self, server):
        connection = server.connection()
        for call in (
            lambda: connection.get_feature_view("fraud", 1),
            lambda: connection.get_feature_views("fraud"),
            lambda: connection.get_or_create_feature_view("fraud", query(), 1),
            lambda: create(connection).delete(),
            lambda: create(connection).update(),
        ):
            with pytest.raises(FeatureViewError, match="registry"):
                call()

    def test_what_belongs_to_a_service_is_refused(self, connect):
        with pytest.raises(errors.NotSupportedError, match="`logging_enabled`"):
            create(connect(), logging_enabled=True)
        with pytest.raises(errors.NotSupportedError, match="search"):
            connect().search_feature_views("fraud")


class TestTrainingDatasets:
    def test_a_version_made_in_one_program_serves_in_another(self, server, connect):
        fv = create(connect(), 1)
        answer(server)
        other = connect().get_feature_view("fraud", 1)
        made = fv.train_test_split(0.25, dataframe_type="arrow")
        other.init_serving(1)

        assert other.statistics == fv.statistics != {}
        read = other.get_train_test_split(1, dataframe_type="arrow")
        assert [part.to_pylist() for part in read] == [part.to_pylist() for part in made]

    def test_programs_that_make_versions_at_once_lose_none(self, server, connect):
        create(connect(), 1)
        answer(server, 4)
        views = [connect().get_feature_view("fraud", 1) for _ in range(4)]

        def three(fv):
            for _ in range(3):
                fv.training_data(description=str(id(fv)))

        threads = [threading.Thread(target=three, args=(fv,)) for fv in views]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        datasets = views[0].get_training_datasets()
        assert [each.version for each in datasets] == list(range(1, 13))
        assert sorted(each.description for each in datasets) == sorted(
            [str(id(fv)) for fv in views] * 3
        )

    def test_a_view_that_was_deleted_makes_none(self, server, connect):
        fv = create(connect(), 1)
        answer(server)
        other = connect().get_feature_view("fraud", 1)
        fv.delete()

        with pytest.raises(FeatureViewError, match="not in the registry any more"):
            other.training_data()


class TestFunctions:
    def test_a_saved_function_is_found_and_used_on_a_view(self, connect):
        connection = connect()
        function = connection.create_transformation_function(doubled)
        function.save()
        found = connect().get_transformation_function("doubled")

        assert function.version == found.version == 1
        assert isinstance(found, TransformationFunction)
        fv = create(connection, 1, transformation_functions=[found("amount").alias("twice")])
        batch = fv.get_batch_data()
        assert (batch["twice"] == batch["amount"] * 2).all()

    def test_several_versions(self, connect):
        connection = connect()
        for _ in range(2):
            connection.create_transformation_function(doubled).save()
        with pytest.raises(TransformationError, match="version 2, exists already"):
            connection.create_transformation_function(doubled, version=2).save()

        found = connection.get_transformation_function("doubled")
        assert [each.version for each in found] == [1, 2]
        found[0].delete()
        assert connection.get_transformation_function("doubled").version == 2
        assert connection.get_transformation_function("no_such") == []
        with pytest.raises(FeatureViewError, match=r"version 9; its versions are \[2\]"):
            connection.get_transformation_function("doubled", 9)

    def test_the_built_in_ones_are_version_1(self, server, connect):
        plain = server.connection()
        found = plain.get_transformation_function("standard_scaler", 1)
        found.alias("renamed")

        assert found.version == 1
        # The one of the module is not the one that was renamed.
        assert standard_scaler("amount").output_names != ["renamed"]
        assert len(plain.get_transformation_functions()) == 18
        with pytest.raises(TransformationError, match="no registry"):
            plain.create_transformation_function(doubled).save()
        with pytest.raises(TransformationError, match=r"not a function made with hops\.udf"):
            plain.create_transformation_function(len)

    def test_all_of_them(self, connect):
        connection = connect()
        connection.create_transformation_function(doubled).save()

        names = [each.name for each in connection.get_transformation_functions()]
        assert names[-1] == "doubled" and len(names) == 19


class TestReplacement:
    """A view that another program replaces while an operation of an object of
    the old one is under way."""

    def replace(self, server, connect):
        answer(server)
        connect().get_feature_view("fraud", 1).delete()
        return create(connect(), 1, description="new")

    def test_an_update_and_a_replacement_do_not_mix(self, server, connect, monkeypatch):
        fv = create(connect(), 1)
        registry = fv._registry
        write = Registry.write_view
        reached, replaced = threading.Event(), threading.Event()

        def replacing():
            reached.wait(5)
            self.replace(server, connect)
            replaced.set()

        def slow(self, name, version, document):
            if self is registry:
                reached.set()
                # The other program waits for the lock this one holds.
                assert not replaced.wait(0.3)
            write(self, name, version, document)

        monkeypatch.setattr(Registry, "write_view", slow)
        thread = threading.Thread(target=replacing)
        thread.start()
        fv.description = "old"
        fv.update()
        thread.join()

        assert registry.read_view("fraud", 1)["description"] == "new"
        with pytest.raises(FeatureViewError, match="was replaced"):
            fv.update()

    def test_a_version_that_fails_leaves_that_of_the_new_view(self, server, connect, monkeypatch):
        fv = create(connect(), 1)
        claim = fv._claim_training_dataset

        def claimed():
            version = claim()
            new = self.replace(server, connect)
            new.training_data(description="of the new view")
            return version

        monkeypatch.setattr(fv, "_claim_training_dataset", claimed)
        with pytest.raises(FeatureViewError, match="was replaced"):
            fv.training_data()

        [document] = fv._registry.read_training_datasets("fraud", 1).values()
        assert document["description"] == "of the new view"
