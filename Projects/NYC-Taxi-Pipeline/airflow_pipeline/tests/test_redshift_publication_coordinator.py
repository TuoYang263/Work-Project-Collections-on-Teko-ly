"""Offline publication execution and recovery tests."""

import re

import pytest

from test_redshift_reconciliation import environment
from scripts.redshift_publication_coordinator import (
    PublicationCoordinator,
    PublicationFailed,
    validate_view_definition,
)
from scripts.redshift_sql_executor import ExecutionStopped
from scripts.serving_snapshot_integrity import TABLES

NAMESPACE = (
    "arn:aws:redshift-serverless:eu-central-1:"
    "123456789012:namespace/"
    "87654321-4321-4321-4321-210987654321"
)


@pytest.fixture
def publication_environment(environment, monkeypatch):
    gate, client, inputs, _ = environment
    gate.journal.namespace_arn = NAMESPACE
    reconciliation = gate.run(**inputs, approved=True)
    params = {
        **inputs,
        "reconciliation": reconciliation,
        "deployment": {
            "workgroup_arn": gate.executor.workgroup_arn,
            "namespace_arn": NAMESPACE,
            "database": gate.executor.database,
        },
        "approved": True,
    }
    original_execute = client.execute_statement
    state = {
        "active": None,
        "views": {},
        "batches": [],
        "batch_status": "FINISHED",
        "interrupt": False,
        "bad_view": False,
        "bad_metadata": False,
        "statement_statuses": {},
    }

    def execute_statement(**kwargs):
        sql = kwargs["Sql"]
        # Reuse the existing reconciliation simulation.
        if "FROM svv_columns" in sql or sql.startswith("SELECT COUNT(*)"):
            return original_execute(**kwargs)
        statement_id = f"statement-{len(client.submissions) + 1}"
        client.submissions.append(sql)
        if "FROM svv_tables" in sql:
            rows = (
                []
                if state["active"] is None
                else [[name, "VIEW"] for name in [*TABLES, "active_release"]]
            )
        elif "FROM nyc_serving.active_release" in sql:
            assert state["active"] is not None, "Metadata view does not exist"
            active = list(state["active"])
            if state["bad_metadata"]:
                active[0] = "wrong-release"
            rows = [active]
        elif sql.startswith("SHOW VIEW"):
            name = sql.split('"')[1]
            definition = state["views"][name]
            if state["bad_view"]:
                definition = (
                    definition.rsplit(" FROM ", 1)[0] + " FROM nyc_stage.wrong_table;"
                )
            rows = [[definition]]
        else:
            raise AssertionError(f"Unexpected verification SQL: {sql}")
        client.results[statement_id] = rows
        return {"Id": statement_id}

    def batch_execute_statement(**kwargs):
        sqls = kwargs["Sqls"]
        state["batches"].append(sqls)
        statement_id = f"batch-{len(state['batches'])}"
        state["statement_statuses"][statement_id] = state["batch_status"]
        if state["batch_status"] == "FINISHED":
            views = {}
            for sql in sqls[1:-1]:
                prefix, definition = sql.split(" AS ", 1)
                name = prefix.split('"')[1]
                views[name] = definition
            identity = re.findall(r"'([^']+)'", sqls[-1])
            assert len(identity) == 7
            assert set(views) == set(TABLES)
            # Simulate transaction-level activation.
            state["views"] = views
            state["active"] = identity
        return {"Id": statement_id}

    def describe_statement(Id):
        if Id.startswith("batch-"):
            if state["interrupt"]:
                raise ConnectionError("Simulated polling interruption")
            return {
                "Id": Id,
                "Status": state["statement_statuses"][Id],
                "HasResultSet": False,
            }
        return {"Id": Id, "Status": "FINISHED", "HasResultSet": True}

    monkeypatch.setattr(client, "execute_statement", execute_statement)
    monkeypatch.setattr(
        client, "batch_execute_statement", batch_execute_statement, raising=False
    )
    monkeypatch.setattr(client, "describe_statement", describe_statement)
    return PublicationCoordinator(gate.executor), params, state


def test_publish_verified(publication_environment):
    coordinator, params, state = publication_environment
    report = coordinator.run(**params)
    assert report["status"] == "PUBLISHED_VERIFIED"
    assert report["action"] == "EXECUTED"
    assert report["statement_id"] == "batch-1"
    assert len(state["batches"]) == 1
    assert len(state["batches"][0]) == 8
    assert report["active_release"] == state["active"]
    assert report["activation_id"] == state["active"][-1]


def test_replay_does_not_resubmit(publication_environment):
    coordinator, params, state = publication_environment
    first = coordinator.run(**params)
    second = coordinator.run(**params)
    assert second["action"] == "SKIPPED"
    assert second["statement_id"] == first["statement_id"]
    assert len(state["batches"]) == 1


def test_poll_interruption_recovery(publication_environment):
    coordinator, params, state = publication_environment
    state["interrupt"] = True
    with pytest.raises(ExecutionStopped, match="Polling failed"):
        coordinator.run(**params)
    state["interrupt"] = False
    with pytest.raises(PublicationFailed, match="Explicit publication recovery"):
        coordinator.run(**params)
    report = coordinator.run(**params, recover=True)
    assert report["action"] == "RECOVERED"
    assert report["statement_id"] == "batch-1"
    assert len(state["batches"]) == 1


def test_terminal_failure_blocks_retry(publication_environment):
    coordinator, params, state = publication_environment
    state["batch_status"] = "FAILED"
    with pytest.raises(ExecutionStopped):
        coordinator.run(**params)
    assert state["active"] is None
    with pytest.raises(PublicationFailed, match="manual review"):
        coordinator.run(**params, recover=True)
    assert len(state["batches"]) == 1


def test_unapproved_publication(publication_environment):
    coordinator, params, state = publication_environment
    params["approved"] = False
    with pytest.raises(PublicationFailed, match="approval required"):
        coordinator.run(**params)
    assert state["batches"] == []


def test_wrong_predecessor(publication_environment):
    coordinator, params, state = publication_environment
    state["active"] = ["previous"] * 7
    with pytest.raises(PublicationFailed, match="Active predecessor mismatch"):
        coordinator.run(**params)
    assert state["batches"] == []


def test_wrong_deployment(publication_environment):
    coordinator, params, state = publication_environment
    params["deployment"]["database"] = "wrong_db"
    with pytest.raises(PublicationFailed, match="deployment mismatch"):
        coordinator.run(**params)
    assert state["batches"] == []


def test_forged_statement_evidence(publication_environment):
    coordinator, params, state = publication_environment
    evidence = next(iter(params["reconciliation"]["tables"].values()))
    evidence["schema_statement_id"] = "forged-statement"
    with pytest.raises(PublicationFailed, match="Statement evidence mismatch"):
        coordinator.run(**params)
    assert state["batches"] == []


def test_forged_metric_evidence(publication_environment):
    coordinator, params, state = publication_environment
    evidence = next(iter(params["reconciliation"]["tables"].values()))
    for side in ("expected", "actual"):
        metrics = evidence[side]["metrics"]
        metrics[next(iter(metrics))] += 1
    with pytest.raises(PublicationFailed, match="Source evidence mismatch"):
        coordinator.run(**params)
    assert state["batches"] == []


@pytest.mark.parametrize(
    "failure,message",
    [
        ("bad_view", "View target mismatch"),
        ("bad_metadata", "Active release verification mismatch"),
    ],
)
def test_post_commit_verification_failure(publication_environment, failure, message):
    coordinator, params, state = publication_environment
    state[failure] = True
    with pytest.raises(PublicationFailed, match=message):
        coordinator.run(**params)
    assert len(state["batches"]) == 1
    state[failure] = False
    report = coordinator.run(**params)
    assert report["action"] == "SKIPPED"
    assert report["status"] == "PUBLISHED_VERIFIED"
    assert len(state["batches"]) == 1


def test_changed_audit_cannot_reuse_slot(publication_environment):
    coordinator, params, state = publication_environment
    coordinator.run(**params)
    params["reconciliation"]["audit_id"] = "f" * 32
    with pytest.raises(PublicationFailed, match="journal identity mismatch"):
        coordinator.run(**params)
    assert len(state["batches"]) == 1


@pytest.mark.parametrize(
    "definition",
    [
        "SELECT day FROM nyc_stage.gold_r1;",
        'SELECT "day" FROM "nyc_stage"."gold_r1";',
        "SELECT gold_r1.day FROM nyc_stage.gold_r1;",
    ],
)
def test_valid_view_definition(definition):
    table = {
        "table": "gold",
        "staging_table": "gold_r1",
        "columns": [{"name": "day", "type": "DATE"}],
    }
    validate_view_definition(table, definition)


@pytest.mark.parametrize(
    "definition",
    [
        "SELECT day FROM nyc_stage.gold_r2;",
        "SELECT day FROM nyc_stage.gold_r1 WHERE 1=0;",
        "SELECT other FROM nyc_stage.gold_r1;",
        "SELECT * FROM nyc_stage.gold_r1;",
    ],
)
def test_invalid_view_definition(definition):
    table = {
        "table": "gold",
        "staging_table": "gold_r1",
        "columns": [{"name": "day", "type": "DATE"}],
    }
    with pytest.raises(PublicationFailed):
        validate_view_definition(table, definition)


# Regression tests for the catalog/metadata query order.
def test_empty_catalog_does_not_query_active_view(publication_environment):
    coordinator, _, _ = publication_environment
    client = coordinator.executor.client
    start = len(client.submissions)
    assert coordinator._read_active() is None
    queries = client.submissions[start:]
    assert len(queries) == 1
    assert "FROM svv_tables" in queries[0]


def test_partial_catalog_fails_before_metadata_query(
    publication_environment, monkeypatch
):
    coordinator, _, _ = publication_environment
    queries = []

    def partial_catalog(sql):
        queries.append(sql)
        assert "FROM svv_tables" in sql
        return [[TABLES[0], "VIEW"]]

    monkeypatch.setattr(coordinator, "_query", partial_catalog)
    with pytest.raises(PublicationFailed, match="Invalid serving view inventory"):
        coordinator._read_active()
    assert len(queries) == 1
