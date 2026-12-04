"""Offline multi-release publication and rollback tests."""

import hashlib
import json
from copy import deepcopy

import pytest

from test_redshift_reconciliation import environment
from test_redshift_publication_coordinator import publication_environment
from scripts.redshift_copy_plan import build_copy_plan
from scripts.redshift_load_coordinator import build_operations
from scripts.redshift_publication_coordinator import PublicationFailed
from scripts.redshift_release_rollback import ReleaseRollbackCoordinator
from scripts.redshift_sql_executor import ExecutionStopped, fingerprint

CONTRACT_FIELDS = (
    "plan_bytes",
    "manifest_bytes",
    "approved_plan_sha256",
    "approved_manifest_sha256",
    "bucket",
    "release_id",
)


def contract(inputs):
    return {name: inputs[name] for name in CONTRACT_FIELDS}


def create_second_release(original, files, executor):
    old_release = original["release_id"]
    new_release = "airflow-" + "b" * 24
    digest = hashlib.sha256(new_release.encode()).hexdigest()[:12]
    manifest = json.loads(original["manifest_bytes"])
    manifest["gold_release_id"] = new_release
    for name, table in manifest["tables"].items():
        old_staging = table["staging_table"]
        new_staging = f"{name}_r{digest}"
        table["staging_table"] = new_staging
        table["create_table_sql"] = table["create_table_sql"].replace(
            old_staging, new_staging
        )
        table["copy_manifest"] = table["copy_manifest"].replace(
            old_release, new_release
        )
        for item in table["files"]:
            old_url = item["url"]
            new_url = old_url.replace(old_release, new_release)
            files[new_url] = files[old_url]
            item["url"] = new_url
    manifest_bytes = json.dumps(manifest, sort_keys=True).encode()
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    plan = build_copy_plan(
        manifest_bytes,
        approved_sha256=manifest_sha,
        bucket=original["bucket"],
        release_id=new_release,
    )
    plan_bytes = (json.dumps(plan, indent=2, sort_keys=True) + "\n").encode()
    result = {
        **original,
        "release_id": new_release,
        "manifest_bytes": manifest_bytes,
        "approved_manifest_sha256": manifest_sha,
        "plan_bytes": plan_bytes,
        "approved_plan_sha256": hashlib.sha256(plan_bytes).hexdigest(),
    }
    # Seed load completion evidence for Release B.
    journal = executor.journal
    for index, (key, sqls) in enumerate(build_operations(**contract(result))):
        operation_id = executor.operation_id(key)
        journal.reserve(operation_id, key, fingerprint(sqls))
        journal.update(
            operation_id, "SUBMITTED", statement_id=f"release-b-load-{index}"
        )
        journal.update(operation_id, "FINISHED")
    return result


@pytest.fixture
def rollback_environment(publication_environment, environment):
    coordinator, release_a, state = publication_environment
    gate, client, _, files = environment
    published_a = coordinator.run(**release_a)
    release_b = create_second_release(release_a, files, coordinator.executor)
    client.plan = json.loads(release_b["plan_bytes"])
    release_b["reconciliation"] = gate.run(
        **contract(release_b), read_bytes=release_b["read_bytes"], approved=True
    )
    published_b = coordinator.run(
        **release_b, expected_active=published_a["active_release"]
    )
    # Reconcile the previous release again before rollback.
    client.plan = json.loads(release_a["plan_bytes"])
    fresh = gate.run(
        **contract(release_a), read_bytes=release_a["read_bytes"], approved=True
    )
    rollback = ReleaseRollbackCoordinator(coordinator.executor)
    params = {
        "previous_inputs": release_a,
        "previous_publication": published_a,
        "current_inputs": release_b,
        "current_publication": published_b,
        "fresh_reconciliation": fresh,
        "approved": True,
    }
    return rollback, params, state, client


def test_rollback_restores_previous_release(rollback_environment):
    rollback, params, state, _ = rollback_environment
    result = rollback.run_rollback(**params)
    previous = params["previous_publication"]
    assert result["status"] == "PUBLISHED_VERIFIED"
    assert result["operation_type"] == "ROLLBACK"
    assert result["action"] == "EXECUTED"
    assert result["gold_release_id"] == previous["gold_release_id"]
    assert result["activation_id"] != previous["activation_id"]
    assert result["restored_from_activation"] == previous["activation_id"]
    assert result["active_release"] == state["active"]
    assert len(state["batches"]) == 3


def test_rollback_replay_is_idempotent(rollback_environment):
    rollback, params, state, _ = rollback_environment
    first = rollback.run_rollback(**params)
    second = rollback.run_rollback(**params)
    assert second["action"] == "SKIPPED"
    assert first["statement_id"] == second["statement_id"]
    assert first["activation_id"] == second["activation_id"]
    assert len(state["batches"]) == 3


def test_publication_after_rollback(rollback_environment):
    rollback, params, state, _ = rollback_environment
    restored = rollback.run_rollback(**params)
    next_release = rollback.run(
        **params["current_inputs"], expected_active=restored["active_release"]
    )
    assert next_release["action"] == "EXECUTED"
    assert (
        next_release["activation_id"] != params["current_publication"]["activation_id"]
    )
    assert len(state["batches"]) == 4


def test_failed_rollback_preserves_current_release(rollback_environment):
    rollback, params, state, _ = rollback_environment
    before = deepcopy(state["active"])
    views = deepcopy(state["views"])
    state["batch_status"] = "FAILED"
    with pytest.raises(ExecutionStopped):
        rollback.run_rollback(**params)
    assert state["active"] == before
    assert state["views"] == views
    with pytest.raises(PublicationFailed, match="manual review"):
        rollback.run_rollback(**params, recover=True)
    assert len(state["batches"]) == 3


def test_rollback_poll_interruption_recovery(rollback_environment):
    rollback, params, state, _ = rollback_environment
    state["interrupt"] = True
    with pytest.raises(ExecutionStopped, match="Polling failed"):
        rollback.run_rollback(**params)
    state["interrupt"] = False
    result = rollback.run_rollback(**params, recover=True)
    assert result["action"] == "RECOVERED"
    assert result["statement_id"] == "batch-3"
    assert len(state["batches"]) == 3


def test_rollback_requires_approval(rollback_environment):
    rollback, params, state, _ = rollback_environment
    params["approved"] = False
    with pytest.raises(PublicationFailed, match="approval required"):
        rollback.run_rollback(**params)
    assert len(state["batches"]) == 2


def test_missing_rollback_table(rollback_environment):
    rollback, params, state, client = rollback_environment
    client.failure = "missing"
    with pytest.raises(ExecutionStopped, match="Schema mismatch"):
        rollback.run_rollback(**params)
    assert len(state["batches"]) == 2


def test_changed_rollback_metrics(rollback_environment):
    rollback, params, state, client = rollback_environment
    client.failure = "metrics"
    with pytest.raises(ExecutionStopped, match="Business metric mismatch"):
        rollback.run_rollback(**params)
    assert len(state["batches"]) == 2


def test_forged_historical_statement(rollback_environment):
    rollback, params, state, _ = rollback_environment
    params["previous_publication"]["statement_id"] = "forged-statement"
    with pytest.raises(PublicationFailed, match="Statement evidence mismatch"):
        rollback.run_rollback(**params)
    assert len(state["batches"]) == 2


def test_old_reconciliation_rejected(rollback_environment):
    rollback, params, state, _ = rollback_environment
    params["fresh_reconciliation"] = params["previous_inputs"]["reconciliation"]
    with pytest.raises(PublicationFailed, match="Fresh rollback reconciliation"):
        rollback.run_rollback(**params)
    assert len(state["batches"]) == 2


def test_stale_current_activation_rejected(rollback_environment):
    rollback, params, state, _ = rollback_environment
    state["active"][-1] = "f" * 64
    with pytest.raises(PublicationFailed, match="Active release verification mismatch"):
        rollback.run_rollback(**params)
    assert len(state["batches"]) == 2
