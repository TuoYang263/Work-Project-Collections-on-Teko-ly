"""B2.3 tests: real durable state and mock Airflow/AWS, no cloud side effects."""

import subprocess
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import refresh_authorization as auth, refresh_runtime as runtime
from scripts import pipeline_runner
from scripts.refresh_execution import (
    CONF_KEY,
    DAG_ID,
    bound_pending,
    check_inputs,
    rolling_contract,
)
from scripts.refresh_state import RefreshStateError
from scripts.refresh_state_store import RefreshStateStore
from scripts.run_evidence import start_run_evidence
from test_refresh_authorization import (
    admit,
    aws,
    clock,
    pin_all,
    policy,
    store,
    write_policy,
)
from test_refresh_execution import publish_receipt
from test_refresh_raw_preparation import environment


@pytest.fixture
def enabled(monkeypatch, tmp_path, policy, aws, clock):
    path = write_policy(tmp_path / "policy.json", policy)
    monkeypatch.setenv("NYC_V2_REFRESH_POLICY_PATH", str(path))
    monkeypatch.setenv("NYC_V2_RAW_BUCKET", policy.raw_bucket)
    monkeypatch.setenv("NYC_V2_SERVING_BUCKET", policy.serving_bucket)
    from scripts import refresh_runtime_preflight as preflight

    monkeypatch.setattr(preflight, "validate_runtime_configuration", Mock())
    monkeypatch.setattr(auth, "runtime_aws_session", Mock(return_value=aws[0]))
    monkeypatch.setattr(runtime, "time", SimpleNamespace(time=lambda: clock[0]))
    return path


def discovery(store, action="CANDIDATE_RESERVED"):
    state = store.load()
    return {
        "action": action,
        "candidate_id": state.pending.candidate_id,
        "state_revision": state.revision,
    }


def child(candidate_id, run_id, state="queued"):
    return SimpleNamespace(
        dag_id=DAG_ID, run_id=run_id, state=state, conf={CONF_KEY: candidate_id}
    )


def reserved(store, policy, aws):
    receipt = admit(store, policy, aws)
    state = pin_all(store)
    state = store.bind_execution(
        receipt.candidate_id,
        dag_id=DAG_ID,
        run_id=receipt.run_id,
        expected_revision=state.revision,
    )
    return receipt, state.pending


@pytest.mark.parametrize("action", ["NO_CHANGE", "OWNER_BUSY", "RECOVERY_REQUIRED"])
def test_noop_does_not_read_state_lookup_or_aws(action, monkeypatch):
    store = Mock()
    lookup = Mock()
    factory = Mock()
    monkeypatch.setattr(auth, "runtime_aws_session", factory)
    result = runtime.prepare_and_trigger(store, {"action": action}, lookup=lookup)
    assert result == {"action": "SKIP", "reason": action}
    store.load.assert_not_called()
    lookup.assert_not_called()
    factory.assert_not_called()


def test_disabled_and_unadmitted_pending_are_not_new_work(store, monkeypatch, tmp_path):
    monkeypatch.delenv("NYC_V2_REFRESH_POLICY_PATH", raising=False)
    factory = Mock()
    lookup = Mock(return_value=None)
    monkeypatch.setattr(auth, "runtime_aws_session", factory)
    state = store.load()
    result = runtime.prepare_and_trigger(
        store, discovery(store), lookup=lookup, directory=tmp_path / "ev"
    )
    assert result["reason"] == "AUTOMATIC_DISABLED"
    lookup.reset_mock()
    result = runtime.prepare_and_trigger(
        store,
        discovery(store, "PENDING_EXISTS"),
        lookup=lookup,
    )
    assert result["reason"] == "UNADMITTED_PENDING_RECOVERY"
    lookup.assert_not_called()
    factory.assert_not_called()
    assert store.load() == state


def test_new_candidate_prepares_verifies_and_triggers_once(
    environment, policy, aws, clock, enabled, monkeypatch, tmp_path
):
    from scripts import refresh_raw_preparation as raw

    store, approval, downloader, ingestion, _ = environment
    policy = replace(policy, raw_bucket=approval.bucket)
    write_policy(enabled, policy)
    monkeypatch.setenv("NYC_V2_RAW_BUCKET", approval.bucket)
    monkeypatch.setattr(raw.config, "TMP_PARQUET_PATH", str(tmp_path / "raw"))
    verify = Mock()
    monkeypatch.setattr(runtime, "verify_remote_pins", verify)
    lookup = Mock(return_value=None)
    trigger = Mock(side_effect=child)
    result = runtime.prepare_and_trigger(
        store,
        discovery(store),
        lookup=lookup,
        trigger=trigger,
        directory=tmp_path / "ev",
    )
    state = store.load()
    receipt = state.automatic_authorization
    assert result == {
        "action": "MONITOR",
        "candidate_id": receipt.candidate_id,
        "run_id": receipt.run_id,
    }
    assert state.pending.raw_ready
    assert ingestion.call_count == downloader.call_count == 4
    verify.assert_called_once_with(aws[2], state.pending, policy.raw_bucket)
    trigger.assert_called_once_with(receipt.candidate_id, receipt.run_id)
    # A resumed controller observes the existing exact child even after expiry.
    clock[0] = receipt.expires_at
    write_policy(enabled, replace(policy, enabled=False))
    aws[0].client.reset_mock()
    lookup.return_value = child(receipt.candidate_id, receipt.run_id, "running")
    assert (
        runtime.prepare_and_trigger(
            store,
            discovery(store, "PENDING_EXISTS"),
            lookup=lookup,
            trigger=trigger,
            directory=tmp_path / "ev",
        )
        == result
    )
    aws[0].client.assert_not_called()
    trigger.assert_called_once()
    assert store.load() == state


@pytest.mark.parametrize("fail", ["bad_pin", "revoke", "expire"])
def test_gate_rechecked_after_remote_pins_before_trigger(
    store,
    policy,
    aws,
    clock,
    enabled,
    monkeypatch,
    tmp_path,
    fail,
):
    receipt, pending = reserved(store, policy, aws)
    before = store.load()

    def verify(*_):
        if fail == "bad_pin":
            raise RefreshStateError("Raw object verification failed")
        if fail == "revoke":
            write_policy(enabled, replace(policy, enabled=False))
        if fail == "expire":
            clock[0] = receipt.expires_at

    monkeypatch.setattr(runtime, "verify_remote_pins", verify)
    trigger = Mock()
    with pytest.raises(RefreshStateError):
        runtime.prepare_and_trigger(
            store,
            discovery(store, "PENDING_EXISTS"),
            lookup=Mock(return_value=None),
            trigger=trigger,
            directory=tmp_path / "ev",
        )
    trigger.assert_not_called()
    aws[2].close.assert_called_once()
    assert store.load() == before


def test_unresolved_trigger_replays_same_identity_not_new_attempt(
    store, policy, aws, clock, enabled, monkeypatch, tmp_path
):
    receipt, pending = reserved(store, policy, aws)
    monkeypatch.setattr(runtime, "verify_remote_pins", Mock())
    trigger = Mock(side_effect=RuntimeError("DB outcome unknown"))
    lookup = Mock(return_value=None)
    before = store.load()
    with pytest.raises(RuntimeError, match="unknown"):
        runtime.prepare_and_trigger(
            store,
            discovery(store, "PENDING_EXISTS"),
            lookup=lookup,
            trigger=trigger,
            directory=tmp_path / "ev",
        )
    lookup.return_value = child(receipt.candidate_id, receipt.run_id)
    result = runtime.prepare_and_trigger(
        store,
        discovery(store, "PENDING_EXISTS"),
        lookup=lookup,
        trigger=trigger,
        directory=tmp_path / "ev",
    )
    assert result["run_id"] == receipt.run_id
    trigger.assert_called_once()
    assert store.load() == before


def test_mismatched_metadata_or_disappeared_run_with_evidence_stops(
    store, policy, aws, clock, enabled, tmp_path
):
    receipt, pending = reserved(store, policy, aws)
    before = store.load()
    lookup = Mock(return_value=child("wrong-candidate", receipt.run_id))
    trigger = Mock()
    with pytest.raises(RefreshStateError, match="identity"):
        runtime.prepare_and_trigger(
            store, discovery(store, "PENDING_EXISTS"), lookup=lookup, trigger=trigger
        )
    lookup.return_value = None
    directory = tmp_path / "ev"
    start_run_evidence(
        receipt.run_id, rolling_contract(pending), dag_id=DAG_ID, directory=directory
    )
    with pytest.raises(RefreshStateError, match="evidence exists"):
        runtime.prepare_and_trigger(
            store,
            discovery(store, "PENDING_EXISTS"),
            lookup=lookup,
            trigger=trigger,
            directory=directory,
        )
    trigger.assert_not_called()
    assert store.load() == before


def test_monitor_no_aws_and_expired_active_or_failed_child_keeps_owner(
    store, policy, aws, clock, enabled
):
    receipt, _ = reserved(store, policy, aws)
    state = store.load()
    result = {
        "action": "MONITOR",
        "candidate_id": receipt.candidate_id,
        "run_id": receipt.run_id,
    }
    lookup = Mock(return_value=child(receipt.candidate_id, receipt.run_id))
    aws[0].client.reset_mock()
    assert runtime.monitor_child(store, result, lookup=lookup) is False
    clock[0] = receipt.expires_at
    with pytest.raises(RefreshStateError, match="deadline"):
        runtime.monitor_child(store, result, lookup=lookup)
    lookup.return_value.state = "failed"
    report = Mock(
        return_value={
            "dag_id": DAG_ID,
            "run_id": receipt.run_id,
            "dag_state": "failed",
            "conf_matches": True,
            "evidence_format": None,
            "failed_task_ids": [],
            "decision": "MISSING_EVIDENCE",
        }
    )
    with pytest.raises(RefreshStateError, match="terminal state"):
        runtime.monitor_child(store, result, lookup=lookup, inspect=report)
    aws[0].client.assert_not_called()
    assert store.load() == state


def test_monitor_terminal_success_requires_actual_lineage_even_after_expiry(
    store, policy, aws, clock, enabled, tmp_path
):
    receipt, pending = reserved(store, policy, aws)
    result = {
        "action": "MONITOR",
        "candidate_id": receipt.candidate_id,
        "run_id": receipt.run_id,
    }
    lookup = Mock(return_value=child(receipt.candidate_id, receipt.run_id, "success"))
    directory = tmp_path / "ev"
    publish_receipt(pending, tmp_path, directory, finalize=False)
    report = {
        "dag_id": DAG_ID,
        "run_id": receipt.run_id,
        "dag_state": "success",
        "conf_matches": True,
        "failed_task_ids": [],
        "evidence_format": "v2",
        "decision": "FINALIZE_SUCCESS",
    }
    inspect = Mock(return_value=report)
    from scripts.run_evidence import finalize_run_evidence, load_run_evidence

    def repair(dag_id, run_id, *, directory, validate_success, expected_conf):
        assert expected_conf == {CONF_KEY: receipt.candidate_id}
        validate_success(load_run_evidence(run_id, dag_id=dag_id, directory=directory))
        finalize_run_evidence(run_id, "SUCCEEDED", dag_id=dag_id, directory=directory)
        report["decision"] = "ALREADY_CONSISTENT"

    reconcile = Mock(side_effect=repair)
    clock[0] = receipt.expires_at
    assert (
        runtime.monitor_child(
            store,
            result,
            lookup=lookup,
            directory=directory,
            inspect=inspect,
            reconcile=reconcile,
        )
        is True
    )
    reconcile.assert_called_once()
    clock[0] = receipt.expires_at
    assert (
        runtime.monitor_child(
            store,
            result,
            lookup=lookup,
            directory=directory,
            inspect=inspect,
        )
        is True
    )


def test_worker_guard_checks_policy_and_legacy_entry_still_denies(
    store,
    policy,
    aws,
    clock,
    enabled,
    tmp_path,
):
    from scripts.refresh_ownership import require_write_owner

    receipt, pending = reserved(store, policy, aws)
    directory = tmp_path / "ev"
    contract = rolling_contract(pending)
    start_run_evidence(receipt.run_id, contract, dag_id=DAG_ID, directory=directory)
    dag_run = child(receipt.candidate_id, receipt.run_id, "running")
    with pytest.raises(RefreshStateError, match="not wired"):
        bound_pending(store, dag_id=DAG_ID, run_id=receipt.run_id, conf=dag_run.conf)
    assert require_write_owner(store, dag_run, contract, directory=directory) == pending
    write_policy(enabled, replace(policy, enabled=False))
    with pytest.raises(auth.AuthorizationDenied):
        require_write_owner(store, dag_run, contract, directory=directory)


def test_child_checks_actual_aws_session_and_denies_revoked_policy(
    store,
    policy,
    aws,
    clock,
    enabled,
    monkeypatch,
    tmp_path,
):
    from scripts import refresh_ownership

    receipt, pending = reserved(store, policy, aws)
    contract = rolling_contract(pending)
    directory = tmp_path / "ev"
    start_run_evidence(receipt.run_id, contract, dag_id=DAG_ID, directory=directory)
    original_guard = refresh_ownership.require_write_owner
    monkeypatch.setattr(
        refresh_ownership,
        "require_write_owner",
        lambda *args, **kwargs: original_guard(*args, directory=directory, **kwargs),
    )
    import scripts.refresh_state_store as state_store

    monkeypatch.setattr(state_store, "RefreshStateStore", lambda: store)
    task = Mock()
    importer = Mock(return_value=SimpleNamespace(bronze_task=task))
    monkeypatch.setattr(pipeline_runner.importlib, "import_module", importer)
    refs = check_inputs(pending, contract)
    kwargs = dict(
        raw_references=refs,
        automatic_candidate_id=receipt.candidate_id,
        automatic_run_id=receipt.run_id,
    )
    pipeline_runner.execute_stage("bronze", contract, **kwargs)
    task.assert_called_once_with(
        s3_client=aws[2], execution_contract=contract, raw_references=refs
    )
    write_policy(enabled, replace(policy, enabled=False))
    importer.reset_mock()
    task.reset_mock()
    with pytest.raises(auth.AuthorizationDenied):
        pipeline_runner.execute_stage("bronze", contract, **kwargs)
    importer.assert_not_called()
    task.assert_not_called()


def test_process_group_timeout_and_expired_admission(monkeypatch):
    now = [1000]
    monkeypatch.setattr(pipeline_runner, "time", SimpleNamespace(time=lambda: now[0]))
    proc = Mock(pid=99999)
    runner = Mock(return_value=proc)
    kill = Mock()
    monkeypatch.setattr(pipeline_runner.subprocess, "Popen", runner)
    monkeypatch.setattr(pipeline_runner.os, "killpg", kill)
    monkeypatch.setattr(pipeline_runner, "_wait_group_exit", Mock())
    proc.wait.side_effect = [subprocess.TimeoutExpired(["mock"], 10), -9]
    with pytest.raises(subprocess.TimeoutExpired):
        pipeline_runner._run_before_deadline(["mock"], 1010)
    assert runner.call_args.kwargs["start_new_session"] is True
    assert proc.wait.call_args_list[0].kwargs == {"timeout": 10}
    kill.assert_called_once_with(99999, pipeline_runner.signal.SIGKILL)
    runner.reset_mock()
    with pytest.raises(TimeoutError):
        pipeline_runner._run_before_deadline(["mock"], 1000)
    runner.assert_not_called()


def test_submit_stage_passes_exact_identity_and_deadline(
    store, policy, aws, clock, monkeypatch
):
    receipt, pending = reserved(store, policy, aws)
    from scripts import run_evidence

    claim = Mock()
    monkeypatch.setattr(run_evidence, "start_supervised_stage", claim)
    launch = Mock()
    monkeypatch.setattr(pipeline_runner, "_run_before_deadline", launch)
    pipeline_runner.submit_stage(
        "silver", rolling_contract(pending), automatic_authorization=receipt
    )
    command, deadline = launch.call_args.args
    assert command[-4:] == [
        "--automatic-candidate-id",
        receipt.candidate_id,
        "--automatic-run-id",
        receipt.run_id,
    ]
    assert deadline == receipt.expires_at
    claim.assert_called_once_with(receipt.run_id, DAG_ID, "silver")


def test_automatic_stage_retry_fails_closed_before_subprocess(
    store, policy, aws, monkeypatch
):
    pytest.importorskip("airflow")
    from airflow.exceptions import AirflowFailException
    from dags import nyc_taxi_medallion_dag as dag_module

    receipt, pending = reserved(store, policy, aws)
    assert dag_module._automatic_stage_kwargs(
        store, pending, {"ti": SimpleNamespace(try_number=1)}
    ) == {"automatic_authorization": receipt}
    assert dag_module._automatic_stage_kwargs(store, None, {}) == {}
    monkeypatch.setattr(dag_module, "RefreshStateStore", lambda: store)
    monkeypatch.setattr(dag_module, "require_write_owner", Mock(return_value=pending))
    submit = Mock()
    monkeypatch.setattr(dag_module, "submit_stage", submit)
    for context in ({}, {"ti": SimpleNamespace(try_number=2)}):
        with pytest.raises(AirflowFailException, match="reconciled quiescence"):
            dag_module.execute_owned_stage("silver", {}, dag_run=object(), **context)
    submit.assert_not_called()


def _metadata_adapter(monkeypatch, receipt, *, state, failed=(), conf=None):
    """Use actual Airflow adapter and actual journal, mock only DB query rows."""
    pytest.importorskip("airflow")
    from contextlib import contextmanager
    from scripts import reconciliation_airflow as service

    row = child(receipt.candidate_id, receipt.run_id, state)
    if conf is not None:
        row.conf = conf

    def query(column):
        q = Mock()
        q.filter.return_value = q
        if column is service.DagRun:
            q.one_or_none.return_value = row
        elif column is service.TaskInstance.task_id:
            q.all.return_value = [(task,) for task in failed]
        else:
            raise AssertionError("Unexpected metadata query")
        return q

    @contextmanager
    def session():
        yield SimpleNamespace(query=query)

    monkeypatch.setattr(service, "create_session", session)
    return row, service


def test_real_failure_reconciliation_after_expiry(
    store, policy, aws, clock, enabled, tmp_path, monkeypatch
):
    from scripts.run_evidence import load_run_evidence, start_supervised_stage

    receipt, pending = reserved(store, policy, aws)
    directory = tmp_path / "ev"
    start_run_evidence(
        receipt.run_id, rolling_contract(pending), dag_id=DAG_ID, directory=directory
    )
    start_supervised_stage(receipt.run_id, DAG_ID, "bronze", directory=directory)
    before = store.load()
    row, service = _metadata_adapter(
        monkeypatch, receipt, state="failed", failed=("bronze_ingest_delta",)
    )
    clock[0] = receipt.expires_at
    write_policy(enabled, replace(policy, enabled=False))
    result = runtime._monitor_result(receipt.candidate_id, receipt.run_id)
    aws[0].client.reset_mock()
    for _ in range(2):
        with pytest.raises(RefreshStateError, match="failed.*UNKNOWN"):
            runtime.monitor_child(
                store, result, lookup=lambda _: row, directory=directory
            )
        record = load_run_evidence(receipt.run_id, dag_id=DAG_ID, directory=directory)
        assert record["status"] == "FAILED"
        assert record["failure_stage"] == "bronze_ingest_delta"
        assert record["supervised_stages"] == {"bronze": "STARTED"}
    assert store.load() == before
    aws[0].client.assert_not_called()


@pytest.mark.parametrize(
    "problem",
    ["no_lineage", "wrong_conf", "wrong_contract", "unfinished_stage", "failed_task"],
)
def test_real_success_repair_denies_invalid_evidence(
    store, policy, aws, clock, enabled, tmp_path, monkeypatch, problem
):
    from scripts.run_evidence import load_run_evidence, start_supervised_stage

    receipt, pending = reserved(store, policy, aws)
    directory = tmp_path / "ev"
    if problem in {"no_lineage", "wrong_contract"}:
        contract = rolling_contract(pending)
        if problem == "wrong_contract":
            contract["write_scope"] = "OTHER"
        start_run_evidence(receipt.run_id, contract, dag_id=DAG_ID, directory=directory)
    else:
        publish_receipt(pending, tmp_path, directory, finalize=False)
    if problem == "unfinished_stage":
        start_supervised_stage(receipt.run_id, DAG_ID, "bronze", directory=directory)
    conf = {"wrong": True} if problem == "wrong_conf" else None
    failed = ("publish_full_refresh",) if problem == "failed_task" else ()
    row, service = _metadata_adapter(
        monkeypatch, receipt, state="success", failed=failed, conf=conf
    )
    result = runtime._monitor_result(receipt.candidate_id, receipt.run_id)
    # First lookup shows exact metadata; the authoritative adapter then sees a mismatch.
    lookup = lambda _: child(receipt.candidate_id, receipt.run_id, "success")
    before = store.load()
    with pytest.raises((RefreshStateError, RuntimeError)):
        runtime.monitor_child(store, result, lookup=lookup, directory=directory)
    assert (
        load_run_evidence(receipt.run_id, dag_id=DAG_ID, directory=directory)["status"]
        == "RUNNING"
    )
    assert store.load() == before


def test_real_success_repair_replays_after_callback_lost(
    store, policy, aws, clock, enabled, tmp_path, monkeypatch
):
    from scripts.run_evidence import load_run_evidence

    receipt, pending = reserved(store, policy, aws)
    directory = tmp_path / "ev"
    publish_receipt(pending, tmp_path, directory, finalize=False)
    from scripts.run_evidence import (
        AUTOMATIC_STAGES,
        start_supervised_stage,
        record_supervised_exit,
    )

    for stage in AUTOMATIC_STAGES:
        start_supervised_stage(receipt.run_id, DAG_ID, stage, directory=directory)
        record_supervised_exit(
            receipt.run_id, DAG_ID, stage, succeeded=True, directory=directory
        )
    row, service = _metadata_adapter(monkeypatch, receipt, state="success")
    before = store.load()
    clock[0] = receipt.expires_at
    result = runtime._monitor_result(receipt.candidate_id, receipt.run_id)
    assert runtime.monitor_child(
        store, result, lookup=lambda _: row, directory=directory
    )
    first = load_run_evidence(receipt.run_id, dag_id=DAG_ID, directory=directory)
    assert first["status"] == "SUCCEEDED"
    assert runtime.monitor_child(
        store, result, lookup=lambda _: row, directory=directory
    )
    assert (
        load_run_evidence(receipt.run_id, dag_id=DAG_ID, directory=directory) == first
    )
    assert store.load() == before


def test_automatic_receipt_cannot_be_rebound_as_manual(store, policy, aws, tmp_path):
    from scripts.refresh_execution import reserve_failed_run_retry, automatic_receipt
    from scripts.refresh_state import ExecutionBinding

    receipt, pending = reserved(store, policy, aws)
    state = store.load()
    verifier = Mock(return_value=pending.execution)
    with pytest.raises(RefreshStateError, match="separately approved"):
        reserve_failed_run_retry(
            store,
            old_execution=pending.execution,
            new_run_id="manual__unsafe",
            expected_revision=state.revision,
            directory=tmp_path,
            verify_quiescence=verifier,
        )
    verifier.assert_not_called()
    wrong = replace(pending, execution=ExecutionBinding(DAG_ID, "manual__unsafe"))
    with pytest.raises(RefreshStateError, match="different execution"):
        automatic_receipt(state, wrong)
    assert store.load() == state


def test_stage_launch_intent_blocks_duplicate_and_unresolved_next_stage(
    tmp_path, store, policy, aws
):
    from scripts.run_evidence import (
        start_supervised_stage,
        record_supervised_exit,
        load_run_evidence,
        supervised_stage_status,
        require_supervised_success,
    )

    receipt, pending = reserved(store, policy, aws)
    args = (receipt.run_id, DAG_ID)
    kwargs = {"directory": tmp_path}
    start_run_evidence(
        receipt.run_id, rolling_contract(pending), dag_id=DAG_ID, **kwargs
    )
    start_supervised_stage(*args, "bronze", **kwargs)
    for stage in ("bronze", "silver"):
        with pytest.raises(RuntimeError, match="already launched"):
            start_supervised_stage(*args, stage, **kwargs)
    record = load_run_evidence(receipt.run_id, dag_id=DAG_ID, **kwargs)
    assert supervised_stage_status(record) == "UNKNOWN"
    with pytest.raises(RuntimeError, match="incomplete"):
        require_supervised_success(record)
    record_supervised_exit(*args, "bronze", succeeded=False, **kwargs)
    record = load_run_evidence(receipt.run_id, dag_id=DAG_ID, **kwargs)
    assert supervised_stage_status(record) == "OBSERVED_EXIT"
    with pytest.raises(RuntimeError, match="already launched"):
        start_supervised_stage(*args, "silver", **kwargs)


def test_real_process_group_normal_and_failed_exit():
    import sys
    import time

    for code in (0, 7):
        outcome = Mock()
        command = [sys.executable, "-c", f"raise SystemExit({code})"]
        if code:
            with pytest.raises(subprocess.CalledProcessError):
                pipeline_runner._run_before_deadline(
                    command, time.time() + 10, on_quiescent=outcome
                )
        else:
            pipeline_runner._run_before_deadline(
                command, time.time() + 10, on_quiescent=outcome
            )
        outcome.assert_called_once_with(code == 0)


def test_uncertain_group_exit_does_not_report_quiescence(monkeypatch):
    import time
    import sys

    outcome = Mock()
    monkeypatch.setattr(
        pipeline_runner,
        "_wait_group_exit",
        Mock(side_effect=RuntimeError("not quiescent")),
    )
    with pytest.raises(RuntimeError, match="not quiescent"):
        pipeline_runner._run_before_deadline(
            [sys.executable, "-c", "pass"], time.time() + 10, on_quiescent=outcome
        )
    outcome.assert_not_called()


def test_late_callback_preserves_repaired_terminal_record(tmp_path, store, policy, aws):
    from scripts.run_evidence import finalize_run_evidence, load_run_evidence
    from scripts.run_lifecycle import mark_pipeline_success, mark_pipeline_failure

    receipt, pending = reserved(store, policy, aws)
    start_run_evidence(
        receipt.run_id, rolling_contract(pending), dag_id=DAG_ID, directory=tmp_path
    )
    fixed = finalize_run_evidence(
        receipt.run_id,
        "FAILED",
        failure_stage="bronze_ingest_delta",
        dag_id=DAG_ID,
        directory=tmp_path,
    )
    run = child(receipt.candidate_id, receipt.run_id, "failed")
    run.get_task_instances = lambda: [
        SimpleNamespace(task_id="bronze_ingest_delta", state="failed")
    ]
    assert mark_pipeline_failure({"dag_run": run}, directory=tmp_path) == fixed
    with pytest.raises(RuntimeError, match="already terminal"):
        mark_pipeline_success({"dag_run": run}, directory=tmp_path)
    assert load_run_evidence(receipt.run_id, dag_id=DAG_ID, directory=tmp_path) == fixed


def test_concurrent_supervised_claim_has_one_winner(tmp_path, store, policy, aws):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    from scripts.run_evidence import start_supervised_stage

    receipt, pending = reserved(store, policy, aws)
    start_run_evidence(
        receipt.run_id, rolling_contract(pending), dag_id=DAG_ID, directory=tmp_path
    )
    barrier = Barrier(2)

    def claim():
        barrier.wait()
        try:
            start_supervised_stage(receipt.run_id, DAG_ID, "bronze", directory=tmp_path)
            return True
        except RuntimeError as exc:
            assert "already launched" in str(exc)
            return False

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(lambda _: claim(), range(2))) == [False, True]


def test_real_live_process_group_is_not_quiescent():
    import sys

    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True
    )
    try:
        with pytest.raises(RuntimeError, match="not quiescent"):
            pipeline_runner._wait_group_exit(proc.pid, timeout=0)
    finally:
        proc.terminate()
        proc.wait(timeout=10)
    pipeline_runner._wait_group_exit(proc.pid, timeout=0)


def test_locked_repair_rejects_metadata_changed_after_first_inspection(
    tmp_path, store, policy, aws, monkeypatch
):
    from scripts.run_evidence import load_run_evidence

    receipt, pending = reserved(store, policy, aws)
    publish_receipt(pending, tmp_path, tmp_path / "ev", finalize=False)
    row, service = _metadata_adapter(monkeypatch, receipt, state="success")
    inspect = service.inspect_reconciliation

    def changed(*args, **kwargs):
        result = inspect(*args, **kwargs)
        row.conf = {"different": "candidate"}
        return result

    monkeypatch.setattr(service, "inspect_reconciliation", changed)
    with pytest.raises(RuntimeError, match="Guarded terminal repair"):
        runtime.monitor_child(
            store,
            runtime._monitor_result(receipt.candidate_id, receipt.run_id),
            directory=tmp_path / "ev",
            lookup=lambda _: child(receipt.candidate_id, receipt.run_id, "success"),
        )
    assert (
        load_run_evidence(receipt.run_id, dag_id=DAG_ID, directory=tmp_path / "ev")[
            "status"
        ]
        == "RUNNING"
    )


def test_runtime_preflight_failure_stops_before_admission(store, enabled, monkeypatch):
    from scripts import refresh_runtime_preflight as preflight

    gate = Mock(side_effect=RuntimeError("Runtime unavailable"))
    monkeypatch.setattr(preflight, "validate_runtime_configuration", gate)
    factory = Mock()
    monkeypatch.setattr(auth, "runtime_aws_session", factory)
    before = store.load()
    with pytest.raises(RuntimeError, match="Runtime unavailable"):
        runtime.prepare_and_trigger(
            store, discovery(store), lookup=Mock(return_value=None)
        )
    gate.assert_called_once()
    factory.assert_not_called()
    assert store.load() == before
