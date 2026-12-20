"""Admission and completion of cooperating NYC V2 production writers.

The state CAS is the ownership authority, not a held process lock. Airflow
metadata and run evidence must agree before successful manual completion.
Do not clear tasks, edit DAG states, or run direct production writers outside
this protocol. Unknown/failed operations retain their owner for recovery.
"""

from scripts.refresh_execution import CONF_KEY, DAG_ID, bound_pending, check_inputs
from scripts.refresh_state import ExecutionBinding, ExecutionOwner, RefreshStateError
from scripts.refresh_state_store import RefreshStateConflict
from scripts.run_evidence import (
    DEFAULT_RUN_EVIDENCE_DIR,
    load_durable_run_evidence,
    load_run_evidence,
)

WRITE_POOL = "nyc_v2_data_write"


def _binding(dag_run):
    if dag_run is None or dag_run.dag_id != DAG_ID:
        raise RefreshStateError("Expected NYC medallion DAG run")
    return ExecutionBinding(dag_run.dag_id, dag_run.run_id)


def admit_manual(store, dag_run, *, acknowledge, directory=DEFAULT_RUN_EVIDENCE_DIR):
    """Refuse ownership conflicts and stale/reused manual run IDs before compute."""
    binding = _binding(dag_run)
    if CONF_KEY in (dag_run.conf or {}):
        raise RefreshStateError("Controlled refresh cannot acquire manual ownership")
    state = store.load()
    owner = ExecutionOwner.manual(binding)
    if state.effective_owner not in (None, owner):
        raise RefreshStateConflict("Another business execution owns shared resources")
    # Clearing a successful/failed run must not create another owner or allow
    # mutable stages to execute against its old evidence.
    for dag_id in (binding.dag_id, None):
        try:
            load_run_evidence(binding.run_id, dag_id=dag_id, directory=directory)
        except FileNotFoundError:
            continue
        raise RefreshStateError("Manual run already has evidence; use a new run ID")
    # Also reconcile the legacy committed/no-pending ACK gap. No SSH/remote
    # work is performed when an owner conflict is already known.
    if state.committed is not None:
        if acknowledge(state.committed) != state.committed.delivery:
            raise RefreshStateError("Committed cache acknowledgment is not verified")
    return store.acquire_manual(binding, expected_revision=state.revision)


def require_write_owner(
    store,
    dag_run,
    execution_contract,
    *,
    directory=DEFAULT_RUN_EVIDENCE_DIR,
    automatic_check=None,
):
    """Guard all data-writing task entry points, including a retry or task clear."""
    binding = _binding(dag_run)
    if CONF_KEY in (dag_run.conf or {}):
        if automatic_check is None:
            from scripts.refresh_authorization import require_runtime_authorization

            automatic_check = require_runtime_authorization
        pending = bound_pending(
            store,
            dag_id=binding.dag_id,
            run_id=binding.run_id,
            conf=dict(dag_run.conf),
            automatic_check=automatic_check,
        )
        check_inputs(pending, execution_contract)
    else:
        pending = None
        if store.load().effective_owner != ExecutionOwner.manual(binding):
            raise RefreshStateConflict("Manual run does not own shared resources")

    record = load_durable_run_evidence(
        binding.run_id, dag_id=binding.dag_id, directory=directory
    )
    if record.get("status") != "RUNNING" or record.get("finished_at") is not None:
        raise RefreshStateError("Run evidence is not active")
    for field in (
        "mode",
        "logical_window",
        "read_scope",
        "write_scope",
        "rerun_semantics",
        "execution_scope",
    ):
        if record.get(field) != execution_contract.get(field):
            raise RefreshStateError("Write contract differs from run evidence")

    # Revalidate after the evidence read. A former owner cannot resume.
    if pending is not None:
        if (
            bound_pending(
                store,
                dag_id=binding.dag_id,
                run_id=binding.run_id,
                conf=dict(dag_run.conf),
                automatic_check=automatic_check,
            )
            != pending
        ):
            raise RefreshStateConflict("Refresh binding changed during admission")
    elif store.load().effective_owner != ExecutionOwner.manual(binding):
        raise RefreshStateConflict("Manual ownership changed during admission")
    return pending


def release_manual_success(store, execution, *, directory=DEFAULT_RUN_EVIDENCE_DIR):
    """Reconcile a successful manual run; a crash before this call retains ownership.

    A failed or unknown run needs explicit recovery, not an automatic unlock.
    Airflow state must be authoritative (not manually marked success).
    """
    from scripts.reconciliation_airflow import inspect_reconciliation

    owner = ExecutionOwner.manual(execution)
    state = store.load()
    if state.effective_owner != owner:
        raise RefreshStateConflict("Not the current manual owner")
    report = inspect_reconciliation(
        execution.dag_id, execution.run_id, directory=directory
    )
    if (
        report["dag_id"] != execution.dag_id
        or report["run_id"] != execution.run_id
        or report["dag_state"] != "success"
        or report["evidence_status"] != "SUCCEEDED"
        or report["evidence_format"] != "v2"
        or report["decision"] != "ALREADY_CONSISTENT"
        or report["failed_task_ids"]
    ):
        raise RefreshStateError("Manual execution is not successfully reconciled")
    record = load_durable_run_evidence(
        execution.run_id, dag_id=execution.dag_id, directory=directory
    )
    if (
        record.get("status") != "SUCCEEDED"
        or not record.get("finished_at")
        or record.get("failure_stage") is not None
    ):
        raise RefreshStateError("Manual terminal evidence is incomplete")
    return store._release_reconciled_owner(owner, expected_revision=state.revision)


def release_completed_refresh(store, candidate_id, *, acknowledge, verify_cleanup):
    """Future runtime completion boundary, not a force-unlock or cleanup command.

    The trusted cleanup adapter must independently reconcile the actual owned
    temporary resources and return the exact candidate ID only after proving
    they are gone (or that none were acquired). No default success adapter.
    Recheck ACK even when a previous response may have been lost. The final
    CAS prevents release of a changed snapshot or a different owner.
    """
    owner = ExecutionOwner.refresh(candidate_id)
    state = store.load()
    if (
        state.effective_owner != owner
        or state.pending is not None
        or state.committed is None
        or state.committed.candidate_id != candidate_id
    ):
        raise RefreshStateConflict("Refresh is not the committed current owner")
    if acknowledge(state.committed) != state.committed.delivery:
        raise RefreshStateError("Committed cache acknowledgment is not verified")
    if verify_cleanup(state.committed) != candidate_id:
        raise RefreshStateError("Owned resource cleanup is not verified")
    return store._release_reconciled_owner(owner, expected_revision=state.revision)
