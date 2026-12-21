"""Airflow-internal B2.3 admission, deterministic trigger and read-only monitoring.

No second scheduler, REST credentials, infrastructure, delivery or unlock.
Only cooperating Airflow workers may call the trusted runtime paths.
"""

import time

import requests

from scripts import refresh_authorization as auth
from scripts.refresh_execution import (
    CONF_KEY,
    DAG_ID,
    automatic_receipt,
    bound_pending,
    load_successful_lineage,
    read_reserved_pending,
    validate_recorded_lineage,
    validate_execution_record,
)
from scripts.refresh_state import ExecutionBinding, ExecutionOwner, RefreshStateError
from scripts.refresh_state_store import RefreshStateConflict
from scripts.refresh_trigger_operator import verify_remote_pins
from scripts.run_evidence import (
    DEFAULT_RUN_EVIDENCE_DIR,
    load_run_evidence,
    load_durable_run_evidence,
    supervised_stage_status,
)


def _record(run, candidate_id, run_id):
    if (
        run.dag_id != DAG_ID
        or run.run_id != run_id
        or run.conf != {CONF_KEY: candidate_id}
        or run.state not in {"queued", "running", "success", "failed"}
    ):
        raise RefreshStateError("Unexpected automatic DagRun identity or state")
    return run


def lookup_child(run_id):
    """Read the actual Airflow metadata by exact identity, not XCom."""
    from airflow.models import DagRun
    from airflow.utils.session import create_session

    with create_session() as session:
        run = (
            session.query(DagRun)
            .filter(
                DagRun.dag_id == DAG_ID,
                DagRun.run_id == run_id,
            )
            .one_or_none()
        )
        if run is None:
            return None
        # Detach only the required fields, not the ORM session.
        from types import SimpleNamespace

        return SimpleNamespace(
            dag_id=run.dag_id, run_id=run.run_id, conf=run.conf, state=run.state
        )


def create_child(candidate_id, run_id):
    """Airflow 2.8.1 internal trigger; never clear/reset an existing DagRun."""
    from airflow.api.common.trigger_dag import trigger_dag
    from airflow.exceptions import DagRunAlreadyExists
    from sqlalchemy.exc import IntegrityError

    try:
        trigger_dag(
            dag_id=DAG_ID,
            run_id=run_id,
            conf={CONF_KEY: candidate_id},
            replace_microseconds=False,
        )
    except (DagRunAlreadyExists, IntegrityError):
        # Only the exact existing run can reconcile a uniqueness conflict.
        pass
    run = lookup_child(run_id)
    if run is None:
        raise RefreshStateError("Automatic trigger outcome unresolved")
    return _record(run, candidate_id, run_id)


def _owned(state, candidate_id):
    pending = state.pending
    if (
        pending is None
        or pending.candidate_id != candidate_id
        or state.effective_owner != ExecutionOwner.refresh(candidate_id)
        or pending.expected_delivery is not None
    ):
        raise RefreshStateConflict("Refresh candidate no longer eligible for ETL")
    return pending


def _no_old_evidence(run_id, directory):
    # A missing DagRun with durable evidence is ambiguous, not a new run.
    for dag_id in (DAG_ID, None):
        try:
            load_run_evidence(run_id, dag_id=dag_id, directory=directory)
        except FileNotFoundError:
            continue
        raise RefreshStateError("Automatic DagRun absent but execution evidence exists")


def _monitor_result(candidate_id, run_id):
    return {"action": "MONITOR", "candidate_id": candidate_id, "run_id": run_id}


def prepare_and_trigger(
    store,
    discovery,
    *,
    lookup=lookup_child,
    trigger=create_child,
    directory=DEFAULT_RUN_EVIDENCE_DIR,
):
    """Continue fresh discovery or an already admitted exact checkpoint.

    PENDING_EXISTS without a matching durable automatic receipt is reserved
    for explicit recovery. A pre-existing exact child is observed without
    requesting new AWS work, even after expiry/revocation.
    """
    action = discovery["action"]
    if action in {"NO_CHANGE", "OWNER_BUSY", "RECOVERY_REQUIRED"}:
        return {"action": "SKIP", "reason": action}
    if action not in {"CANDIDATE_RESERVED", "PENDING_EXISTS"}:
        raise RefreshStateError("Unsupported discovery outcome")
    candidate_id = discovery["candidate_id"]
    state = store.load()
    if (
        action == "PENDING_EXISTS"
        and state.pending is not None
        and state.pending.candidate_id == candidate_id
        and state.pending.expected_delivery is not None
    ):
        return {"action": "SKIP", "reason": "DELIVERY_RECOVERY_REQUIRED"}
    pending = _owned(state, candidate_id)
    receipt = state.automatic_authorization
    admitted = receipt is not None and receipt.candidate_id == candidate_id

    if not admitted:
        if action == "PENDING_EXISTS":
            return {"action": "SKIP", "reason": "UNADMITTED_PENDING_RECOVERY"}
        if (
            state.revision != discovery["state_revision"]
            or pending.execution is not None
        ):
            raise RefreshStateConflict("New candidate changed before admission")

    run_id = "refresh__" + candidate_id
    if admitted and receipt.run_id != run_id:
        raise RefreshStateError("Unexpected automatic authorization identity")
    if pending.execution is not None and (
        not admitted or pending.execution != ExecutionBinding(DAG_ID, run_id)
    ):
        raise RefreshStateError("Do not adopt a different execution")
    existing = lookup(run_id)
    if existing is not None:
        if not admitted or pending.execution is None:
            raise RefreshStateError(
                "DagRun exists without its exact durable reservation"
            )
        _record(existing, candidate_id, run_id)
        return _monitor_result(candidate_id, run_id)
    _no_old_evidence(run_id, directory)

    # The unset path and disabled policy preserve discovery-only operation.
    path = auth.runtime_policy_path()
    if path is None:
        if admitted:
            raise auth.AuthorizationDenied(
                "Missing policy for an admitted automatic refresh"
            )
        return {"action": "SKIP", "reason": "AUTOMATIC_DISABLED"}
    policy = auth.load_authorization_policy(path)
    if not policy.enabled:
        if admitted:
            raise auth.AuthorizationDenied("Automatic authorization revoked")
        return {"action": "SKIP", "reason": "AUTOMATIC_DISABLED"}

    from scripts.refresh_runtime_preflight import validate_runtime_configuration

    validate_runtime_configuration(policy)
    path, raw_bucket, serving_bucket = auth.runtime_scope()
    aws = auth.runtime_aws_session()
    receipt = auth.authorize_automatic_refresh(
        store,
        policy,
        aws,
        candidate_id=candidate_id,
        raw_bucket=raw_bucket,
        serving_bucket=serving_bucket,
    )
    if receipt.run_id != run_id:
        raise RefreshStateError("Unexpected automatic run ID")
    if pending.execution is None:
        with requests.Session() as http:
            auth.prepare_automatic_raw_revisions(
                store,
                path,
                aws,
                http,
                candidate_id=candidate_id,
                run_id=run_id,
                raw_bucket=raw_bucket,
                serving_bucket=serving_bucket,
            )

    def gate(checked_store, *, candidate_id, run_id):
        return auth.require_runtime_authorization(
            checked_store,
            candidate_id=candidate_id,
            run_id=run_id,
            aws_session=aws,
        )

    conf = {CONF_KEY: candidate_id}
    pending = bound_pending(
        store,
        dag_id=DAG_ID,
        run_id=run_id,
        conf=conf,
        automatic_check=gate,
    )
    # Reuse the same verification as the controlled operator and the verified
    # AWS Session, never a mutable S3 latest-object lookup.
    client = aws.client("s3", region_name=auth.REGION)
    try:
        verify_remote_pins(client, pending, raw_bucket)
    finally:
        client.close()

    existing = lookup(run_id)
    if existing is not None:
        _record(existing, candidate_id, run_id)
        return _monitor_result(candidate_id, run_id)
    _no_old_evidence(run_id, directory)
    if (
        bound_pending(
            store,
            dag_id=DAG_ID,
            run_id=run_id,
            conf=conf,
            automatic_check=gate,
        )
        != pending
    ):
        raise RefreshStateConflict("Raw reservation changed before trigger")

    # Never create a new identity on error or reset a previously created child.
    _record(trigger(candidate_id, run_id), candidate_id, run_id)
    return _monitor_result(candidate_id, run_id)


def monitor_child(
    store,
    result,
    *,
    lookup=lookup_child,
    directory=DEFAULT_RUN_EVIDENCE_DIR,
    inspect=None,
    reconcile=None,
):
    """One observation or guarded evidence repair. The Airflow reschedule sensor releases its slot."""
    if result["action"] == "SKIP":
        return True
    if result["action"] != "MONITOR":
        raise RefreshStateError("Invalid ETL monitor request")
    candidate_id, run_id = result["candidate_id"], result["run_id"]
    pending = read_reserved_pending(
        store,
        dag_id=DAG_ID,
        run_id=run_id,
        conf={CONF_KEY: candidate_id},
    )
    state = store.load()
    receipt = automatic_receipt(state, pending)
    if state.pending != pending or receipt is None:
        raise RefreshStateConflict("Automatic monitoring reservation changed")
    run = lookup(run_id)
    if run is None:
        raise RefreshStateError("Reserved child disappeared; reconcile before retry")
    _record(run, candidate_id, run_id)
    if run.state in {"success", "failed"}:
        if inspect is None:
            from scripts.reconciliation_airflow import inspect_reconciliation

            inspect = inspect_reconciliation
        report = inspect(
            DAG_ID, run_id, directory=directory, expected_conf={CONF_KEY: candidate_id}
        )
        success = run.state == "success"
        finalizing = "FINALIZE_SUCCESS" if success else "FINALIZE_FAILURE"
        if (
            report["dag_id"] != DAG_ID
            or report["run_id"] != run_id
            or report["dag_state"] != run.state
            or report.get("conf_matches") is not True
            or report["evidence_format"] != "v2"
            or (success and report["failed_task_ids"])
            or (not success and not report["failed_task_ids"])
            or report["decision"] not in {"ALREADY_CONSISTENT", finalizing}
        ):
            raise RefreshStateError(
                "ETL terminal state lacks consistent authoritative evidence"
            )

        def validate_success(record):
            if store.load() != state:
                raise RefreshStateConflict("Reservation changed before evidence repair")
            if record["status"] == "RUNNING":
                if (
                    record.get("finished_at") is not None
                    or record.get("failure_stage") is not None
                ):
                    raise RefreshStateError("Inconsistent running evidence")
            elif (
                record["status"] != "SUCCEEDED"
                or not record.get("finished_at")
                or record.get("failure_stage") is not None
            ):
                raise RefreshStateError("Inconsistent success evidence")
            validate_recorded_lineage(pending, record)

        def validate_failure(record, failed_tasks):
            if store.load() != state:
                raise RefreshStateConflict("Reservation changed before evidence repair")
            validate_execution_record(pending, record)
            if record["status"] == "RUNNING":
                if (
                    record.get("finished_at") is not None
                    or record.get("failure_stage") is not None
                ):
                    raise RefreshStateError("Inconsistent running evidence")
            elif (
                record["status"] != "FAILED"
                or not record.get("finished_at")
                or record.get("failure_stage") not in failed_tasks
            ):
                raise RefreshStateError("Inconsistent failure evidence")

        if report["decision"] == finalizing:
            if reconcile is None:
                from scripts.reconciliation_airflow import apply_reconciliation

                reconcile = apply_reconciliation
            validation = (
                {"validate_success": validate_success}
                if success
                else {"validate_failure": validate_failure}
            )
            reconcile(
                DAG_ID,
                run_id,
                directory=directory,
                expected_conf={CONF_KEY: candidate_id},
                **validation,
            )
        # Read the durable result, not a repair response or an XCom.
        if success:
            load_successful_lineage(pending, directory=directory)
        else:
            record = load_durable_run_evidence(
                run_id, dag_id=DAG_ID, directory=directory
            )
            validate_failure(record, report["failed_task_ids"])
            if record["status"] != "FAILED":
                raise RefreshStateError("Failure evidence is not durably finalized")
        # A metadata change between inspection and repair must never advance.
        latest = lookup(run_id)
        if latest is None or _record(latest, candidate_id, run_id).state != run.state:
            raise RefreshStateError(
                "Child state changed during evidence reconciliation"
            )
        if store.load() != state:
            raise RefreshStateConflict("Reservation changed during monitoring")
        if success:
            return True
        raise RefreshStateError(
            "Automatic ETL failed; ownership and evidence retained; "
            f"supervised process groups: {supervised_stage_status(record)}"
        )
    if not receipt.admitted_at <= time.time() < receipt.expires_at:
        raise RefreshStateError(
            "ETL observation deadline expired; reconcile existing run"
        )
    return False
