"""Read-only Airflow 2.8.1 and production-side evidence for the C4 host.

Run inside the existing worker. Never triggers tasks, acknowledges a commit,
changes a DAG state, clears ownership, or provisions infrastructure.
"""
import json
import sys
from datetime import datetime

PARENT = "nyc_taxi_refresh_discovery"
CHILD = "nyc_taxi_medallion_delta"
TASKS = {
    "discover_refresh_candidate", "prepare_and_trigger_etl", "monitor_etl",
    "certify_redshift_publication", "complete_refresh",
}
TERMINAL_RUN = {"success", "failed"}
TERMINAL_TASK = {"success", "failed", "skipped", "upstream_failed", "removed"}


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def outcome(discovery, completion, revision, committed_candidate):
    """Match the exact durable completion, not just the ALL_DONE leaf state."""
    require(isinstance(discovery, dict) and isinstance(completion, dict), "XCom missing")
    action = discovery.get("action")
    if action == "NO_CHANGE":
        require(completion == {"action": "SKIP"} and
                discovery.get("state_revision") == revision, "No-change mismatch")
    else:
        require(action in {"CANDIDATE_RESERVED", "PENDING_EXISTS", "RECOVERY_REQUIRED"}
                and completion.get("action") == "COMPLETED"
                and completion.get("candidate_id") == discovery.get("candidate_id") == committed_candidate
                and committed_candidate is not None
                and completion.get("state_revision") == revision, "Completion mismatch")
    return action


def metadata(end, *, boot=False):
    from airflow import __version__
    from airflow.models import DagModel, DagRun, TaskInstance, XCom
    from airflow.utils.session import create_session
    from sqlalchemy import or_

    require(__version__ == "2.8.1", "Unverified Airflow version")
    with create_session() as session:
        live_runs = session.query(DagRun).filter(
            or_(DagRun.state.is_(None), DagRun.state.notin_(TERMINAL_RUN))
        ).count()
        live_tasks = session.query(TaskInstance).filter(
            TaskInstance.state.isnot(None),
            TaskInstance.state.notin_(TERMINAL_TASK),
        ).count()
        if boot:
            models = session.query(DagModel).filter(DagModel.is_paused.is_(False)).all()
            require({m.dag_id for m in models} == {PARENT, CHILD},
                    "Unexpected admission configuration; review restored DAG pause states")
            require(not live_runs and not live_tasks, "Existing unfinished Airflow execution")
            require(not session.query(DagRun).filter(
                DagRun.dag_id == PARENT, DagRun.data_interval_end == end,
                DagRun.run_type == "scheduled",
            ).count(), "Expected interval already has a scheduled run")
            return {"boot_ready": True}
        rows = session.query(DagRun).filter(
            DagRun.dag_id == PARENT, DagRun.data_interval_end == end,
            DagRun.run_type == "scheduled",
        ).all()
        if len(rows) == 0:
            return {"status": "WAIT"}
        require(len(rows) == 1, "Ambiguous scheduled interval")
        run = rows[0]
        if run.state != "success":
            return {"status": "FAILED" if run.state == "failed" else "WAIT"}
        tasks = session.query(TaskInstance).filter(
            TaskInstance.dag_id == PARENT, TaskInstance.run_id == run.run_id
        ).all()
        require(len(tasks) == len(TASKS) and {t.task_id for t in tasks} == TASKS
                and all(t.state == "success" for t in tasks), "Incomplete task success")
        require(not live_runs and not live_tasks, "Other unfinished Airflow work")
        def pull(task):
            return XCom.get_one(run_id=run.run_id, dag_id=PARENT, task_id=task,
                                key="return_value", session=session)
        return {
            "status": "TERMINAL", "dag_id": run.dag_id, "run_type": str(run.run_type),
            "run_state": run.state, "interval_start": run.data_interval_start.isoformat(),
            "interval_end": run.data_interval_end.isoformat(), "run_ended_at": run.end_date.isoformat(),
            "discovery": pull("discover_refresh_candidate"), "completion": pull("complete_refresh"),
            "all_tasks_terminal": True,
        }


def worker_idle():
    from airflow.providers.celery.executors.celery_executor import app
    import redis
    import os

    inspector = app.control.inspect(timeout=5)
    nodes = inspector.ping()
    require(isinstance(nodes, dict) and len(nodes) == 1, "Expected exactly one Celery worker")
    for inspect in (inspector.active, inspector.reserved, inspector.scheduled):
        reply = inspect()
        require(isinstance(reply, dict) and set(reply) == set(nodes)
                and all(v == [] for v in reply.values()), "Celery not idle")
    broker = redis.Redis.from_url(os.environ["AIRFLOW__CELERY__BROKER_URL"],
                                 socket_timeout=5, socket_connect_timeout=5)
    # Quiescence includes unacked deliveries and every Redis queue, not merely
    # the default queue. Only Kombu binding sets are non-work broker metadata.
    for key in broker.scan_iter(count=100):
        kind = broker.type(key)
        require(kind == b"set" and key.startswith(b"_kombu.binding."),
                "Unexpected or nonempty Redis broker key")


def proof(end):
    from scripts.refresh_state_store import RefreshStateStore
    from scripts.refresh_ssh_transport import SSHTransport
    from scripts.refresh_recovery import RecoveryAction, decide_recovery
    from scripts.refresh_runtime_preflight import verify_live_identities
    from scripts.refresh_redshift_infrastructure import verify_stack_absent, REGION
    import boto3

    result = metadata(end)
    require(result["status"] == "TERMINAL", "Expected successful scheduled run")
    worker_idle()
    store = RefreshStateStore()
    state = store.load()
    require(state.effective_owner is None and state.pending is None, "Unresolved owner or candidate")
    discovery, completion = result.pop("discovery"), result.pop("completion")
    action = outcome(discovery, completion, state.revision,
                     state.committed.candidate_id if state.committed else None)
    # observe refuses a reserved cache; decide_recovery verifies the exact
    # committed delivery (or explicitly adopted initial predecessor).
    require(decide_recovery(state, SSHTransport.from_environment().observe())
            is RecoveryAction.IDLE, "VPS identity or reservation unresolved")
    verify_live_identities()
    verify_stack_absent(boto3.Session(profile_name="nyc-v2-deploy", region_name=REGION))
    require(store.load() == state, "State changed during observation")
    worker_idle()
    final = metadata(end)
    require(final["status"] == "TERMINAL" and final["discovery"] == discovery
            and final["completion"] == completion and
            final["run_ended_at"] == result["run_ended_at"], "Airflow evidence changed")
    result.update(discovery_action=action, completion_action=completion["action"],
                  force_content_verification=discovery.get("force_content_verification"),
                  certified_delivery_verified=action != "NO_CHANGE",
                  state_committed_no_owner_or_pending=True,
                  exact_vps_identity_and_no_reservation=True,
                  warehouse_absence_verified=True, state_revision=state.revision)
    return result


def main():
    mode, raw_end = sys.argv[1:]
    end = datetime.fromisoformat(raw_end)
    require(end.tzinfo is not None, "Aware interval end required")
    if mode == "boot":
        result = metadata(end, boot=True)
        from scripts.refresh_runtime_preflight import validate_runtime_configuration, verify_live_identities
        validate_runtime_configuration(require_enabled=False)
        from scripts.refresh_state_store import RefreshStateStore
        state = RefreshStateStore().load()
        require(state.effective_owner is None or state.effective_owner.kind == "REFRESH",
                "Existing manual owner requires operator recovery")
        verify_live_identities()
        worker_idle()
    elif mode == "poll":
        result = metadata(end)
        # XCom payload is used only by the post-fence proof.
        result = {"status": result["status"]}
    elif mode == "proof":
        result = proof(end)
    else:
        raise ValueError("Unknown observation mode")
    print("C4_OBSERVATION=" + json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        # Never log external errors that may include private parameters.
        print("C4_OBSERVATION_BLOCKED=" + type(exc).__name__, file=sys.stderr)
        sys.exit(1)
