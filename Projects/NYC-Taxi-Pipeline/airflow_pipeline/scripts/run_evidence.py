"""Atomic, per-run-locked lifecycle evidence store (legacy V1 and namespaced V2).

Linux / WSL only: fcntl advisory locks require cooperating writers and a shared
filesystem with functioning flock support (verify Docker volume semantics).
Existing V1 JSON remains byte-for-byte untouched until explicitly reconciled.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping

DEFAULT_RUN_EVIDENCE_DIR = (
    Path(__file__).resolve().parents[1] / "data" / "control" / "run_evidence"
)
TERMINAL_STATUSES = {"SUCCEEDED", "FAILED"}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _require_id(name: str, value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _record_path(run_id: str, directory: Path, *, dag_id: str | None = None) -> Path:
    _require_id("run_id", run_id)
    directory = Path(directory)
    if dag_id is None:
        return directory / f"{hashlib.sha256(run_id.encode('utf-8')).hexdigest()}.json"
    _require_id("dag_id", dag_id)
    identity = json.dumps([dag_id, run_id], ensure_ascii=False, separators=(",", ":"))
    return (
        directory
        / "v2"
        / f"{hashlib.sha256(identity.encode('utf-8')).hexdigest()}.json"
    )


@contextmanager
def evidence_write_lock(
    run_id: str,
    *,
    directory: Path = DEFAULT_RUN_EVIDENCE_DIR,
    blocking: bool = True,
) -> Iterator[None]:
    """Serialize cooperating writers for a run_id, across V1 and V2 namespaces.

    Never delete .lock files: unlinking allows concurrent writers to lock different inodes.
    """
    _require_id("run_id", run_id)
    directory = Path(directory)
    if (directory.parent / ".control-volume-migrated").exists():
        raise RuntimeError(
            "Control state migrated to Docker volume; use the Airflow container"
        )
    lock_dir = directory / ".locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock_path = lock_dir / f"{hashlib.sha256(run_id.encode('utf-8')).hexdigest()}.lock"
    with lock_path.open("a+b") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _sync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write_atomic(path: Path, record: Mapping[str, Any]) -> None:
    # V2 namespace and evidence directory may be created by the first run.
    path.parent.mkdir(parents=True, exist_ok=True)
    _sync_directory(path.parent.parent)
    if path.parent.name == "v2":
        _sync_directory(path.parent.parent.parent)
    fd, temp_name = tempfile.mkstemp(
        prefix=f"{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(dict(record), handle, sort_keys=True, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
        _sync_directory(path.parent)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def start_run_evidence(
    run_id: str,
    execution_contract: Mapping[str, Any],
    *,
    directory: Path = DEFAULT_RUN_EVIDENCE_DIR,
    started_at: str | None = None,
    dag_id: str | None = None,
) -> dict[str, Any]:
    required = {
        "mode",
        "logical_window",
        "read_scope",
        "write_scope",
        "rerun_semantics",
    }
    missing = sorted(required - set(execution_contract.keys()))
    if missing:
        raise ValueError(f"Execution contract missing fields: {missing}")
    path = _record_path(run_id, directory, dag_id=dag_id)
    record = {
        "schema_version": 2 if dag_id is not None else 1,
        "run_id": run_id,
        "mode": execution_contract["mode"],
        "execution_scope": execution_contract.get("execution_scope"),
        "logical_window": dict(execution_contract["logical_window"]),
        "read_scope": dict(execution_contract["read_scope"]),
        "write_scope": execution_contract["write_scope"],
        "rerun_semantics": execution_contract["rerun_semantics"],
        "status": "RUNNING",
        "started_at": started_at or _utc_now_iso(),
        "finished_at": None,
        "failure_stage": None,
    }
    if dag_id is not None:
        record["dag_id"] = dag_id
    with evidence_write_lock(run_id, directory=directory):
        if path.exists():
            raise RuntimeError(f"Run evidence already exists: {run_id}")
        # An old record cannot be proven to belong to a particular DAG.
        # Refuse a silent cross-version overwrite/restart for the same run_id.
        if dag_id is not None and _record_path(run_id, directory).exists():
            raise RuntimeError(f"Legacy run evidence already exists: {run_id}")
        _write_atomic(path, record)
    return record


def load_run_evidence(
    run_id: str,
    *,
    directory: Path = DEFAULT_RUN_EVIDENCE_DIR,
    dag_id: str | None = None,
) -> dict[str, Any]:
    path = _record_path(run_id, directory, dag_id=dag_id)
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise FileNotFoundError(f"Run evidence not found: {run_id}") from None
    if not isinstance(record, dict) or record.get("run_id") != run_id:
        raise RuntimeError("Run evidence identity mismatch")
    if dag_id is not None:
        if record.get("schema_version") != 2 or record.get("dag_id") != dag_id:
            raise RuntimeError("Run evidence identity mismatch")
    else:
        if record.get("schema_version") != 1 or "dag_id" in record:
            raise RuntimeError("Legacy run evidence identity mismatch")
    return record


def load_durable_run_evidence(
    run_id: str,
    *,
    dag_id: str,
    directory: Path = DEFAULT_RUN_EVIDENCE_DIR,
) -> dict[str, Any]:
    """Recover a potentially visible but unacknowledged atomic replacement."""
    with evidence_write_lock(run_id, directory=directory, blocking=False):
        record = load_run_evidence(run_id, dag_id=dag_id, directory=directory)
        path = _record_path(run_id, directory, dag_id=dag_id)
        for folder in (path.parent, path.parent.parent, path.parent.parent.parent):
            _sync_directory(folder)
        return record


def _finalize_locked(
    run_id: str,
    status: str,
    *,
    failure_stage: str | None,
    directory: Path,
    finished_at: str | None,
    dag_id: str | None,
) -> dict[str, Any]:
    """Caller MUST hold evidence_write_lock(run_id, directory=...)."""
    record = load_run_evidence(run_id, directory=directory, dag_id=dag_id)
    if record.get("status") != "RUNNING":
        raise RuntimeError(f"Run evidence is already terminal: {record.get('status')}")
    record["status"] = status
    record["finished_at"] = finished_at or _utc_now_iso()
    record["failure_stage"] = failure_stage if status == "FAILED" else None
    _write_atomic(_record_path(run_id, directory, dag_id=dag_id), record)
    return record


def finalize_run_evidence(
    run_id: str,
    status: str,
    *,
    failure_stage: str | None = None,
    directory: Path = DEFAULT_RUN_EVIDENCE_DIR,
    finished_at: str | None = None,
    dag_id: str | None = None,
    allow_same_terminal: bool = False,
) -> dict[str, Any]:
    if status not in TERMINAL_STATUSES:
        raise ValueError(f"Unsupported terminal status: {status}")
    if status == "FAILED" and not failure_stage:
        raise ValueError("FAILED run requires failure_stage")
    with evidence_write_lock(run_id, directory=directory):
        if allow_same_terminal:
            if dag_id is None:
                raise ValueError("Idempotent callback requires exact V2 identity")
            record = load_run_evidence(run_id, dag_id=dag_id, directory=directory)
            if (
                record.get("status") == status
                and record.get("finished_at")
                and record.get("failure_stage")
                == (failure_stage if status == "FAILED" else None)
            ):
                path = _record_path(run_id, directory, dag_id=dag_id)
                for folder in (
                    path.parent,
                    path.parent.parent,
                    path.parent.parent.parent,
                ):
                    _sync_directory(folder)
                return record
        return _finalize_locked(
            run_id,
            status,
            failure_stage=failure_stage,
            directory=directory,
            finished_at=finished_at,
            dag_id=dag_id,
        )


def record_refresh_lineage(
    run_id: str,
    dag_id: str,
    lineage: Mapping[str, Any],
    *,
    directory: Path = DEFAULT_RUN_EVIDENCE_DIR,
) -> None:
    """Attach the actual publish-task receipt once, using the existing run lock.

    The controlled DAG is the trusted writer. A terminal record is immutable.
    This is storage, not a substitute for validating lineage at commit.
    """
    with evidence_write_lock(run_id, directory=directory):
        record = load_run_evidence(run_id, dag_id=dag_id, directory=directory)
        if record.get("status") != "RUNNING":
            raise RuntimeError("Cannot attach lineage to a terminal run")
        if "refresh_lineage" in record:
            if record["refresh_lineage"] != lineage:
                raise RuntimeError("Refresh lineage is already recorded")
            # A previous replace may have succeeded before fsync failed.
        record["refresh_lineage"] = dict(lineage)
        _write_atomic(_record_path(run_id, directory, dag_id=dag_id), record)


# Automatic ETL uses one existing evidence journal, not another state store.
AUTOMATIC_STAGES = ("bronze", "silver", "gold", "publish")
_STAGE_OUTCOMES = {"STARTED", "EXITED_SUCCESS", "EXITED_FAILURE"}


def _supervised_stages(record):
    stages = record.get("supervised_stages")
    if stages is None:
        if "supervised_stages" in record:
            raise RuntimeError("Invalid supervised stage evidence")
        return {}
    if (
        not isinstance(stages, dict)
        or set(stages) != set(AUTOMATIC_STAGES[: len(stages)])
        or any(
            type(value) is not str or value not in _STAGE_OUTCOMES
            for value in stages.values()
        )
    ):
        raise RuntimeError("Invalid supervised stage evidence")
    if any(
        stages[stage] != "EXITED_SUCCESS"
        for stage in AUTOMATIC_STAGES[: max(0, len(stages) - 1)]
    ):
        raise RuntimeError("Unresolved predecessor in supervised stage evidence")
    return stages


def start_supervised_stage(
    run_id, dag_id, stage, *, directory=DEFAULT_RUN_EVIDENCE_DIR
):
    """Persist launch intent before spawning (including duplicate try_number=1)."""
    with evidence_write_lock(run_id, directory=directory):
        record = load_run_evidence(run_id, dag_id=dag_id, directory=directory)
        stages = _supervised_stages(record)
        if (
            record.get("status") != "RUNNING"
            or record.get("finished_at") is not None
            or len(stages) >= len(AUTOMATIC_STAGES)
            or stage != AUTOMATIC_STAGES[len(stages)]
            or any(value != "EXITED_SUCCESS" for value in stages.values())
        ):
            raise RuntimeError(
                "Automatic stage already launched or predecessor unresolved"
            )
        record["supervised_stages"] = {**stages, stage: "STARTED"}
        _write_atomic(_record_path(run_id, directory, dag_id=dag_id), record)


def record_supervised_exit(
    run_id, dag_id, stage, *, succeeded, directory=DEFAULT_RUN_EVIDENCE_DIR
):
    """Trusted supervisor reports an observed, reaped and absent local group.

    Never use a process ID read from a previous journal as proof. A crashed
    supervisor or missing receipt leaves STARTED, requiring external recovery.
    """
    if type(succeeded) is not bool:
        raise ValueError("Expected observed exit outcome")
    with evidence_write_lock(run_id, directory=directory):
        record = load_run_evidence(run_id, dag_id=dag_id, directory=directory)
        stages = _supervised_stages(record)
        if record.get("status") != "RUNNING" or stages.get(stage) != "STARTED":
            raise RuntimeError("Stage exit receipt cannot overwrite existing evidence")
        record["supervised_stages"] = {
            **stages,
            stage: "EXITED_SUCCESS" if succeeded else "EXITED_FAILURE",
        }
        _write_atomic(_record_path(run_id, directory, dag_id=dag_id), record)


def supervised_stage_status(record):
    """Observation of supervised local groups only, not host-wide quiescence."""
    stages = _supervised_stages(record)
    if not stages or "STARTED" in stages.values():
        return "UNKNOWN"
    return "OBSERVED_EXIT"


def require_supervised_success(record):
    # Legacy B2.3 evidence predates supervision; existing actual lineage
    # remains valid. For new supervised runs, partial receipts are not success.
    if "supervised_stages" in record:
        stages = _supervised_stages(record)
        if set(stages) != set(AUTOMATIC_STAGES) or any(
            value != "EXITED_SUCCESS" for value in stages.values()
        ):
            raise RuntimeError("Automatic stage exits are incomplete")


# B3 checkpoints extend the existing child journal, not the Gold terminal state.
REDSHIFT_PHASES = (
    "STARTED",
    "STAGED",
    "PROVISION_INTENT",
    "PROVISIONED",
    "TRUST_BOUND",
    "BOOTSTRAPPED",
    "RECONCILED",
    "CERTIFIED",
)


def record_redshift_checkpoint(
    run_id, dag_id, phase, payload, *, directory=DEFAULT_RUN_EVIDENCE_DIR
):
    """Append one ordered, durable checkpoint for the sole publication owner.

    An unfinished checkpoint is not permission to repeat a side effect. Only
    complete certification can be replayed automatically without new writes.
    """
    if phase not in REDSHIFT_PHASES or type(payload) is not dict:
        raise ValueError("Invalid Redshift checkpoint")
    with evidence_write_lock(run_id, directory=directory, blocking=False):
        record = load_run_evidence(run_id, dag_id=dag_id, directory=directory)
        if record.get("status") != "SUCCEEDED" or not record.get("refresh_lineage"):
            raise RuntimeError("Certified Gold execution required")
        checkpoints = record.get("redshift_checkpoints", {})
        if (
            type(checkpoints) is not dict
            or set(checkpoints) != set(REDSHIFT_PHASES[: len(checkpoints)])
            or len(checkpoints) >= len(REDSHIFT_PHASES)
            or phase != REDSHIFT_PHASES[len(checkpoints)]
        ):
            raise RuntimeError(
                "Redshift attempt already started or checkpoint unresolved"
            )
        record["redshift_checkpoints"] = {**checkpoints, phase: payload}
        _write_atomic(_record_path(run_id, directory, dag_id=dag_id), record)


def record_redshift_lifecycle(
    run_id, dag_id, field, payload, *, directory=DEFAULT_RUN_EVIDENCE_DIR
):
    """Durably record B4 evidence without changing terminal Gold status.

    All fields are append-only and exact replay is idempotent. Cleanup may
    not overwrite publication or recovery evidence to make a run releasable.
    """
    allowed = {
        "partial_inventory",
        "publication_closed",
        "cleanup_intent",
        "cleanup_verified",
    }
    if field not in allowed or type(payload) is not dict:
        raise ValueError("Invalid Redshift lifecycle evidence")
    with evidence_write_lock(run_id, directory=directory, blocking=False):
        record = load_run_evidence(run_id, dag_id=dag_id, directory=directory)
        checkpoints = record.get("redshift_checkpoints", {})
        if (
            record.get("status") != "SUCCEEDED"
            or type(checkpoints) is not dict
            or not checkpoints
            or set(checkpoints) != set(REDSHIFT_PHASES[: len(checkpoints)])
        ):
            raise RuntimeError("Missing or invalid publication evidence")
        lifecycle = record.get("redshift_lifecycle", {})
        if type(lifecycle) is not dict or set(lifecycle) - allowed:
            raise RuntimeError("Invalid Redshift lifecycle record")
        if field in lifecycle:
            if lifecycle[field] != payload:
                raise RuntimeError("Conflicting Redshift lifecycle evidence")
            return
        if field == "partial_inventory" and (
            "PROVISION_INTENT" not in checkpoints or "PROVISIONED" in checkpoints
        ):
            raise RuntimeError("Partial inventory outside initial apply")
        if field == "cleanup_intent" and (
            "PROVISION_INTENT" not in checkpoints
            or (
                "CERTIFIED" not in checkpoints and "publication_closed" not in lifecycle
            )
        ):
            raise RuntimeError("Cleanup lacks owned, stopped publication")
        if field == "cleanup_verified" and lifecycle.get("cleanup_intent") != payload:
            raise RuntimeError("Cleanup completion does not match intent")
        record["redshift_lifecycle"] = {**lifecycle, field: payload}
        _write_atomic(_record_path(run_id, directory, dag_id=dag_id), record)
