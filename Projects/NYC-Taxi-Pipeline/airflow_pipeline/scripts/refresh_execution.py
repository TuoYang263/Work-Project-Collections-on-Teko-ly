"""Controlled rolling refresh and actual execution lineage.

The DAG remains manual. Its caller must reserve the exact run in durable state
before triggering it. No arbitrary month or S3 version overrides are accepted.
"""

from dataclasses import replace
from pathlib import Path
import json

from scripts.gold_release_plan import build_gold_release_spec
from scripts.refresh_state import (
    ExecutionBinding,
    ExecutionOwner,
    PendingCandidate,
    RefreshStateError,
)
from scripts.refresh_state_store import RefreshStateConflict
from scripts.rolling_execution_contract import build_rolling_execution_contract
from scripts.source_discovery import DiscoveryResult
from scripts.serving_snapshot_integrity import TABLES
from scripts.run_evidence import (
    DEFAULT_RUN_EVIDENCE_DIR,
    load_run_evidence,
    load_durable_run_evidence,
    record_refresh_lineage,
    require_supervised_success,
)

DAG_ID = "nyc_taxi_medallion_delta"
CONF_KEY = "refresh_candidate_id"


def rolling_contract(pending: PendingCandidate) -> dict:
    candidate = pending.candidate
    return build_rolling_execution_contract(
        DiscoveryResult(
            candidate.logical_months,
            candidate.boundary_month,
            tuple(source.metadata for source in candidate.sources),
        )
    )


def _reserved_snapshot(store, *, dag_id, run_id, conf):
    if type(conf) is not dict or set(conf) != {CONF_KEY} or dag_id != DAG_ID:
        raise RefreshStateError("Invalid controlled refresh trigger")
    state = store.load()
    pending = state.pending
    if (
        pending is None
        or pending.candidate_id != conf[CONF_KEY]
        or state.effective_owner != ExecutionOwner.refresh(pending.candidate_id)
        or not pending.raw_ready
        or pending.execution != ExecutionBinding(dag_id, run_id)
        or pending.expected_delivery is not None
    ):
        raise RefreshStateError("Refresh execution is not reserved for this exact run")
    return state, pending


def read_reserved_pending(store, *, dag_id, run_id, conf):
    """Identity only, for read-only observation and recording completed evidence."""
    return _reserved_snapshot(store, dag_id=dag_id, run_id=run_id, conf=conf)[1]


def automatic_receipt(state, pending):
    receipt = state.automatic_authorization
    if (
        receipt is not None
        and pending is not None
        and receipt.candidate_id == pending.candidate_id
    ):
        if pending.execution != ExecutionBinding(DAG_ID, receipt.run_id):
            raise RefreshStateError(
                "Automatic authorization binds a different execution"
            )
        return receipt
    return None


def bound_pending(
    store, *, dag_id, run_id, conf, automatic_check=None
) -> PendingCandidate:
    """Check reservation plus live policy for a new automatic side effect.

    Legacy REST/operator callers do not supply a trusted automatic gate and
    therefore cannot trigger an automatically reserved execution.
    """
    state, pending = _reserved_snapshot(store, dag_id=dag_id, run_id=run_id, conf=conf)
    receipt = automatic_receipt(state, pending)
    if receipt is not None:
        if automatic_check is None:
            raise RefreshStateError(
                "Automatic compute authorization is not wired for this entry point"
            )
        actual = automatic_check(
            store, candidate_id=pending.candidate_id, run_id=run_id
        )
        if actual != receipt or store.load() != state:
            raise RefreshStateConflict("Automatic reservation changed during admission")
    return pending


def check_inputs(pending, contract, references=None):
    if contract != rolling_contract(pending):
        raise RefreshStateError("Execution contract differs from candidate")
    pins = [ref.as_reader_reference() for ref in pending.raw_references]
    if references is not None and references != pins:
        raise RefreshStateError("Bronze inputs differ from reserved raw versions")
    return pins


def _validate_versions(versions):
    if (
        type(versions) is not dict
        or set(versions) != set(TABLES)
        or any(type(v) is not int or v < 0 for v in versions.values())
    ):
        raise RefreshStateError("Expected six exact Gold Delta versions")


def _check_run(record, pending):
    contract = rolling_contract(pending)
    for field in (
        "mode",
        "logical_window",
        "read_scope",
        "write_scope",
        "rerun_semantics",
    ):
        if record.get(field) != contract[field]:
            raise RefreshStateError("Run evidence differs from rolling contract")
    if record.get("execution_scope") != contract.get("execution_scope"):
        raise RefreshStateError("Run evidence has unexpected execution scope")


def capture_published_lineage(
    pending,
    *,
    execution_contract,
    bronze_references,
    release_spec,
    base_dir,
    directory=DEFAULT_RUN_EVIDENCE_DIR,
):
    """Call only after Bronze and publish subprocesses returned successfully.

    Persist the actual Bronze task output and actual Gold active manifest in the
    existing per-run journal. A lost receipt is not reconstructed from pending.
    The DAG success callback must still mark the run SUCCEEDED.
    """
    if not pending.raw_ready or pending.execution is None:
        raise RefreshStateError("Missing complete execution reservation")
    if bronze_references is None:
        raise RefreshStateError("Missing successful Bronze task output")
    check_inputs(pending, execution_contract, bronze_references)
    binding = pending.execution
    spec = build_gold_release_spec(
        dag_id=binding.dag_id, run_id=binding.run_id, base_dir=str(base_dir)
    )
    if release_spec != spec:
        raise RefreshStateError("Gold release specification differs from execution")
    path = Path(spec["active_manifest"])
    if path.is_symlink() or not path.is_file():
        raise RefreshStateError("Missing or unsafe Gold manifest")
    manifest = json.loads(path.read_bytes())
    if (
        type(manifest) is not dict
        or set(manifest)
        != {
            "schema_version",
            "release_id",
            "logical_window",
            "table_paths",
            "table_versions",
        }
        or type(manifest["schema_version"]) is not int
        or manifest["schema_version"] != 1
        or manifest["release_id"] != binding.gold_release_id
        or manifest["logical_window"] != execution_contract["logical_window"]
        or manifest["table_paths"]
        != {name: str(Path(spec["candidate_root"]) / name) for name in TABLES}
    ):
        raise RefreshStateError("Published Gold manifest differs from bound execution")
    _validate_versions(manifest["table_versions"])
    record = load_run_evidence(
        binding.run_id, dag_id=binding.dag_id, directory=directory
    )
    _check_run(record, pending)
    lineage = {
        "schema_version": 1,
        "candidate_id": pending.candidate_id,
        "raw_references": bronze_references,
        "gold_release_id": manifest["release_id"],
        "logical_window": manifest["logical_window"],
        "gold_delta_versions": manifest["table_versions"],
    }
    record_refresh_lineage(binding.run_id, binding.dag_id, lineage, directory=directory)
    return lineage


def load_successful_lineage(pending, *, directory=DEFAULT_RUN_EVIDENCE_DIR):
    """Read durable actual execution evidence, not an assertion from pending."""
    if pending.execution is None or not pending.raw_ready:
        raise RefreshStateError("Missing execution reservation")
    binding = pending.execution
    record = load_durable_run_evidence(
        binding.run_id, dag_id=binding.dag_id, directory=directory
    )
    if (
        record.get("status") != "SUCCEEDED"
        or not record.get("finished_at")
        or record.get("failure_stage") is not None
    ):
        raise RefreshStateError("Refresh run is not successfully finalized")
    return validate_recorded_lineage(pending, record)


def validate_execution_record(pending, record):
    """Match the exact V2 run and reserved execution contract."""
    if pending.execution is None or not pending.raw_ready:
        raise RefreshStateError("Missing execution reservation")
    binding = pending.execution
    if (
        record.get("schema_version") != 2
        or record.get("dag_id") != binding.dag_id
        or record.get("run_id") != binding.run_id
    ):
        raise RefreshStateError("Run evidence identity mismatch")
    _check_run(record, pending)


def validate_recorded_lineage(pending, record):
    """Validate actual recorded lineage without requiring a terminal status."""
    if pending.execution is None or not pending.raw_ready:
        raise RefreshStateError("Missing execution reservation")
    binding = pending.execution
    validate_execution_record(pending, record)
    require_supervised_success(record)
    lineage = record.get("refresh_lineage")
    if (
        type(lineage) is not dict
        or set(lineage)
        != {
            "schema_version",
            "candidate_id",
            "raw_references",
            "gold_release_id",
            "logical_window",
            "gold_delta_versions",
        }
        or type(lineage["schema_version"]) is not int
        or lineage["schema_version"] != 1
        or lineage["candidate_id"] != pending.candidate_id
        or lineage["gold_release_id"] != binding.gold_release_id
        or lineage["logical_window"] != rolling_contract(pending)["logical_window"]
        or lineage["raw_references"]
        != [r.as_reader_reference() for r in pending.raw_references]
    ):
        raise RefreshStateError("Missing or mismatched actual execution lineage")
    _validate_versions(lineage["gold_delta_versions"])
    return lineage


def verify_staged_lineage(
    pending, manifest_bytes, *, directory=DEFAULT_RUN_EVIDENCE_DIR
):
    """Link the independently persisted run receipt to the certified R2 manifest."""
    lineage = load_successful_lineage(pending, directory=directory)
    manifest = json.loads(manifest_bytes)
    if (
        type(manifest) is not dict
        or type(manifest.get("schema_version")) is not int
        or manifest["schema_version"] != 2
    ):
        raise RefreshStateError("Expected R2 staged release manifest")
    _validate_versions(manifest.get("gold_delta_versions"))
    for name in ("gold_release_id", "logical_window", "gold_delta_versions"):
        if manifest.get(name) != lineage[name]:
            raise RefreshStateError(f"Staged release lineage mismatch: {name}")
    return lineage


def reserve_failed_run_retry(
    store,
    *,
    old_execution,
    new_run_id,
    expected_revision,
    verify_quiescence=None,
    directory=DEFAULT_RUN_EVIDENCE_DIR,
):
    """Explicitly reserve a NEW run after authoritative failure reconciliation.

    Never clear/reuse an old controlled DagRun or retry an ambiguous run.
    Operators must not concurrently clear tasks or edit Airflow run states.
    This reserves identity only; it does not trigger or approve paid compute.
    The trusted runtime adapter must independently verify that no old
    writing task or subprocess remains active, and return old_execution.
    An Airflow FAILED record alone does not establish process quiescence.
    """
    if (
        not isinstance(old_execution, ExecutionBinding)
        or old_execution.dag_id != DAG_ID
    ):
        raise RefreshStateError("Expected controlled execution identity")
    new_execution = ExecutionBinding(DAG_ID, new_run_id)
    if new_execution == old_execution:
        raise RefreshStateError("Retry requires a new run identity")

    snapshot = store.load()
    pending = snapshot.pending
    if (
        snapshot.revision != expected_revision
        or pending is None
        or pending.execution != old_execution
        or pending.expected_delivery is not None
        or snapshot.effective_owner != ExecutionOwner.refresh(pending.candidate_id)
    ):
        raise RefreshStateConflict("Retry is no longer eligible")
    receipt = snapshot.automatic_authorization
    if receipt is not None and receipt.candidate_id == pending.candidate_id:
        # A fresh manual binding would silently bypass the automatic policy.
        # B2.2 authorizes only one run per candidate, not an additional attempt.
        raise RefreshStateError(
            "Automatic retry requires a separately approved recovery policy"
        )
    if verify_quiescence is None:
        raise RefreshStateError(
            "Previous execution quiescence verification is required"
        )

    from scripts.reconciliation_airflow import inspect_reconciliation

    def verify():
        report = inspect_reconciliation(
            old_execution.dag_id, old_execution.run_id, directory=directory
        )
        if (
            report["dag_state"] != "failed"
            or report["evidence_status"] != "FAILED"
            or report["evidence_format"] != "v2"
            or report["decision"] != "ALREADY_CONSISTENT"
        ):
            raise RefreshStateError("Previous run failure is not durably reconciled")
        record = load_durable_run_evidence(
            old_execution.run_id, dag_id=old_execution.dag_id, directory=directory
        )
        _check_run(record, pending)
        if (
            record.get("status") != "FAILED"
            or not record.get("finished_at")
            or not record.get("failure_stage")
        ):
            raise RefreshStateError("Previous run failure evidence is incomplete")
        # Never reuse a previous run with existing evidence.
        try:
            load_run_evidence(new_run_id, dag_id=DAG_ID, directory=directory)
        except FileNotFoundError:
            pass
        else:
            raise RefreshStateError("Retry run identity already has evidence")
        # An existing DagRun without evidence is also ambiguous. Query the
        # authoritative metadata rather than assuming it never ran.
        try:
            inspect_reconciliation(DAG_ID, new_run_id, directory=directory)
        except LookupError as exc:
            if type(exc) is not LookupError:
                raise
        else:
            raise RefreshStateError("Retry DagRun already exists")
        if verify_quiescence(old_execution) != old_execution:
            raise RefreshStateError("Previous execution quiescence is not verified")

    # Metadata and process checks can be slow; do not hold the state file lock.
    verify()

    def transition(state):
        if state != snapshot:
            raise RefreshStateConflict("Retry ownership changed during reconciliation")
        return replace(pending, execution=new_execution)

    return store._update_pending(expected_revision, transition)
