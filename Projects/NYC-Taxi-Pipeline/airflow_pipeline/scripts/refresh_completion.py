"""B4: scheduler-owned certification, cleanup, certified delivery and recovery."""

from pathlib import Path

from scripts.refresh_execution import DAG_ID, CONF_KEY, load_successful_lineage
from scripts.refresh_state import ExecutionBinding, ExecutionOwner, RefreshStateError
from scripts.refresh_ownership import release_completed_refresh
from scripts.refresh_remote_publisher import deliver_candidate
from scripts.run_evidence import (
    DEFAULT_RUN_EVIDENCE_DIR,
    REDSHIFT_PHASES,
    evidence_write_lock,
    load_durable_run_evidence,
    record_redshift_lifecycle,
)

ROOT = Path(__file__).resolve().parents[1]


def _require(condition, message):
    if not condition:
        raise RefreshStateError(message)


def _owned(store, result, *, allow_released=False):
    candidate_id, run_id = result["candidate_id"], result["run_id"]
    state = store.load()
    entry = state.pending if state.pending is not None else state.committed
    receipt = state.automatic_authorization
    _require(
        (
            state.effective_owner == ExecutionOwner.refresh(candidate_id)
            or (
                allow_released
                and state.effective_owner is None
                and state.pending is None
            )
        )
        and entry is not None
        and entry.candidate_id == candidate_id
        and receipt is not None
        and receipt.candidate_id == candidate_id
        and receipt.run_id == run_id
        and entry.execution == ExecutionBinding(DAG_ID, run_id),
        "B4 request does not match the exact durable owner",
    )
    return state, entry


def _evidence(result, directory):
    record = load_durable_run_evidence(
        result["run_id"], dag_id=DAG_ID, directory=directory
    )
    checkpoints = record.get("redshift_checkpoints", {})
    _require(
        type(checkpoints) is dict
        and set(checkpoints) == set(REDSHIFT_PHASES[: len(checkpoints)])
        and all(type(value) is dict for value in checkpoints.values()),
        "Invalid Redshift checkpoint sequence",
    )
    if checkpoints:
        _require(
            checkpoints["STARTED"]["candidate_id"] == result["candidate_id"],
            "Publication checkpoint belongs to a different candidate",
        )
    return record, checkpoints


def recovery_request(store, discovery, *, directory=DEFAULT_RUN_EVIDENCE_DIR):
    """Route previously owned B3/B4 evidence without another ETL or admission."""
    if discovery["action"] not in {"PENDING_EXISTS", "RECOVERY_REQUIRED"}:
        return None
    state = store.load()
    receipt = state.automatic_authorization
    if receipt is None or receipt.candidate_id != discovery["candidate_id"]:
        return None
    result = {
        "action": "RECOVER_PUBLICATION",
        "candidate_id": receipt.candidate_id,
        "run_id": receipt.run_id,
    }
    entry = state.pending if state.pending is not None else state.committed
    if entry is None or entry.execution is None:
        return None
    _owned(store, result)
    try:
        _, checkpoints = _evidence(result, directory)
    except FileNotFoundError:
        if state.pending is not None and state.pending.expected_delivery is None:
            return None
        raise
    if checkpoints:
        return result
    # If old state predates B3, keep the existing manual recovery boundary.
    return None


def certify_refresh(
    store,
    result,
    *,
    directory=DEFAULT_RUN_EVIDENCE_DIR,
    base_dir=ROOT,
    publication=None,
):
    """Compute at most once. A failed or certified attempt is never relaunched."""
    if result["action"] == "SKIP":
        return {"action": "SKIP"}
    _require(
        result["action"] in {"MONITOR", "RECOVER_PUBLICATION"}, "Invalid B4 request"
    )
    from scripts.refresh_redshift_infrastructure import UnresolvedTerraformProcess
    from scripts.refresh_redshift_publication import run_publication

    if publication is None:
        publication = run_publication
    with evidence_write_lock(
        "redshift-lifecycle:" + result["run_id"], directory=directory, blocking=False
    ):
        state, _ = _owned(store, result)
        _, checkpoints = _evidence(result, directory)
        if checkpoints:
            # Finalization will independently verify durable certificate or
            # attempt safe cleanup of the interrupted publication.
            return {"action": "RECOVERY"}
        _require(
            result["action"] == "MONITOR"
            and state.pending is not None
            and state.pending.expected_delivery is None,
            "No new publication may start during recovery",
        )
        try:
            return publication(
                store,
                result,
                directory=directory,
                base_dir=base_dir,
                cleanup_ready=True,
            )
        except UnresolvedTerraformProcess:
            raise
        except Exception:
            # Ordinary return/unwind is different from a hard host/worker
            # death. Remote SQL quiescence is still checked during cleanup.
            _, checkpoints = _evidence(result, directory)
            if checkpoints:
                record_redshift_lifecycle(
                    result["run_id"],
                    DAG_ID,
                    "publication_closed",
                    {"candidate_id": result["candidate_id"], "outcome": "FAILED"},
                    directory=directory,
                )
            raise


def _certificate(entry, checkpoints, directory, base_dir, lookup):
    _require(
        set(checkpoints) == set(REDSHIFT_PHASES), "No durable complete certificate"
    )
    binding = entry.execution
    child = lookup(binding.run_id)
    _require(
        child is not None
        and child.dag_id == DAG_ID
        and child.run_id == binding.run_id
        and child.conf == {CONF_KEY: entry.candidate_id}
        and child.state == "success",
        "Certified child is not an authoritative successful execution",
    )
    lineage = load_successful_lineage(entry, directory=directory)
    _require(
        lineage["gold_release_id"] == checkpoints["STARTED"]["release_id"],
        "Certified release differs from execution lineage",
    )
    cert = checkpoints["CERTIFIED"]
    return (
        Path(base_dir) / "data/delta/serving_exports" / lineage["gold_release_id"],
        cert["manifest_json"].encode(),
        cert["publication"],
        cert["reconciliation"],
    )


def finish_refresh(
    store,
    result,
    *,
    upstream_ok,
    directory=DEFAULT_RUN_EVIDENCE_DIR,
    base_dir=ROOT,
    transport=None,
    cleanup=None,
    lookup=None,
):
    """ALL_DONE leaf: stop-owned cleanup even on publication failure.

    Cleanup precedes delivery because certification is portable. Failed
    upstream tasks remain failures; the next scheduled run can replay the
    exact certificate/ACK without reprocessing or recreating a warehouse.
    """
    if result is None or result["action"] == "SKIP":
        _require(upstream_ok, "Refresh upstream failed; ownership retained")
        return {"action": "SKIP"}
    _require(
        result["action"] in {"MONITOR", "RECOVER_PUBLICATION"}, "Invalid B4 request"
    )
    if cleanup is None:
        from scripts.refresh_redshift_cleanup import cleanup_stack

        cleanup = cleanup_stack
    if lookup is None:
        from scripts.refresh_runtime import lookup_child

        lookup = lookup_child

    candidate_id = result["candidate_id"]
    with evidence_write_lock(
        "redshift-lifecycle:" + result["run_id"], directory=directory, blocking=False
    ):
        state, entry = _owned(store, result, allow_released=True)
        record, checkpoints = _evidence(result, directory)
        proof = None
        already_released = state.effective_owner is None
        if already_released:
            # Lost final task response after releasing ownership. No cleanup
            # or publish is allowed without the original current owner.
            proof = record.get("redshift_lifecycle", {}).get("cleanup_verified")
        elif "PROVISION_INTENT" in checkpoints:
            proof = cleanup(store, state, record, directory=directory)
        _require(upstream_ok, "Upstream failure; cleanup evaluated; ownership retained")
        _require(
            proof is not None and "CERTIFIED" in checkpoints,
            "Publication not certified; ownership retained",
        )

        # Read the durable cleanup evidence, not just the adapter return.
        def verify_cleanup(committed):
            current, _ = _owned(store, result)
            _require(
                current.committed == committed and current.pending is None,
                "Cleanup release is not the committed owner",
            )
            latest, cp = _evidence(result, directory)
            lifecycle = latest.get("redshift_lifecycle", {})
            _require(
                "CERTIFIED" in cp
                and lifecycle.get("cleanup_intent")
                == lifecycle.get("cleanup_verified")
                == proof
                and proof["candidate_id"] == committed.candidate_id
                and proof["release_id"] == committed.delivery.gold_release_id,
                "No matching durable cleanup proof",
            )
            return candidate_id

        latest, _ = _evidence(result, directory)
        lifecycle = latest.get("redshift_lifecycle", {})
        _require(
            lifecycle.get("cleanup_intent")
            == lifecycle.get("cleanup_verified")
            == proof
            and proof["candidate_id"] == candidate_id
            and proof["release_id"] == checkpoints["STARTED"]["release_id"]
            and store.load() == state,
            "Cleanup not durably verified for the owned candidate",
        )
        if transport is None:
            from scripts.refresh_ssh_transport import SSHTransport

            transport = SSHTransport.from_environment()
        if already_released:
            _require(
                entry.delivery.gold_release_id == proof["release_id"]
                and transport.acknowledge(entry) == entry.delivery
                and store.load() == state,
                "Released completion no longer matches current committed delivery",
            )
            return {
                "action": "COMPLETED",
                "candidate_id": candidate_id,
                "state_revision": state.revision,
            }
        if state.pending is not None:
            source, manifest, publication, reconciliation = _certificate(
                entry, checkpoints, directory, base_dir, lookup
            )
        else:
            # Existing commit is authoritative. Never re-open local artifacts
            # or publish again after a lost ACK.
            source = manifest = publication = reconciliation = None
        deliver_candidate(
            store,
            candidate_id=candidate_id,
            source_dir=source,
            manifest_bytes=manifest,
            publication=publication,
            reconciliation=reconciliation,
            evidence_directory=directory,
            publish=transport.publish,
            acknowledge=transport.acknowledge,
        )
        verified = release_completed_refresh(
            store,
            candidate_id,
            acknowledge=transport.acknowledge,
            verify_cleanup=verify_cleanup,
        )
        return {
            "action": "COMPLETED",
            "candidate_id": candidate_id,
            "state_revision": verified.revision,
        }
