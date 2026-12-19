"""Local refresh execution/delivery bridge; no paid work or remote transport.

All state writers share the RefreshStateStore. All cache writers share the
existing cache publish lock. Package B must preserve equivalent exclusion
when state and cache are on different hosts; a remote pointer alone is not proof.
"""
from pathlib import Path

from scripts import serving_cache_activation as activation
from scripts import serving_cache_store as cache_store
from scripts.raw_revision_contract import RawRevisionReference
from scripts.redshift_publication_coordinator import active_identity
from scripts.refresh_commit import VerifiedDeliveryEvidence
from scripts.refresh_delivery_verifier import observe_cache, verify_certified_active
from scripts.refresh_execution import verify_staged_lineage
from scripts.refresh_recovery import (
    CacheObservation, ObservationStatus, RecoveryAction, decide_recovery,
)
from scripts.refresh_state import DeliveryIdentity, RefreshStateError
from scripts.refresh_state_store import RefreshStateConflict
from scripts.run_evidence import DEFAULT_RUN_EVIDENCE_DIR
from scripts.serving_cache_contract import validate_certified_release


def _cache_root(path):
    root = Path(path)
    if not root.is_dir() or root.is_symlink():
        raise RefreshStateError("Missing or unsafe cache root")
    return root


def register_historical_cache(store, cache_root, *, approved_activation_id, expected_revision):
    """Explicit bootstrap of the existing historical cache, not a watermark.

    The operator must supply the independently approved activation ID. Read all
    actual cache bytes through the existing verifier under the publication lock.
    """
    root = _cache_root(cache_root)
    with cache_store._publish_lock(root, blocking=False):
        observed = observe_cache(root)
        if (
            observed.status is not ObservationStatus.VERIFIED
            or observed.identity.activation_id != approved_activation_id
        ):
            raise RefreshStateError("Historical cache does not match approval")
        cache_store._fsync_directory(root)
        return store.bind_initial_predecessor(
            observed.identity, expected_revision=expected_revision
        )


def prepare_certified_delivery(
    store, cache_root, source_dir, manifest_bytes, publication, reconciliation,
    *, expected_revision, directory=DEFAULT_RUN_EVIDENCE_DIR,
):
    """Validate actual run and certification, then bind expected identity.

    No activation occurs here. Caller must subsequently use the existing
    activate_certified_release with the recorded predecessor's activation ID.
    """
    if type(expected_revision) is not int or expected_revision < 0:
        raise RefreshStateError("Invalid expected revision")
    root = _cache_root(cache_root)
    with cache_store._publish_lock(root, blocking=False):
        state = store.load()
        if state.revision != expected_revision:
            raise RefreshStateConflict("Stale refresh state revision; reload")
        observed = observe_cache(root)
        if decide_recovery(state, observed) not in (
            RecoveryAction.RECONCILE_EXECUTION, RecoveryAction.RETRY_DELIVERY
        ):
            raise RefreshStateError("Cache baseline or execution is not eligible for delivery")
        pending = state.pending
        verify_staged_lineage(pending, manifest_bytes, directory=directory)
        contract = validate_certified_release(
            Path(source_dir), manifest_bytes, publication, reconciliation
        )
        delivery = DeliveryIdentity.from_active_pointer(activation._pointer(contract))
        if observed.identity is not None and publication["previous_active"] != active_identity(
            observed.identity.as_active_pointer()
        ):
            raise RefreshStateError("Certified predecessor differs from current cache")
        return store.bind_expected_delivery(
            pending.candidate_id, delivery, expected_revision=state.revision
        )


def recover_and_commit(
    store, cache_root, *, manifest_bytes=None, publication=None, reconciliation=None,
    directory=DEFAULT_RUN_EVIDENCE_DIR,
):
    """Classify actual cache state and commit only fully proved delivery.

    Returns (action, state). Non-COMMIT decisions have no state side effects.
    Cache activation/rollback is excluded through local watermark CAS. In case
    of a stale revision or lock conflict, caller reloads; no blind retry.
    Missing/invalid evidence raises or returns STOP without advancing state.
    """
    root = _cache_root(cache_root)
    with cache_store._publish_lock(root, blocking=False):
        state = store.load()
        observed = observe_cache(root)
        pending = state.pending
        if (
            pending is not None and pending.expected_delivery is not None
            and observed.status is ObservationStatus.VERIFIED
            and observed.identity == pending.expected_delivery
        ):
            if manifest_bytes is None or publication is None or reconciliation is None:
                return RecoveryAction.STOP, state
            predecessor = state.committed.delivery if state.committed else state.initial_predecessor
            if predecessor is not None and publication.get("previous_active") != active_identity(
                predecessor.as_active_pointer()
            ):
                raise RefreshStateError("Delivery certificate differs from reserved predecessor")
            lineage = verify_staged_lineage(pending, manifest_bytes, directory=directory)
            identity = verify_certified_active(
                root, manifest_bytes, publication, reconciliation
            )
            # Reconstruct the pins from actual run evidence, not from pending.
            evidence = VerifiedDeliveryEvidence(
                lineage["candidate_id"],
                tuple(RawRevisionReference(**ref) for ref in lineage["raw_references"]),
                pending.execution, identity,
            )
            observed = CacheObservation(ObservationStatus.VERIFIED, identity, evidence)
        action = decide_recovery(state, observed)
        if action is not RecoveryAction.COMMIT:
            return action, state
        # A previous activation may have replaced active.json before its fsync
        # failed. Re-sync before acknowledging that active release.
        cache_store._fsync_directory(root)
        return action, store.commit_verified_delivery(
            pending.candidate_id, observed.evidence, expected_revision=state.revision
        )
