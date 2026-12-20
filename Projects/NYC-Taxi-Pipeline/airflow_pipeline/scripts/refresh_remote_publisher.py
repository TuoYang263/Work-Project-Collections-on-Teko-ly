"""Cache-host publication. Reservation survives failures and is not released here."""

from pathlib import Path

from scripts import serving_cache_activation as activation
from scripts import serving_cache_store as cache_store
from scripts.refresh_delivery_reservation import (
    DeliveryReservation,
    read_reservation,
    reserve_locked,
)
from scripts.refresh_delivery_staging import verify_staged_delivery
from scripts.refresh_delivery_verifier import observe_cache, verify_certified_active
from scripts.refresh_recovery import ObservationStatus
from scripts.refresh_state import RefreshStateError


def publish_remote(
    cache_root,
    source_dir,
    manifest_bytes,
    publication,
    reconciliation,
    *,
    candidate_id,
    expected,
    predecessor_id,
):
    from scripts.refresh_state import DeliveryIdentity

    # Preserve the older activation-ID call shape for trusted local callers.
    # The controlled producer uses a complete DeliveryIdentity instead.
    pinned_predecessor = (
        predecessor_id if isinstance(predecessor_id, DeliveryIdentity) else None
    )
    if pinned_predecessor is not None:
        predecessor_id = pinned_predecessor.activation_id
    root = Path(cache_root)
    if not root.is_dir() or root.is_symlink():
        raise RefreshStateError("Missing or unsafe cache root")
    verify_staged_delivery(
        source_dir, manifest_bytes, publication, reconciliation, expected=expected
    )
    reservation = DeliveryReservation(
        candidate_id, expected.activation_id, predecessor_id
    )
    with cache_store._publish_lock(root):
        current = read_reservation(root)
        observed = observe_cache(root)
        baseline = (
            observed.status is ObservationStatus.ABSENT
            if predecessor_id is None
            else observed.status is ObservationStatus.VERIFIED
            and observed.identity.activation_id == predecessor_id
        )
        replay = (
            current == reservation
            and observed.status is ObservationStatus.VERIFIED
            and observed.identity == expected
        )
        if baseline and pinned_predecessor is not None:
            baseline = observed.identity == pinned_predecessor
        if not (baseline or replay):
            raise RefreshStateError("Unexpected active cache identity")
        reserve_locked(root, reservation)
    # Activation obtains its own publish lock and checks the reservation again.
    activation.activate_certified_release(
        root,
        source_dir,
        manifest_bytes,
        publication,
        reconciliation,
        expected_active=predecessor_id,
        delivery_reservation=reservation,
        cache_predecessor=pinned_predecessor,
    )
    with cache_store._publish_lock(root):
        if read_reservation(root) != reservation:
            raise RefreshStateError("Delivery reservation changed")
        actual = verify_certified_active(
            root, manifest_bytes, publication, reconciliation
        )
        if actual != expected:
            raise RefreshStateError("Activated delivery identity mismatch")
        cache_store._fsync_directory(root)
        return actual


def publish_remote_bound(
    cache_root,
    source_dir,
    manifest_bytes,
    publication,
    reconciliation,
    *,
    candidate_id,
    expected,
    predecessor,
):
    """Controlled transport entry point requiring the complete predecessor."""
    from scripts.refresh_state import DeliveryIdentity

    if predecessor is not None and not isinstance(predecessor, DeliveryIdentity):
        raise RefreshStateError("Invalid predecessor identity")
    return publish_remote(
        cache_root,
        source_dir,
        manifest_bytes,
        publication,
        reconciliation,
        candidate_id=candidate_id,
        expected=expected,
        predecessor_id=predecessor,
    )


def acknowledge_remote(cache_root, committed):
    """Trusted cache-host acknowledgment; retry is safe after a lost response."""
    from scripts.refresh_delivery_reservation import release_committed_reservation
    from scripts.refresh_state import CommittedWatermark

    if not isinstance(committed, CommittedWatermark):
        raise RefreshStateError("Committed watermark required")
    root = Path(cache_root)
    if not root.is_dir() or root.is_symlink():
        raise RefreshStateError("Missing or unsafe cache root")
    with cache_store._publish_lock(root):
        reservation = read_reservation(root)
    if reservation is None:
        # A previous acknowledgment may have removed it. The release function
        # still verifies the actual active identity under the publish lock.
        reservation = DeliveryReservation(
            committed.candidate_id, committed.delivery.activation_id, None
        )
    return release_committed_reservation(root, reservation, committed)


def deliver_candidate(
    store,
    *,
    candidate_id,
    source_dir,
    manifest_bytes,
    publication,
    reconciliation,
    evidence_directory,
    publish,
    acknowledge,
):
    """Producer-side boundary: verify lineage, publish, commit, acknowledge.

    publish must call publish_remote_bound on the trusted cache host and
    return its verified identity with the reservation held. acknowledge must
    call acknowledge_remote on that same host. Adapters are responsible for
    authentication and staging isolation; no SSH or paid execution occurs here.
    """
    from scripts.refresh_commit import (
        VerifiedDeliveryEvidence,
        commit_and_acknowledge_delivery,
    )
    from scripts.refresh_execution import verify_staged_lineage
    from scripts.refresh_state import DeliveryIdentity
    from scripts.serving_cache_contract import validate_certified_release

    state = store.load()
    committed = state.committed
    if committed is not None and committed.candidate_id == candidate_id:
        # Do not publish again after a durable commit. Staging and execution
        # artifacts are unnecessary for acknowledgment of this exact commit.
        evidence = VerifiedDeliveryEvidence(
            committed.candidate_id,
            committed.raw_references,
            committed.execution,
            committed.delivery,
        )
        return commit_and_acknowledge_delivery(store, evidence, acknowledge=acknowledge)

    pending = state.pending
    if (
        pending is None
        or pending.candidate_id != candidate_id
        or not pending.raw_ready
        or pending.execution is None
    ):
        raise RefreshStateError("No matching complete pending execution")
    verify_staged_lineage(pending, manifest_bytes, directory=evidence_directory)
    contract = validate_certified_release(
        Path(source_dir), manifest_bytes, publication, reconciliation
    )
    expected = DeliveryIdentity.from_active_pointer(activation._pointer(contract))
    state = store.bind_expected_delivery(
        candidate_id, expected, expected_revision=state.revision
    )
    pending = state.pending
    predecessor = (
        state.committed.delivery if state.committed else state.initial_predecessor
    )
    actual = publish(
        source_dir,
        manifest_bytes,
        publication,
        reconciliation,
        candidate_id=candidate_id,
        expected=expected,
        predecessor=predecessor,
    )
    if not isinstance(actual, DeliveryIdentity) or actual != expected:
        raise RefreshStateError("Remote delivery readback mismatch")
    evidence = VerifiedDeliveryEvidence(
        pending.candidate_id, pending.raw_references, pending.execution, actual
    )
    return commit_and_acknowledge_delivery(store, evidence, acknowledge=acknowledge)
