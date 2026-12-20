"""Evidence matching only; production evidence collection is not yet wired."""

from dataclasses import dataclass
from scripts.raw_revision_contract import RawRevisionReference
from scripts.refresh_state import (
    CommittedWatermark,
    DeliveryIdentity,
    ExecutionBinding,
    ExecutionOwner,
    PendingCandidate,
    RefreshStateError,
)


@dataclass(frozen=True)
class VerifiedDeliveryEvidence:
    candidate_id: str
    raw_references: tuple[RawRevisionReference, ...]
    execution: ExecutionBinding
    delivery: DeliveryIdentity

    def __post_init__(self):
        if not isinstance(self.candidate_id, str) or not self.candidate_id:
            raise RefreshStateError("Invalid candidate identity")
        if not isinstance(self.raw_references, tuple) or not all(
            isinstance(ref, RawRevisionReference) for ref in self.raw_references
        ):
            raise RefreshStateError("Invalid raw reference evidence")
        if not isinstance(self.execution, ExecutionBinding):
            raise RefreshStateError("Invalid execution evidence")
        if not isinstance(self.delivery, DeliveryIdentity):
            raise RefreshStateError("Invalid delivery evidence")


def validate_commit_evidence(
    pending: PendingCandidate, evidence: VerifiedDeliveryEvidence
):
    if not isinstance(evidence, VerifiedDeliveryEvidence):
        raise RefreshStateError("Verified delivery evidence required")
    if (
        not pending.raw_ready
        or pending.execution is None
        or pending.expected_delivery is None
    ):
        raise RefreshStateError("Incomplete pending evidence")
    if (
        evidence.candidate_id != pending.candidate_id
        or evidence.raw_references != pending.raw_references
        or evidence.execution != pending.execution
        or evidence.delivery != pending.expected_delivery
    ):
        raise RefreshStateError("Delivery evidence mismatch")
    return CommittedWatermark(
        pending.candidate, pending.raw_references, pending.execution, evidence.delivery
    )


def matches_committed(committed, evidence):
    return (
        committed.candidate_id == evidence.candidate_id
        and committed.raw_references == evidence.raw_references
        and committed.execution == evidence.execution
        and committed.delivery == evidence.delivery
    )


def commit_and_acknowledge_delivery(store, evidence, *, acknowledge):
    """Commit independently verified evidence, then acknowledge the cache host.

    Caller must verify lineage and remote certification under a durable remote
    reservation before invoking this function. The authenticated acknowledgment
    callback must check that same reservation and actual active cache identity.
    A failed acknowledgment leaves the watermark committed; retry with the
    same evidence. Never roll back the watermark after a transport failure.
    """
    if not isinstance(evidence, VerifiedDeliveryEvidence):
        raise RefreshStateError("Verified delivery evidence required")
    state = store.load()
    if state.effective_owner not in (None, ExecutionOwner.refresh(evidence.candidate_id)):
        raise RefreshStateError("A different operation owns shared resources")
    if state.committed is None or not matches_committed(state.committed, evidence):
        store.commit_verified_delivery(
            evidence.candidate_id, evidence, expected_revision=state.revision
        )
    # load() also re-establishes directory durability after ambiguous writes.
    state = store.load()
    if state.committed is None or not matches_committed(state.committed, evidence):
        raise RefreshStateError("Committed delivery changed before acknowledgment")
    if state.effective_owner not in (None, ExecutionOwner.refresh(evidence.candidate_id)):
        raise RefreshStateError("A different operation owns shared resources")
    if acknowledge(state.committed) != evidence.delivery:
        raise RefreshStateError("Cache acknowledgment identity mismatch")
    if store.load() != state:
        raise RefreshStateError("State changed during acknowledgment; reconcile")
    return state
