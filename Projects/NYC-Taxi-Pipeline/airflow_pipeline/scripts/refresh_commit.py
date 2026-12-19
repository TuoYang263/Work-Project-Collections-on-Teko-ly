"""Evidence matching only; production evidence collection is not yet wired."""
from dataclasses import dataclass
from scripts.raw_revision_contract import RawRevisionReference
from scripts.refresh_state import (
    CommittedWatermark, DeliveryIdentity, ExecutionBinding,
    PendingCandidate, RefreshStateError,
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


def validate_commit_evidence(pending: PendingCandidate, evidence: VerifiedDeliveryEvidence):
    if not isinstance(evidence, VerifiedDeliveryEvidence):
        raise RefreshStateError("Verified delivery evidence required")
    if not pending.raw_ready or pending.execution is None or pending.expected_delivery is None:
        raise RefreshStateError("Incomplete pending evidence")
    if (evidence.candidate_id != pending.candidate_id
        or evidence.raw_references != pending.raw_references
        or evidence.execution != pending.execution
        or evidence.delivery != pending.expected_delivery):
        raise RefreshStateError("Delivery evidence mismatch")
    return CommittedWatermark(pending.candidate, pending.raw_references,
                              pending.execution, evidence.delivery)


def matches_committed(committed, evidence):
    return (committed.candidate_id == evidence.candidate_id
            and committed.raw_references == evidence.raw_references
            and committed.execution == evidence.execution
            and committed.delivery == evidence.delivery)
