"""Pure recovery decisions. Observations must come from a trusted adapter.

No execution, activation, network calls or watermark mutation here.
"""
from dataclasses import dataclass
from enum import Enum

from scripts.refresh_commit import (
    VerifiedDeliveryEvidence, matches_committed, validate_commit_evidence,
)
from scripts.refresh_state import DeliveryIdentity, RefreshState, RefreshStateError


class RecoveryAction(str, Enum):
    WAIT = "WAIT"
    STOP = "STOP"
    IDLE = "IDLE"
    RECONCILE_COMPLETION = "RECONCILE_COMPLETION"
    RESUME_PREPARATION = "RESUME_PREPARATION"
    RECONCILE_EXECUTION = "RECONCILE_EXECUTION"
    RETRY_DELIVERY = "RETRY_DELIVERY"
    COMMIT = "COMMIT"


class ObservationStatus(str, Enum):
    UNAVAILABLE = "UNAVAILABLE"
    ABSENT = "ABSENT"
    VERIFIED = "VERIFIED"
    INVALID = "INVALID"


@dataclass(frozen=True)
class CacheObservation:
    status: ObservationStatus
    identity: DeliveryIdentity | None = None
    evidence: VerifiedDeliveryEvidence | None = None

    def __post_init__(self):
        if not isinstance(self.status, ObservationStatus):
            raise RefreshStateError("Invalid observation status")
        if self.status is ObservationStatus.VERIFIED:
            if not isinstance(self.identity, DeliveryIdentity):
                raise RefreshStateError("Verified cache identity required")
        elif self.identity is not None or self.evidence is not None:
            raise RefreshStateError("Unexpected identity for observation status")
        if self.evidence is not None and (
            not isinstance(self.evidence, VerifiedDeliveryEvidence)
            or self.evidence.delivery != self.identity
        ):
            raise RefreshStateError("Observation evidence mismatch")


def decide_recovery(state: RefreshState, observed: CacheObservation) -> RecoveryAction:
    """Classify a snapshot; callers must revalidate before side effects."""
    if not isinstance(state, RefreshState) or not isinstance(observed, CacheObservation):
        raise RefreshStateError("Invalid recovery input")
    if observed.status is ObservationStatus.UNAVAILABLE:
        return RecoveryAction.WAIT
    if observed.status is ObservationStatus.INVALID:
        return RecoveryAction.STOP

    pending = state.pending
    committed = state.committed
    if pending is not None and pending.expected_delivery is not None:
        if observed.identity == pending.expected_delivery:
            if observed.evidence is None:
                return RecoveryAction.STOP
            try:
                validate_commit_evidence(pending, observed.evidence)
            except RefreshStateError:
                return RecoveryAction.STOP
            return RecoveryAction.COMMIT

    # Before the first commit, a historical cache is accepted only if its
    # exact identity was explicitly recorded. It supplies no source watermark.
    predecessor = committed.delivery if committed else state.initial_predecessor
    baseline = (
        observed.status is ObservationStatus.ABSENT if predecessor is None
        else observed.status is ObservationStatus.VERIFIED
        and observed.identity == predecessor
    )
    if not baseline:
        return RecoveryAction.STOP
    if observed.evidence is not None and (
        committed is None or not matches_committed(committed, observed.evidence)
    ):
        return RecoveryAction.STOP
    if pending is None:
        if state.effective_owner is not None:
            return RecoveryAction.RECONCILE_COMPLETION
        return RecoveryAction.IDLE
    if pending.expected_delivery is not None:
        return RecoveryAction.RETRY_DELIVERY
    if pending.execution is not None:
        # A bound run may already have completed. Never blindly rerun it.
        return RecoveryAction.RECONCILE_EXECUTION
    return RecoveryAction.RESUME_PREPARATION
