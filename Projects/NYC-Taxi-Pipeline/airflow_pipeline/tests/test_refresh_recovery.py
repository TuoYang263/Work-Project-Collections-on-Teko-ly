"""Recovery decision tests using synthetic observations, not live VPS proof."""
from dataclasses import replace

import pytest

from scripts.refresh_commit import VerifiedDeliveryEvidence
from scripts.refresh_recovery import (
    CacheObservation, ObservationStatus as Status, RecoveryAction as Action,
    decide_recovery,
)
from scripts.refresh_state import (
    DeliveryIdentity, ExecutionBinding, PendingCandidate, RefreshState,
    RefreshStateError,
)
from test_refresh_state import candidate, references, pointer, committed, B


@pytest.fixture
def scenario():
    old = committed(candidate())
    value = candidate(digest=B)
    execution = ExecutionBinding("dag", "new-run")
    delivery = DeliveryIdentity.from_active_pointer(pointer(execution))
    pending = PendingCandidate(value, references(value), execution, delivery)
    state = RefreshState(10, old, pending)
    evidence = VerifiedDeliveryEvidence(pending.candidate_id, pending.raw_references,
                                        execution, delivery)
    return state, evidence


def test_verified_new_release_commits(scenario):
    state, evidence = scenario
    assert decide_recovery(state, CacheObservation(Status.VERIFIED, evidence.delivery, evidence)) is Action.COMMIT


def test_pointer_without_lineage_stops(scenario):
    state, evidence = scenario
    assert decide_recovery(state, CacheObservation(Status.VERIFIED, evidence.delivery)) is Action.STOP


def test_wrong_lineage_stops(scenario):
    state, evidence = scenario
    bad = replace(evidence, raw_references=evidence.raw_references[:-1])
    assert decide_recovery(state, CacheObservation(Status.VERIFIED, bad.delivery, bad)) is Action.STOP


def test_old_release_retries_delivery(scenario):
    state, _ = scenario
    assert decide_recovery(state, CacheObservation(Status.VERIFIED, state.committed.delivery)) is Action.RETRY_DELIVERY


def test_bound_execution_requires_reconciliation(scenario):
    state, _ = scenario
    state = replace(state, pending=replace(state.pending, expected_delivery=None))
    assert decide_recovery(state, CacheObservation(Status.VERIFIED, state.committed.delivery)) is Action.RECONCILE_EXECUTION


def test_preparation_can_resume(scenario):
    state, _ = scenario
    state = replace(state, pending=PendingCandidate(state.pending.candidate))
    assert decide_recovery(state, CacheObservation(Status.VERIFIED, state.committed.delivery)) is Action.RESUME_PREPARATION


@pytest.mark.parametrize("status,action", [(Status.UNAVAILABLE, Action.WAIT), (Status.INVALID, Action.STOP), (Status.ABSENT, Action.STOP)])
def test_failed_observation(scenario, status, action):
    state, _ = scenario
    assert decide_recovery(state, CacheObservation(status)) is action


def test_unknown_release_stops(scenario):
    state, evidence = scenario
    unknown = replace(evidence.delivery, activation_id="9" * 64)
    assert decide_recovery(state, CacheObservation(Status.VERIFIED, unknown)) is Action.STOP


def test_committed_release_idle(scenario):
    state, _ = scenario
    state = replace(state, pending=None)
    assert decide_recovery(state, CacheObservation(Status.VERIFIED, state.committed.delivery)) is Action.IDLE


def test_initial_absent_idle():
    assert decide_recovery(RefreshState(), CacheObservation(Status.ABSENT)) is Action.IDLE


def test_initial_delivery_retry(scenario):
    state, _ = scenario
    assert decide_recovery(replace(state, committed=None), CacheObservation(Status.ABSENT)) is Action.RETRY_DELIVERY


def test_invalid_observation_rejected(scenario):
    _, evidence = scenario
    with pytest.raises(RefreshStateError):
        CacheObservation(Status.UNAVAILABLE, evidence.delivery)
    with pytest.raises(RefreshStateError):
        CacheObservation(Status.VERIFIED)
    with pytest.raises(RefreshStateError):
        CacheObservation(Status.VERIFIED, replace(evidence.delivery, activation_id="9" * 64), evidence)
