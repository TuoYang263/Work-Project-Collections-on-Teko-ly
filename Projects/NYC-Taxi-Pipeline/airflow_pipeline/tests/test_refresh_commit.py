"""Synthetic evidence tests; no production delivery is asserted."""
from dataclasses import replace
from unittest.mock import patch
import pytest
from scripts.refresh_commit import VerifiedDeliveryEvidence, validate_commit_evidence
from scripts.refresh_state import DeliveryIdentity, RefreshStateError
from scripts.refresh_state_store import RefreshStateStore, RefreshStateConflict, RefreshStateDurabilityError
from test_refresh_state import candidate, references, pointer


@pytest.fixture
def ready(tmp_path):
    store = RefreshStateStore(tmp_path / "refresh")
    store.initialize()
    value = candidate()
    state = store.begin_candidate(value, expected_revision=0)
    cid = state.pending.candidate_id
    for ref in references(value):
        state = store.record_raw_reference(cid, ref, expected_revision=state.revision)
    state = store.bind_execution(cid, dag_id="dag", run_id="run", expected_revision=state.revision)
    delivery = DeliveryIdentity.from_active_pointer(pointer(state.pending.execution))
    state = store.bind_expected_delivery(cid, delivery, expected_revision=state.revision)
    evidence = VerifiedDeliveryEvidence(cid, state.pending.raw_references, state.pending.execution, delivery)
    return store, state, evidence


def commit(ready, evidence=None, revision=None):
    store, state, original = ready
    return store.commit_verified_delivery(original.candidate_id, original if evidence is None else evidence,
        expected_revision=state.revision if revision is None else revision)


def test_success_and_replay(ready):
    store, state, evidence = ready
    result = commit(ready)
    assert result.pending is None
    assert result.committed.candidate_id == evidence.candidate_id
    assert result.revision == state.revision + 1
    before = store.path.read_bytes()
    assert commit(ready, revision=result.revision) == result
    assert store.path.read_bytes() == before
    assert store.load() == result


@pytest.mark.parametrize("field", ["candidate", "raw", "manifest", "execution", "activation", "plain"])
def test_mismatch(ready, field):
    store, state, e = ready
    if field == "candidate":
        bad = replace(e, candidate_id="wrong")
    elif field in ("raw", "manifest"):
        ref = replace(e.raw_references[0], **{field + "_version_id": "different"})
        bad = replace(e, raw_references=(ref, *e.raw_references[1:]))
    elif field == "execution":
        bad = replace(e, execution=replace(e.execution, run_id="other"))
    elif field == "activation":
        bad = replace(e, delivery=replace(e.delivery, activation_id="9" * 64))
    else:
        bad = e.delivery
    with pytest.raises(RefreshStateError):
        commit(ready, evidence=bad)
    assert store.load() == state


def test_missing_expected_delivery(ready):
    _, state, e = ready
    with pytest.raises(RefreshStateError):
        validate_commit_evidence(replace(state.pending, expected_delivery=None), e)


def test_stale(ready):
    store, state, _ = ready
    with pytest.raises(RefreshStateConflict):
        commit(ready, revision=0)
    assert store.load() == state


def test_replace_failure(ready):
    store, state, _ = ready
    before = store.path.read_bytes()
    with patch("scripts.refresh_state_store.os.replace", side_effect=OSError("injected")):
        with pytest.raises(OSError):
            commit(ready)
    assert store.path.read_bytes() == before
    assert store.load() == state


def test_fsync_failure(ready):
    store, _, _ = ready
    with patch("scripts.refresh_state_store._fsync_directory", side_effect=[None, OSError("injected")]):
        with pytest.raises(RefreshStateDurabilityError):
            commit(ready)
    recovered = store.load()
    assert recovered.pending is None
    assert commit(ready, revision=recovered.revision) == recovered


def test_conflicting_replay(ready):
    store, _, e = ready
    result = commit(ready)
    bad = replace(e, delivery=replace(e.delivery, activation_id="9" * 64))
    with pytest.raises(RefreshStateConflict):
        commit(ready, evidence=bad, revision=result.revision)
    assert store.load() == result
