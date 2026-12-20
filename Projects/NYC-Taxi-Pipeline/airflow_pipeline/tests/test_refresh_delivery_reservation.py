import pytest
from scripts import refresh_delivery_reservation as reservation
from scripts.refresh_state import RefreshStateError


def identity(char="a"):
    return reservation.DeliveryReservation("refresh-" + char * 64, char * 64, None)


def test_durable_replay(tmp_path):
    expected = identity()
    assert reservation.read_reservation(tmp_path) is None
    assert reservation.reserve_locked(tmp_path, expected) == expected
    assert reservation.read_reservation(tmp_path) == expected
    assert reservation.reserve_locked(tmp_path, expected) == expected


def test_conflicting_reservation(tmp_path):
    reservation.reserve_locked(tmp_path, identity())
    with pytest.raises(RefreshStateError):
        reservation.reserve_locked(tmp_path, identity("b"))
    assert reservation.read_reservation(tmp_path) == identity()


def test_corrupt_reservation_fails_closed(tmp_path):
    (tmp_path / reservation.NAME).write_text("invalid")
    with pytest.raises(RefreshStateError):
        reservation.reserve_locked(tmp_path, identity())


def test_symlink_rejected(tmp_path):
    (tmp_path / reservation.NAME).symlink_to(tmp_path / "missing")
    with pytest.raises(RefreshStateError):
        reservation.reserve_locked(tmp_path, identity())


def test_commit_acknowledgment_order():
    from unittest.mock import Mock
    from types import SimpleNamespace
    from scripts.refresh_state import ExecutionOwner
    from scripts.refresh_commit import (
        VerifiedDeliveryEvidence,
        commit_and_acknowledge_delivery,
    )

    evidence = Mock(
        spec=VerifiedDeliveryEvidence,
        candidate_id="refresh-" + "a" * 64,
        raw_references=(),
        execution=Mock(),
        delivery=Mock(),
    )
    committed = SimpleNamespace(
        candidate_id=evidence.candidate_id,
        raw_references=evidence.raw_references,
        execution=evidence.execution,
        delivery=evidence.delivery,
    )
    before = SimpleNamespace(committed=None, revision=1, effective_owner=ExecutionOwner.refresh(evidence.candidate_id))
    after = SimpleNamespace(committed=committed, revision=2, effective_owner=ExecutionOwner.refresh(evidence.candidate_id))
    store = Mock()
    store.load.side_effect = [before, after, after]

    def acknowledge(value):
        store.commit_verified_delivery.assert_called_once_with(
            evidence.candidate_id, evidence, expected_revision=1
        )
        assert store.load.call_count == 2
        assert value is committed
        return evidence.delivery

    assert (
        commit_and_acknowledge_delivery(store, evidence, acknowledge=acknowledge)
        is after
    )


@pytest.mark.parametrize("failure", ["commit", "acknowledge", "wrong_identity"])
def test_commit_acknowledgment_failure(failure):
    from unittest.mock import Mock
    from types import SimpleNamespace
    from scripts.refresh_state import ExecutionOwner
    from scripts.refresh_commit import (
        VerifiedDeliveryEvidence,
        commit_and_acknowledge_delivery,
    )

    evidence = Mock(
        spec=VerifiedDeliveryEvidence,
        candidate_id="refresh-" + "a" * 64,
        raw_references=(),
        execution=Mock(),
        delivery=Mock(),
    )
    committed = SimpleNamespace(
        candidate_id=evidence.candidate_id,
        raw_references=evidence.raw_references,
        execution=evidence.execution,
        delivery=evidence.delivery,
    )
    store = Mock()
    store.load.side_effect = [
        SimpleNamespace(committed=None, revision=1, effective_owner=ExecutionOwner.refresh(evidence.candidate_id)),
        SimpleNamespace(committed=committed, revision=2, effective_owner=ExecutionOwner.refresh(evidence.candidate_id)),
    ]
    ack = Mock(return_value=evidence.delivery)
    if failure == "commit":
        store.commit_verified_delivery.side_effect = OSError("commit failed")
    elif failure == "acknowledge":
        ack.side_effect = OSError("response lost")
    else:
        ack.return_value = None
    with pytest.raises(RefreshStateError if failure == "wrong_identity" else OSError):
        commit_and_acknowledge_delivery(store, evidence, acknowledge=ack)
    if failure == "commit":
        ack.assert_not_called()
    else:
        store.commit_verified_delivery.assert_called_once()
        ack.assert_called_once_with(committed)


def test_commit_acknowledgment_replay():
    from unittest.mock import Mock
    from types import SimpleNamespace
    from scripts.refresh_state import ExecutionOwner
    from scripts.refresh_commit import (
        VerifiedDeliveryEvidence,
        commit_and_acknowledge_delivery,
    )

    evidence = Mock(
        spec=VerifiedDeliveryEvidence,
        candidate_id="refresh-" + "a" * 64,
        raw_references=(),
        execution=Mock(),
        delivery=Mock(),
    )
    committed = SimpleNamespace(
        candidate_id=evidence.candidate_id,
        raw_references=evidence.raw_references,
        execution=evidence.execution,
        delivery=evidence.delivery,
    )
    state = SimpleNamespace(committed=committed, revision=2, effective_owner=ExecutionOwner.refresh(evidence.candidate_id))
    store = Mock()
    store.load.return_value = state
    ack = Mock(return_value=evidence.delivery)
    assert commit_and_acknowledge_delivery(store, evidence, acknowledge=ack) is state
    store.commit_verified_delivery.assert_not_called()
    ack.assert_called_once_with(committed)


@pytest.mark.parametrize("scenario", ["success", "wrong_active", "conflict"])
def test_release_committed_reservation(tmp_path, monkeypatch, scenario):
    from unittest.mock import Mock
    from types import SimpleNamespace
    from scripts import refresh_delivery_verifier
    from scripts.refresh_state import CommittedWatermark
    from scripts.refresh_recovery import ObservationStatus

    expected = identity()
    actual = identity("b") if scenario == "conflict" else expected
    with reservation.cache_store._publish_lock(tmp_path):
        reservation.reserve_locked(tmp_path, actual)
    committed = Mock(spec=CommittedWatermark)
    committed.candidate_id = expected.candidate_id
    committed.delivery = SimpleNamespace(activation_id=expected.activation_id)
    observed = SimpleNamespace(
        status=ObservationStatus.VERIFIED,
        identity=None if scenario == "wrong_active" else committed.delivery,
    )
    monkeypatch.setattr(
        refresh_delivery_verifier, "observe_cache", lambda root: observed
    )
    if scenario == "success":
        assert (
            reservation.release_committed_reservation(tmp_path, expected, committed)
            == committed.delivery
        )
        assert reservation.read_reservation(tmp_path) is None
        assert (
            reservation.release_committed_reservation(tmp_path, expected, committed)
            == committed.delivery
        )
    else:
        with pytest.raises(RefreshStateError):
            reservation.release_committed_reservation(tmp_path, expected, committed)
        assert reservation.read_reservation(tmp_path) == actual
