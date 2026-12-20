from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import refresh_remote_publisher as publisher
from scripts.refresh_recovery import ObservationStatus
from scripts.refresh_state import RefreshStateError


@pytest.fixture
def setup(tmp_path, monkeypatch):
    expected = SimpleNamespace(activation_id="a" * 64)
    verify = Mock(return_value=expected)
    activate = Mock()
    observe = Mock(
        return_value=SimpleNamespace(status=ObservationStatus.ABSENT, identity=None)
    )
    monkeypatch.setattr(
        publisher.cache_store, "_publish_lock", lambda root: nullcontext()
    )
    monkeypatch.setattr(publisher, "verify_staged_delivery", Mock())
    monkeypatch.setattr(publisher, "verify_certified_active", verify)
    monkeypatch.setattr(publisher, "observe_cache", observe)
    monkeypatch.setattr(publisher.activation, "activate_certified_release", activate)

    def run():
        return publisher.publish_remote(
            tmp_path,
            tmp_path,
            b"manifest",
            {},
            {},
            candidate_id="refresh-" + "b" * 64,
            expected=expected,
            predecessor_id=None,
        )

    return tmp_path, expected, verify, activate, observe, run


def test_publish_retains_reservation(setup):
    root, expected, _, activate, _, run = setup
    assert run() == expected
    assert (
        publisher.read_reservation(root)
        == activate.call_args.kwargs["delivery_reservation"]
    )


def test_failure_retains_reservation(setup):
    root, _, _, activate, _, run = setup
    activate.side_effect = OSError("lost response")
    with pytest.raises(OSError):
        run()
    assert publisher.read_reservation(root) is not None


def test_replay_after_activation(setup):
    _, expected, _, _, observe, run = setup
    run()
    observe.return_value = SimpleNamespace(
        status=ObservationStatus.VERIFIED, identity=expected
    )
    assert run() == expected


def test_wrong_baseline_blocks_activation(setup):
    root, _, _, activate, observe, run = setup
    observe.return_value = SimpleNamespace(
        status=ObservationStatus.INVALID, identity=None
    )
    with pytest.raises(RefreshStateError):
        run()
    activate.assert_not_called()
    assert publisher.read_reservation(root) is None


def test_wrong_readback_retains_reservation(setup):
    root, _, verify, _, _, run = setup
    verify.return_value = None
    with pytest.raises(RefreshStateError):
        run()
    assert publisher.read_reservation(root) is not None
