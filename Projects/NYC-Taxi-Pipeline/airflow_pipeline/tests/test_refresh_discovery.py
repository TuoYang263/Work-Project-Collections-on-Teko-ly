from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from scripts import refresh_discovery as discovery
from scripts.refresh_recovery import CacheObservation, ObservationStatus
from scripts.refresh_state import DeliveryIdentity, ExecutionBinding
from test_refresh_state import candidate, pointer
from scripts.refresh_state_store import (
    RefreshStateStore,
    RefreshStateConflict,
)
from scripts.revision_aware_downloader import (
    StagedRevision,
    SourceChangedError,
)
from scripts.source_change_detection import (
    CommittedSource,
    CommittedSourceState,
    VerifiedSource,
)
from scripts.source_discovery import (
    DiscoveryResult,
    SourceMetadata,
)


@pytest.fixture
def observed():
    months = (
        "2025-11",
        "2025-12",
        "2026-01",
        "2026-02",
    )

    sources = tuple(
        SourceMetadata(
            data_month=month,
            url=f"https://example.com/{month}.parquet",
            etag='"test-etag"',
            last_modified="test-date",
            size_bytes=100,
        )
        for month in months
    )

    return DiscoveryResult(
        logical_months=months[1:],
        boundary_month=months[0],
        sources=sources,
    )


@pytest.fixture
def environment(tmp_path, monkeypatch, observed):
    store = RefreshStateStore(tmp_path / "state")
    store.initialize()

    discover = Mock(return_value=observed)

    def stage(session, source, *, directory=None):
        return StagedRevision(
            path=Path("test.parquet"),
            verified_source=VerifiedSource(
                source,
                "a" * 64,
            ),
        )

    download = Mock(side_effect=stage)

    monkeypatch.setattr(discovery, "discover_latest_window", discover)
    monkeypatch.setattr(discovery, "download_revision", download)

    return store, discover, download


def empty_cache():
    return Mock(return_value=CacheObservation(ObservationStatus.ABSENT))


def test_initial_discovery_reserves_candidate(environment):
    store, _, download = environment

    result = discovery.run_discovery(store, Mock(), observe=empty_cache())
    state = store.load()

    assert result.action is (discovery.DiscoveryAction.CANDIDATE_RESERVED)
    assert download.call_count == 4
    assert state.pending.candidate_id == result.candidate_id
    assert state.committed is None
    assert state.pending.execution is None
    assert not state.pending.raw_ready


def test_existing_pending_is_preserved(environment):
    store, discover, download = environment

    first = discovery.run_discovery(store, Mock(), observe=empty_cache())
    before = store.load()

    discover.reset_mock()
    download.reset_mock()

    observe = Mock(side_effect=AssertionError("Pending must be preserved"))
    acknowledge = Mock(side_effect=AssertionError("Pending must be preserved"))
    second = discovery.run_discovery(
        store, Mock(), observe=observe, acknowledge=acknowledge
    )
    observe.assert_not_called()
    acknowledge.assert_not_called()

    assert second.action is (discovery.DiscoveryAction.PENDING_EXISTS)
    assert second.candidate_id == first.candidate_id
    assert store.load() == before

    discover.assert_not_called()
    download.assert_not_called()


def test_download_failure_does_not_reserve(environment):
    store, _, download = environment
    before = store.load()

    download.side_effect = SourceChangedError("Source changed during download")

    with pytest.raises(SourceChangedError):
        discovery.run_discovery(store, Mock(), observe=empty_cache())

    assert store.load() == before


def test_stale_revision_is_rejected(environment):
    store, _, _ = environment

    original = store.begin_candidate

    def stale(candidate, *, expected_revision):
        return original(
            candidate,
            expected_revision=expected_revision + 1,
        )

    store.begin_candidate = stale

    with pytest.raises(RefreshStateConflict):
        discovery.run_discovery(store, Mock(), observe=empty_cache())

    assert store.load().pending is None


@pytest.fixture
def committed_store(observed):
    committed = CommittedSourceState(
        logical_months=observed.logical_months,
        boundary_month=observed.boundary_month,
        sources=tuple(CommittedSource(source, "a" * 64) for source in observed.sources),
    )

    store = Mock()
    state = Mock()
    state.pending = None
    state.effective_owner = None
    state.revision = 10
    state.committed_sources = committed
    state.committed = Mock()
    store.load.return_value = state

    return store


def test_unchanged_metadata_skips_download(environment, committed_store):
    _, _, download = environment

    gate = Mock(side_effect=AssertionError("No-change must not request AWS"))
    result = discovery.run_discovery(
        committed_store,
        Mock(),
        acknowledge=Mock(return_value=committed_store.load().committed.delivery),
        before_new_candidate=gate,
    )

    assert result.action is discovery.DiscoveryAction.NO_CHANGE
    download.assert_not_called()
    gate.assert_not_called()
    committed_store.begin_candidate.assert_not_called()


def test_metadata_change_with_same_content(environment, committed_store, observed):
    _, discover, download = environment

    changed = replace(
        observed.sources[0],
        etag='"new-etag"',
    )

    discover.return_value = replace(
        observed,
        sources=(changed, *observed.sources[1:]),
    )

    result = discovery.run_discovery(
        committed_store,
        Mock(),
        acknowledge=Mock(return_value=committed_store.load().committed.delivery),
    )

    assert result.action is discovery.DiscoveryAction.NO_CHANGE
    assert download.call_count == 1
    committed_store.begin_candidate.assert_not_called()


def test_safety_verification_without_revision(environment, committed_store):
    _, _, download = environment

    result = discovery.run_discovery(
        committed_store,
        Mock(),
        acknowledge=Mock(return_value=committed_store.load().committed.delivery),
        force_content_verification=True,
    )

    assert result.action is discovery.DiscoveryAction.NO_CHANGE
    assert download.call_count == 4
    committed_store.begin_candidate.assert_not_called()


def test_safety_verification_detects_revision(environment, committed_store, observed):
    _, _, download = environment

    def stage(session, source, *, directory=None):
        digest = "b" * 64 if source == observed.sources[0] else "a" * 64

        return StagedRevision(
            Path("test.parquet"),
            VerifiedSource(source, digest),
        )

    download.side_effect = stage

    committed_store.begin_candidate.return_value.revision = 11

    result = discovery.run_discovery(
        committed_store,
        Mock(),
        acknowledge=Mock(return_value=committed_store.load().committed.delivery),
        force_content_verification=True,
    )

    assert result.action is (discovery.DiscoveryAction.CANDIDATE_RESERVED)
    assert download.call_count == 4

    committed_store.begin_candidate.assert_called_once()

    args, kwargs = committed_store.begin_candidate.call_args

    candidate = args[0]

    assert candidate.sources[0].sha256 == "b" * 64
    assert kwargs["expected_revision"] == 10
    assert result.candidate_id == candidate.candidate_id


@pytest.mark.parametrize("mode", ["missing", "lost", "wrong", "changed"])
def test_unresolved_ack_blocks_discovery(environment, committed_store, mode):
    _, discover, download = environment
    state = committed_store.load()
    acknowledge = Mock(return_value=state.committed.delivery)
    if mode == "missing":
        acknowledge = None
    elif mode == "lost":
        acknowledge.side_effect = TimeoutError("ACK lost")
    elif mode == "wrong":
        acknowledge.return_value = object()
    else:
        committed_store.load.side_effect = [state, Mock()]
    with pytest.raises(
        (discovery.RefreshStateError, TimeoutError, RefreshStateConflict)
    ):
        discovery.run_discovery(committed_store, Mock(), acknowledge=acknowledge)
    discover.assert_not_called()
    download.assert_not_called()
    committed_store.begin_candidate.assert_not_called()


def test_ack_retried_before_discovery(environment, committed_store):
    _, discover, download = environment
    committed = committed_store.load().committed
    acknowledge = Mock(side_effect=[TimeoutError("ACK lost"), committed.delivery])
    with pytest.raises(TimeoutError):
        discovery.run_discovery(committed_store, Mock(), acknowledge=acknowledge)
    discover.assert_not_called()
    result = discovery.run_discovery(committed_store, Mock(), acknowledge=acknowledge)
    assert result.action is discovery.DiscoveryAction.NO_CHANGE
    assert acknowledge.call_count == 2
    assert all(call.args == (committed,) for call in acknowledge.call_args_list)
    download.assert_not_called()


@pytest.mark.parametrize(
    "mode", ["missing", "invalid", "unavailable", "foreign", "reserved"]
)
def test_initial_cache_blocks_discovery(environment, mode):
    store, discover, download = environment
    before = store.load()
    identity = DeliveryIdentity.from_active_pointer(
        pointer(ExecutionBinding("dag", "old"))
    )
    observe = {
        "missing": None,
        "invalid": Mock(return_value=CacheObservation(ObservationStatus.INVALID)),
        "unavailable": Mock(
            return_value=CacheObservation(ObservationStatus.UNAVAILABLE)
        ),
        "foreign": Mock(
            return_value=CacheObservation(ObservationStatus.VERIFIED, identity)
        ),
        "reserved": Mock(
            side_effect=discovery.RefreshStateError("Delivery reservation exists")
        ),
    }[mode]
    with pytest.raises(discovery.RefreshStateError):
        discovery.run_discovery(store, Mock(), observe=observe)
    discover.assert_not_called()
    download.assert_not_called()
    assert store.load() == before


def test_adopted_historical_cache_requires_exact_identity(environment):
    store, discover, download = environment
    identity = DeliveryIdentity.from_active_pointer(
        pointer(ExecutionBinding("dag", "old"))
    )
    state = store.bind_initial_predecessor(identity, expected_revision=0)
    wrong = replace(identity, plan_sha256="b" * 64)
    with pytest.raises(discovery.RefreshStateError, match="baseline"):
        discovery.run_discovery(
            store,
            Mock(),
            observe=Mock(
                return_value=CacheObservation(ObservationStatus.VERIFIED, wrong)
            ),
        )
    discover.assert_not_called()
    download.assert_not_called()
    assert store.load() == state

    result = discovery.run_discovery(
        store,
        Mock(),
        observe=Mock(
            return_value=CacheObservation(ObservationStatus.VERIFIED, identity)
        ),
    )
    assert result.action is discovery.DiscoveryAction.CANDIDATE_RESERVED


def test_initial_cache_disappeared_blocks_discovery(environment):
    store, discover, download = environment
    identity = DeliveryIdentity.from_active_pointer(
        pointer(ExecutionBinding("dag", "old"))
    )
    state = store.bind_initial_predecessor(identity, expected_revision=0)
    with pytest.raises(discovery.RefreshStateError, match="baseline"):
        discovery.run_discovery(store, Mock(), observe=empty_cache())
    discover.assert_not_called()
    download.assert_not_called()
    assert store.load() == state


def test_state_changes_during_initial_preflight(environment):
    store, discover, download = environment

    def competing_candidate():
        store.begin_candidate(candidate(), expected_revision=0)
        return CacheObservation(ObservationStatus.ABSENT)

    with pytest.raises(RefreshStateConflict, match="preflight"):
        discovery.run_discovery(store, Mock(), observe=competing_candidate)

    discover.assert_not_called()
    download.assert_not_called()
    assert store.load().pending.candidate_id == candidate().candidate_id


def test_manual_owner_returns_busy_without_discovery_or_ack(environment):
    from scripts.refresh_state import ExecutionBinding

    store, discover, download = environment
    state = store.acquire_manual(ExecutionBinding("dag", "manual"), expected_revision=0)
    acknowledge = Mock(side_effect=AssertionError("Must not contact cache"))
    result = discovery.run_discovery(store, Mock(), acknowledge=acknowledge)
    assert result.action is discovery.DiscoveryAction.OWNER_BUSY
    assert store.load() == state
    acknowledge.assert_not_called()
    discover.assert_not_called()
    download.assert_not_called()


def test_committed_refresh_owner_blocks_new_candidate_after_ack(environment):
    from scripts.refresh_state import DeliveryIdentity
    from scripts.refresh_commit import VerifiedDeliveryEvidence
    from test_refresh_execution import reserve
    from test_refresh_state import pointer

    store, discover, download = environment
    pending = reserve(store).pending
    delivery = DeliveryIdentity.from_active_pointer(pointer(pending.execution))
    bound = store.bind_expected_delivery(
        pending.candidate_id, delivery, expected_revision=store.load().revision
    )
    state = store.commit_verified_delivery(
        pending.candidate_id,
        VerifiedDeliveryEvidence(
            pending.candidate_id, pending.raw_references, pending.execution, delivery
        ),
        expected_revision=bound.revision,
    )
    acknowledge = Mock(return_value=delivery)
    result = discovery.run_discovery(store, Mock(), acknowledge=acknowledge)
    assert result.action is discovery.DiscoveryAction.RECOVERY_REQUIRED
    assert result.candidate_id == pending.candidate_id
    assert store.load() == state
    acknowledge.assert_called_once_with(state.committed)
    discover.assert_not_called()
    download.assert_not_called()


def test_runtime_preflight_failure_does_not_reserve_candidate(environment):
    store, _, _ = environment
    before = store.load()
    gate = Mock(side_effect=RuntimeError("Runtime unavailable"))
    with pytest.raises(RuntimeError, match="Runtime unavailable"):
        discovery.run_discovery(
            store, Mock(), observe=empty_cache(), before_new_candidate=gate
        )
    gate.assert_called_once_with()
    assert store.load() == before
