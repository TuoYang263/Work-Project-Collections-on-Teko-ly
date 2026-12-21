from dataclasses import replace
from unittest.mock import Mock

import pytest

from scripts import refresh_raw_preparation as preparation
from scripts.raw_revision_contract import build_revision_key
from scripts.refresh_candidate import RefreshCandidate
from scripts.refresh_state import RefreshStateError
from scripts.refresh_state_store import RefreshStateStore
from scripts.source_change_detection import VerifiedSource
from scripts.source_discovery import SourceMetadata
from scripts.revision_aware_downloader import StagedRevision


@pytest.fixture
def environment(tmp_path, monkeypatch):
    months = (
        "2025-11",
        "2025-12",
        "2026-01",
        "2026-02",
    )

    sources = tuple(
        VerifiedSource(
            SourceMetadata(
                data_month=month,
                url=f"https://example.com/{month}.parquet",
                etag='"test-etag"',
                last_modified="test-date",
                size_bytes=100,
            ),
            "a" * 64,
        )
        for month in months
    )

    candidate = RefreshCandidate(
        logical_months=months[1:],
        boundary_month=months[0],
        sources=sources,
    )

    store = RefreshStateStore(tmp_path / "state")
    state = store.initialize()

    store.begin_candidate(
        candidate,
        expected_revision=state.revision,
    )

    approval = preparation.PreparationApproval(
        candidate_id=candidate.candidate_id,
        bucket="test-bucket",
        run_id="manual__refresh_test",
    )

    directory = tmp_path / "staging"

    def download(session, metadata, *, directory=None):
        source = next(s for s in sources if s.metadata == metadata)

        path = (
            directory / "revisions" / metadata.data_month / f"{source.sha256}.parquet"
        )

        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"mock parquet")

        return StagedRevision(path, source)

    def ingest(client, bucket, staged):
        source = staged.verified_source
        month = source.metadata.data_month

        key = build_revision_key(
            month,
            source.sha256,
        )

        return {
            "data_month": month,
            "bucket": bucket,
            "sha256": source.sha256,
            "raw_key": key,
            "raw_version_id": f"raw-{month}",
            "manifest_key": f"{key}.manifest.json",
            "manifest_version_id": f"manifest-{month}",
        }

    downloader = Mock(side_effect=download)
    ingestion = Mock(side_effect=ingest)

    monkeypatch.setattr(
        preparation,
        "download_revision",
        downloader,
    )

    monkeypatch.setattr(
        preparation,
        "ingest_revision",
        ingestion,
    )

    def run(selected_approval=approval):
        return preparation.prepare_raw_revisions(
            store,
            Mock(),
            Mock(),
            approval=selected_approval,
            staging_directory=directory,
        )

    return store, approval, downloader, ingestion, run


def test_prepares_all_raw_references(environment):
    store, approval, downloader, ingestion, run = environment

    state = run()

    assert state.pending.raw_ready
    assert len(state.pending.raw_references) == 4
    assert state.pending.execution.run_id == approval.run_id
    assert state.pending.execution.dag_id == preparation.DAG_ID

    assert state.pending.expected_delivery is None
    assert state.committed is None
    assert downloader.call_count == 4
    assert ingestion.call_count == 4
    assert store.load() == state


def test_missing_approval_is_rejected(environment):
    store, _, downloader, ingestion, run = environment

    before = store.load()

    with pytest.raises(RefreshStateError):
        run(None)

    assert store.load() == before
    downloader.assert_not_called()
    ingestion.assert_not_called()


def test_wrong_candidate_is_rejected(environment):
    store, approval, downloader, ingestion, run = environment

    before = store.load()

    wrong = replace(
        approval,
        candidate_id="refresh-" + "b" * 64,
    )

    with pytest.raises(
        RefreshStateError,
        match="Approval candidate mismatch",
    ):
        run(wrong)

    assert store.load() == before
    downloader.assert_not_called()
    ingestion.assert_not_called()


def test_completed_preparation_is_idempotent(environment):
    store, _, downloader, ingestion, run = environment

    first = run()

    downloader.reset_mock()
    ingestion.reset_mock()

    second = run()

    assert first == second
    assert store.load() == first

    downloader.assert_not_called()
    ingestion.assert_not_called()


def test_different_run_id_is_rejected(environment):
    store, approval, downloader, ingestion, run = environment

    before = run()

    downloader.reset_mock()
    ingestion.reset_mock()

    wrong = replace(
        approval,
        run_id="manual__different_run",
    )

    with pytest.raises(
        RefreshStateError,
        match="Execution identity mismatch",
    ):
        run(wrong)

    assert store.load() == before
    downloader.assert_not_called()
    ingestion.assert_not_called()


def test_partial_failure_preserves_raw_pins(environment):
    store, _, downloader, ingestion, run = environment

    original = ingestion.side_effect
    calls = 0

    def fail_third(*args, **kwargs):
        nonlocal calls
        calls += 1

        if calls == 3:
            raise RuntimeError("Simulated S3 failure")

        return original(*args, **kwargs)

    ingestion.side_effect = fail_third

    with pytest.raises(
        RuntimeError,
        match="Simulated S3 failure",
    ):
        run()

    partial = store.load()

    assert len(partial.pending.raw_references) == 2
    assert not partial.pending.raw_ready
    assert partial.pending.execution is None
    assert partial.committed is None

    ingestion.side_effect = original
    ingestion.reset_mock()
    downloader.reset_mock()

    recovered = run()

    assert recovered.pending.raw_ready
    assert recovered.pending.execution is not None

    assert recovered.pending.raw_references[:2] == partial.pending.raw_references

    # Only the two remaining revisions are ingested.
    assert ingestion.call_count == 2

    # The third file was already staged before failure.
    assert downloader.call_count == 1


def test_wrong_bucket_after_preparation(environment):
    store, approval, downloader, ingestion, run = environment

    before = run()

    downloader.reset_mock()
    ingestion.reset_mock()

    wrong = replace(
        approval,
        bucket="another-bucket",
    )

    with pytest.raises(
        RefreshStateError,
        match="Pinned bucket mismatch",
    ):
        run(wrong)

    assert store.load() == before
    downloader.assert_not_called()
    ingestion.assert_not_called()


def test_wrong_ingestion_identity_is_rejected(environment):
    store, _, _, ingestion, run = environment

    original = ingestion.side_effect

    def wrong_identity(*args, **kwargs):
        result = original(*args, **kwargs)
        result["bucket"] = "unexpected-bucket"
        return result

    ingestion.side_effect = wrong_identity

    before = store.load()

    with pytest.raises(
        RefreshStateError,
        match="Ingestion identity differs",
    ):
        run()

    assert store.load() == before


def test_concurrent_preparation_is_rejected(environment):
    store, _, downloader, ingestion, run = environment

    before = store.load()

    with preparation.preparation_lock(store):
        with pytest.raises(
            preparation.RefreshStateConflict,
            match="Raw preparation is already running",
        ):
            run()

    assert store.load() == before
    downloader.assert_not_called()
    ingestion.assert_not_called()


def test_preparation_lock_released_after_failure(environment):
    store, _, _, _, run = environment

    with pytest.raises(RuntimeError):
        with preparation.preparation_lock(store):
            raise RuntimeError("Simulated failure")

    state = run()

    assert state.pending.raw_ready
    assert state.pending.execution is not None

    assert (store.directory / ".refresh_preparation.lock").is_file()


def test_preparation_rejects_missing_ownership(environment, monkeypatch):
    store, approval, downloader, ingestion, run = environment
    state = store.load()
    # Simulate an inconsistent ownership observation at the admission boundary.
    monkeypatch.setattr(type(state), "effective_owner", property(lambda self: None))
    with pytest.raises(
        preparation.RefreshStateConflict, match="does not own shared resources"
    ):
        run()
    downloader.assert_not_called()
    ingestion.assert_not_called()
    assert store.load().revision == state.revision
