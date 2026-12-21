"""Coordinate source discovery without authorizing paid execution."""

from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import requests

from scripts.refresh_candidate import build_refresh_candidate
from scripts.refresh_recovery import RecoveryAction, decide_recovery
from scripts.refresh_state import RefreshStateError
from scripts.refresh_state_store import RefreshStateStore, RefreshStateConflict
from scripts.revision_aware_downloader import download_revision
from scripts.source_change_detection import (
    ChangeStatus,
    compare_source_metadata,
    resolve_content_verification,
)
from scripts.source_discovery import discover_latest_window


class DiscoveryAction(str, Enum):
    NO_CHANGE = "NO_CHANGE"
    OWNER_BUSY = "OWNER_BUSY"
    RECOVERY_REQUIRED = "RECOVERY_REQUIRED"
    PENDING_EXISTS = "PENDING_EXISTS"
    CANDIDATE_RESERVED = "CANDIDATE_RESERVED"


@dataclass(frozen=True)
class DiscoveryOutcome:
    action: DiscoveryAction
    candidate_id: str | None
    state_revision: int


def run_discovery(
    store: RefreshStateStore,
    session: requests.Session,
    *,
    force_content_verification: bool = False,
    staging_directory: Path | None = None,
    acknowledge=None,
    observe=None,
    before_new_candidate=None,
) -> DiscoveryOutcome:
    """Verify the idle delivery baseline before reserving a new candidate.

    PENDING_EXISTS is a recovery checkpoint, not permission to execute it.
    NO_CHANGE is a data decision, not proof of infrastructure cleanup.
    """

    state = store.load()

    owner = state.effective_owner
    if owner is not None and owner.kind == "MANUAL":
        return DiscoveryOutcome(DiscoveryAction.OWNER_BUSY, None, state.revision)

    # Never overwrite an unfinished refresh.
    if state.pending is not None:
        return DiscoveryOutcome(
            DiscoveryAction.PENDING_EXISTS,
            state.pending.candidate_id,
            state.revision,
        )

    # A durable commit is not proof that the remote reservation was released.
    # Retry the exact committed acknowledgment before admitting new work.
    if state.committed is not None:
        if acknowledge is None:
            raise RefreshStateError(
                "Committed delivery requires acknowledgment reconciliation"
            )
        if acknowledge(state.committed) != state.committed.delivery:
            raise RefreshStateError("Cache acknowledgment identity mismatch")
    else:
        # First refresh: only an empty cache or the explicitly adopted
        # historical predecessor is acceptable. SSH observe refuses reservations.
        if observe is None:
            raise RefreshStateError("Initial cache requires baseline verification")
        if decide_recovery(state, observe()) is not RecoveryAction.IDLE:
            raise RefreshStateError("Cache baseline is not verified; reconcile first")

    # Preserve the snapshot used for the remote check through the candidate CAS.
    if store.load() != state:
        raise RefreshStateConflict(
            "Refresh state changed during recovery preflight; reload"
        )

    if owner is not None:
        # A committed refresh still owns the data plane until its resource
        # cleanup is independently verified. ACK alone cannot unlock it.
        return DiscoveryOutcome(
            DiscoveryAction.RECOVERY_REQUIRED, owner.candidate_id, state.revision
        )

    observed = discover_latest_window(session)

    plan = compare_source_metadata(
        observed,
        state.committed_sources,
        force_content_verification=force_content_verification,
    )

    required_months = {
        change.data_month
        for change in plan.changes
        if change.status
        in {
            ChangeStatus.NEW_SOURCE,
            ChangeStatus.VERIFY_CONTENT,
        }
    }

    verified_sources = {}

    for source in observed.sources:
        if source.data_month not in required_months:
            continue

        staged = download_revision(
            session,
            source,
            directory=staging_directory,
        )

        verified_sources[source.data_month] = staged.verified_source

    resolved = resolve_content_verification(
        plan,
        verified_sources,
    )

    candidate = build_refresh_candidate(resolved)

    if candidate is None:
        latest = store.load()

        if latest.pending is not None:
            return DiscoveryOutcome(
                DiscoveryAction.PENDING_EXISTS,
                latest.pending.candidate_id,
                latest.revision,
            )

        if latest.revision != state.revision:
            raise RefreshStateConflict("Refresh state changed during discovery; reload")

        return DiscoveryOutcome(
            DiscoveryAction.NO_CHANGE,
            None,
            latest.revision,
        )

    if before_new_candidate is not None:
        before_new_candidate()

    updated = store.begin_candidate(
        candidate,
        expected_revision=state.revision,
    )

    return DiscoveryOutcome(
        DiscoveryAction.CANDIDATE_RESERVED,
        candidate.candidate_id,
        updated.revision,
    )
