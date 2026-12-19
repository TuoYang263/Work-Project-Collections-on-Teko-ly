"""Immutable refresh input contract. No I/O or authorization."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from scripts.source_change_detection import (
    ChangeDetectionError,
    ChangePlan,
    VerifiedSource,
    compare_source_metadata,
    resolve_content_verification,
)
from scripts.source_discovery import DiscoveryResult


@dataclass(frozen=True)
class RefreshCandidate:
    logical_months: tuple[str, ...]
    boundary_month: str
    sources: tuple[VerifiedSource, ...]

    def __post_init__(self) -> None:
        if (
            not isinstance(self.logical_months, tuple)
            or not isinstance(self.sources, tuple)
            or not all(isinstance(s, VerifiedSource) for s in self.sources)
        ):
            raise ChangeDetectionError("Invalid candidate inputs")
        # Reuse the existing window and metadata validation.
        compare_source_metadata(
            DiscoveryResult(
                self.logical_months,
                self.boundary_month,
                tuple(s.metadata for s in self.sources),
            ),
            None,
        )

    @property
    def candidate_id(self) -> str:
        # Metadata changes alone must not change the content identity.
        # S3 object versions and downstream release IDs are separate.
        identity = [
            1,
            self.boundary_month,
            list(self.logical_months),
            [[s.metadata.data_month, s.sha256] for s in self.sources],
        ]
        payload = json.dumps(identity, separators=(",", ":")).encode("utf-8")
        return "refresh-" + hashlib.sha256(payload).hexdigest()


def build_refresh_candidate(plan: ChangePlan) -> RefreshCandidate | None:
    """Return a fully identified candidate, or None for a no-change plan."""
    original = compare_source_metadata(
        plan.observed,
        plan.committed,
        force_content_verification=plan.force_content_verification,
    )
    verified = {s.metadata.data_month: s for s in plan.verified_sources}
    if len(verified) != len(plan.verified_sources):
        raise ChangeDetectionError("Duplicate verification evidence")

    # Reconstruct the resolved plan to reject incomplete or modified evidence.
    expected = resolve_content_verification(original, verified)
    if plan != expected:
        raise ChangeDetectionError("Invalid resolved change plan")
    if not expected.requires_refresh:
        return None

    previous = (
        {s.metadata.data_month: s for s in expected.committed.sources}
        if expected.committed is not None
        else {}
    )
    sources = []
    for metadata in expected.observed.sources:
        month = metadata.data_month
        evidence = verified.get(month)
        if evidence is None:
            evidence = previous[month]
        sources.append(VerifiedSource(metadata, evidence.sha256))

    return RefreshCandidate(
        expected.observed.logical_months,
        expected.observed.boundary_month,
        tuple(sources),
    )
