"""Pure source comparison; no I/O or execution authorization."""
from __future__ import annotations

import re
from dataclasses import dataclass, replace
from enum import Enum
from datetime import date

from scripts.source_discovery import (
    DiscoveryResult, SourceMetadata, SourceDiscoveryError, select_window,
)


class ChangeDetectionError(ValueError):
    """Invalid or inconsistent source state."""


class ChangeStatus(str, Enum):
    NEW_SOURCE = "NEW_SOURCE"
    NEW_SOURCE_VERIFIED = "NEW_SOURCE_VERIFIED"
    VERIFY_CONTENT = "VERIFY_CONTENT"
    UNCHANGED_METADATA = "UNCHANGED_METADATA"
    CONTENT_UNCHANGED = "CONTENT_UNCHANGED"
    SOURCE_REVISED = "SOURCE_REVISED"


def validate_sha256(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", value):
        raise ChangeDetectionError("Invalid SHA-256 digest")
    return value.lower()


@dataclass(frozen=True)
class VerifiedSource:
    metadata: SourceMetadata
    sha256: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "sha256", validate_sha256(self.sha256))


@dataclass(frozen=True)
class CommittedSource(VerifiedSource):
    """Source identity belonging to a successfully delivered release."""


@dataclass(frozen=True)
class CommittedSourceState:
    logical_months: tuple[str, ...]
    boundary_month: str
    sources: tuple[CommittedSource, ...]


@dataclass(frozen=True)
class SourceChange:
    data_month: str
    status: ChangeStatus


_PENDING = {ChangeStatus.NEW_SOURCE, ChangeStatus.VERIFY_CONTENT}


@dataclass(frozen=True)
class ChangePlan:
    observed: DiscoveryResult
    committed: CommittedSourceState | None
    force_content_verification: bool
    changes: tuple[SourceChange, ...]
    verified_sources: tuple[VerifiedSource, ...] = ()

    @property
    def initial_load(self) -> bool:
        return self.committed is None

    @property
    def window_advanced(self) -> bool:
        return self.committed is not None and (
            self.observed.logical_months[-1] > self.committed.logical_months[-1]
        )

    @property
    def requires_content_verification(self) -> bool:
        return any(c.status in _PENDING for c in self.changes)

    @property
    def requires_refresh(self) -> bool:
        if self.requires_content_verification:
            raise ChangeDetectionError("Content verification is still pending")
        return self.initial_load or self.window_advanced or any(
            c.status in {ChangeStatus.NEW_SOURCE_VERIFIED, ChangeStatus.SOURCE_REVISED}
            for c in self.changes
        )


def _validate_window(logical, boundary, sources) -> None:
    required = (boundary, *logical)
    try:
        for month in required:
            if not isinstance(month, str) or not re.fullmatch(r"[0-9]{4}-[0-9]{2}", month):
                raise ValueError("Invalid month format")
            date.fromisoformat(f"{month}-01")
        expected_boundary, expected_logical = select_window(required)
    except (ValueError, SourceDiscoveryError) as exc:
        raise ChangeDetectionError("Invalid source window") from exc
    if (boundary != expected_boundary or logical != expected_logical
            or tuple(s.data_month for s in sources) != required):
        raise ChangeDetectionError("Inconsistent source window")
    for source in sources:
        if (not all(isinstance(v, str) and v.strip() for v in
                    (source.url, source.etag, source.last_modified))
                or type(source.size_bytes) is not int or source.size_bytes <= 0):
            raise ChangeDetectionError("Incomplete source metadata")


def compare_source_metadata(observed: DiscoveryResult,
                            committed: CommittedSourceState | None,
                            *, force_content_verification: bool = False) -> ChangePlan:
    _validate_window(observed.logical_months, observed.boundary_month, observed.sources)
    previous = {}
    if committed is not None:
        _validate_window(committed.logical_months, committed.boundary_month,
                         tuple(s.metadata for s in committed.sources))
        if observed.logical_months[-1] < committed.logical_months[-1]:
            raise ChangeDetectionError("Observed source window moved backwards")
        previous = {s.metadata.data_month: s for s in committed.sources}
    changes = []
    for source in observed.sources:
        old = previous.get(source.data_month)
        if old is None:
            status = ChangeStatus.NEW_SOURCE
        elif force_content_verification or source != old.metadata:
            status = ChangeStatus.VERIFY_CONTENT
        else:
            status = ChangeStatus.UNCHANGED_METADATA
        changes.append(SourceChange(source.data_month, status))
    return ChangePlan(observed, committed, force_content_verification, tuple(changes))


def compare_content(observed_sha256: str, committed_sha256: str) -> ChangeStatus:
    if validate_sha256(observed_sha256) == validate_sha256(committed_sha256):
        return ChangeStatus.CONTENT_UNCHANGED
    return ChangeStatus.SOURCE_REVISED


def resolve_content_verification(plan: ChangePlan,
                                 verified_sources: dict[str, VerifiedSource]) -> ChangePlan:
    """Resolve all pending checks against the original immutable snapshots.

    The caller must establish that metadata and digest describe the same download.
    """
    expected = compare_source_metadata(plan.observed, plan.committed,
                                       force_content_verification=plan.force_content_verification)
    if plan != expected:
        raise ChangeDetectionError("Expected an unresolved metadata plan")
    required = {c.data_month for c in plan.changes if c.status in _PENDING}
    if set(verified_sources) != required:
        raise ChangeDetectionError("Content verification months do not match plan")
    observed = {s.data_month: s for s in plan.observed.sources}
    previous = {s.metadata.data_month: s for s in plan.committed.sources} if plan.committed else {}
    resolved = []
    evidence = []
    for change in plan.changes:
        month, status = change.data_month, change.status
        if status in _PENDING:
            verified = verified_sources[month]
            if not isinstance(verified, VerifiedSource) or verified.metadata != observed[month]:
                raise ChangeDetectionError(f"Verification metadata mismatch: {month}")
            evidence.append(verified)
            status = (ChangeStatus.NEW_SOURCE_VERIFIED if status == ChangeStatus.NEW_SOURCE
                      else compare_content(verified.sha256, previous[month].sha256))
        resolved.append(SourceChange(month, status))
    return replace(plan, changes=tuple(resolved), verified_sources=tuple(evidence))
