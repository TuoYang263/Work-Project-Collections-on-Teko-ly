"""Immutable refresh state; structural validation does not prove delivery."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

from scripts.gold_release_plan import build_gold_release_spec
from scripts.raw_revision_contract import RawRevisionReference
from scripts.refresh_candidate import RefreshCandidate
from scripts.serving_snapshot_integrity import RELEASE_PATTERN
from scripts.source_change_detection import (
    CommittedSource,
    CommittedSourceState,
    VerifiedSource,
)
from scripts.source_discovery import SourceMetadata, shift_month

SCHEMA_VERSION = 1


class RefreshStateError(ValueError):
    """Malformed or inconsistent durable refresh state."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RefreshStateError(message)


def _hex_id(value: str, length: int) -> bool:
    return isinstance(value, str) and re.fullmatch(
        rf"[0-9a-f]{{{length}}}", value
    ) is not None


def _object(value: object, fields: set[str]) -> dict:
    _require(type(value) is dict and set(value) == fields, "Invalid state fields")
    return value


def _array(value: object) -> list:
    _require(type(value) is list, "Expected state array")
    return value


def _candidate_window(candidate: RefreshCandidate) -> tuple[str, str, str]:
    return (
        candidate.logical_months[0] + "-01",
        shift_month(candidate.logical_months[-1], 1) + "-01",
        "PICKUP_DATETIME",
    )


@dataclass(frozen=True)
class ExecutionBinding:
    """A reserved run identity, not proof of approval, execution, or success."""

    dag_id: str
    run_id: str

    def __post_init__(self) -> None:
        for value in (self.dag_id, self.run_id):
            _require(
                isinstance(value, str) and bool(value.strip()) and "\0" not in value,
                "Invalid execution identity",
            )

    @property
    def gold_release_id(self) -> str:
        # Keep release identity identical to the existing Airflow pipeline.
        return build_gold_release_spec(
            dag_id=self.dag_id,
            run_id=self.run_id,
            base_dir=str(Path(__file__).resolve().parents[1]),
        )["release_id"]


@dataclass(frozen=True)
class PendingCandidate:
    candidate: RefreshCandidate
    raw_references: tuple[RawRevisionReference, ...] = ()
    execution: ExecutionBinding | None = None
    expected_delivery: DeliveryIdentity | None = None

    def __post_init__(self) -> None:
        _require(isinstance(self.candidate, RefreshCandidate), "Invalid candidate")
        _require(
            all(isinstance(s.metadata, SourceMetadata) for s in self.candidate.sources),
            "Invalid candidate metadata",
        )
        _require(
            isinstance(self.raw_references, tuple)
            and all(isinstance(r, RawRevisionReference) for r in self.raw_references),
            "Invalid raw references",
        )
        sources = {s.metadata.data_month: s.sha256 for s in self.candidate.sources}
        months = tuple(r.data_month for r in self.raw_references)
        expected = tuple(month for month in sources if month in months)
        _require(months == expected, "Raw references must be unique and in read order")
        _require(
            all(r.sha256 == sources[r.data_month] for r in self.raw_references),
            "Raw reference digest differs from candidate",
        )
        _require(
            len({r.bucket for r in self.raw_references}) <= 1,
            "Raw references must belong to one bucket",
        )
        if self.execution is not None:
            _require(
                isinstance(self.execution, ExecutionBinding) and self.raw_ready,
                "Execution binding requires the complete pinned read scope",
            )
        if self.expected_delivery is not None:
            _require(self.execution is not None, "Delivery requires an execution binding")
            _validate_delivery(self.candidate, self.execution, self.expected_delivery)

    @property
    def candidate_id(self) -> str:
        return self.candidate.candidate_id

    @property
    def raw_ready(self) -> bool:
        return len(self.raw_references) == len(self.candidate.sources)


@dataclass(frozen=True)
class DeliveryIdentity:
    """Exact VPS active-pointer identity; validation here is structural only."""

    gold_release_id: str
    activation_id: str
    audit_id: str
    manifest_sha256: str
    plan_sha256: str
    release_metadata_sha256: str
    window_start: str
    window_end_exclusive: str
    anchor: str

    def __post_init__(self) -> None:
        _require(
            isinstance(self.gold_release_id, str)
            and RELEASE_PATTERN.fullmatch(self.gold_release_id) is not None,
            "Invalid delivered Gold release ID",
        )
        _require(
            all(_hex_id(value, 64) for value in (
                self.activation_id,
                self.manifest_sha256,
                self.plan_sha256,
                self.release_metadata_sha256,
            )) and _hex_id(self.audit_id, 32),
            "Invalid delivery identity digests",
        )
        for value in (self.window_start, self.window_end_exclusive):
            _require(
                isinstance(value, str) and re.fullmatch(r"[0-9]{4}-[0-9]{2}-01", value),
                "Invalid delivery window date",
            )
            try:
                date.fromisoformat(value)
            except ValueError as exc:
                raise RefreshStateError("Invalid delivery window date") from exc
        _require(
            self.anchor == "PICKUP_DATETIME"
            and self.window_start < self.window_end_exclusive,
            "Invalid delivery window",
        )

    @classmethod
    def from_active_pointer(cls, pointer: dict) -> DeliveryIdentity:
        fields = {
            "gold_release_id", "activation_id", "audit_id", "manifest_sha256",
            "plan_sha256", "release_metadata_sha256",
        }
        pointer = _object(pointer, fields | {"schema_version", "logical_window"})
        _require(
            type(pointer["schema_version"]) is int and pointer["schema_version"] == 1,
            "Unsupported active pointer schema",
        )
        window = _object(pointer["logical_window"], {"start", "end_exclusive", "anchor"})
        return cls(
            **{name: pointer[name] for name in fields},
            window_start=window["start"],
            window_end_exclusive=window["end_exclusive"],
            anchor=window["anchor"],
        )

    def as_active_pointer(self) -> dict:
        value = asdict(self)
        window = {
            "start": value.pop("window_start"),
            "end_exclusive": value.pop("window_end_exclusive"),
            "anchor": value.pop("anchor"),
        }
        return {"schema_version": 1, **value, "logical_window": window}


def _validate_delivery(
    candidate: RefreshCandidate, execution: ExecutionBinding, delivery: DeliveryIdentity
) -> None:
    _require(
        isinstance(delivery, DeliveryIdentity)
        and delivery.gold_release_id == execution.gold_release_id,
        "Delivery does not match bound Gold release",
    )
    _require(
        (delivery.window_start, delivery.window_end_exclusive, delivery.anchor)
        == _candidate_window(candidate),
        "Delivery does not match candidate window",
    )


@dataclass(frozen=True)
class CommittedWatermark:
    """The candidate, raw pins, execution and verified-delivery identity."""

    candidate: RefreshCandidate
    raw_references: tuple[RawRevisionReference, ...]
    execution: ExecutionBinding
    delivery: DeliveryIdentity

    def __post_init__(self) -> None:
        pending = PendingCandidate(self.candidate, self.raw_references, self.execution)
        _require(
            pending.raw_ready
            and isinstance(self.execution, ExecutionBinding)
            and isinstance(self.delivery, DeliveryIdentity),
            "Incomplete committed evidence",
        )
        _validate_delivery(self.candidate, self.execution, self.delivery)

    @property
    def candidate_id(self) -> str:
        return self.candidate.candidate_id

    def as_committed_source_state(self) -> CommittedSourceState:
        return CommittedSourceState(
            self.candidate.logical_months,
            self.candidate.boundary_month,
            tuple(CommittedSource(s.metadata, s.sha256) for s in self.candidate.sources),
        )


@dataclass(frozen=True)
class ExecutionOwner:
    """One business execution, independent of the worker or task attempt."""

    kind: str
    candidate_id: str | None = None
    execution: ExecutionBinding | None = None

    def __post_init__(self):
        _require(
            (self.kind == "REFRESH" and isinstance(self.candidate_id, str)
             and self.candidate_id.startswith("refresh-")
             and _hex_id(self.candidate_id[8:], 64)
             and self.execution is None)
            or (self.kind == "MANUAL" and self.candidate_id is None
                and isinstance(self.execution, ExecutionBinding)),
            "Invalid execution owner",
        )

    @classmethod
    def refresh(cls, candidate_id):
        return cls("REFRESH", candidate_id=candidate_id)

    @classmethod
    def manual(cls, execution):
        return cls("MANUAL", execution=execution)


@dataclass(frozen=True)
class AutomaticAuthorization:
    """Durable admission receipt, not a credential or proof of execution.

    Keep the last receipt even after commit and owner release. Replaying a
    candidate cannot extend its deadline or reset the start-frequency limit.
    """

    candidate_id: str
    run_id: str
    policy_sha256: str
    admitted_at: int
    expires_at: int
    next_admission_at: int

    def __post_init__(self):
        ExecutionOwner.refresh(self.candidate_id)
        _require(
            self.run_id == "refresh__" + self.candidate_id,
            "Invalid automatic execution identity",
        )
        _require(_hex_id(self.policy_sha256, 64), "Invalid authorization policy digest")
        _require(
            all(
                type(value) is int
                for value in (self.admitted_at, self.expires_at, self.next_admission_at)
            )
            and 0 < self.admitted_at < self.expires_at <= self.next_admission_at
            and self.next_admission_at - self.admitted_at >= 86400
            and self.expires_at - self.admitted_at <= 86400,
            "Invalid authorization time bounds",
        )


@dataclass(frozen=True)
class RefreshState:
    revision: int = 0
    committed: CommittedWatermark | None = None
    pending: PendingCandidate | None = None
    initial_predecessor: DeliveryIdentity | None = None
    execution_owner: ExecutionOwner | None = None
    automatic_authorization: AutomaticAuthorization | None = None

    def __post_init__(self) -> None:
        _require(
            type(self.revision) is int and self.revision >= 0,
            "Invalid refresh state revision",
        )
        _require(
            self.committed is None or isinstance(self.committed, CommittedWatermark),
            "Invalid committed watermark",
        )
        _require(
            self.pending is None or isinstance(self.pending, PendingCandidate),
            "Invalid pending candidate",
        )
        _require(
            self.revision != 0 or (self.committed is None and self.pending is None),
            "Revision zero must be an empty initial state",
        )
        _require(
            self.initial_predecessor is None or (
                isinstance(self.initial_predecessor, DeliveryIdentity)
                and self.committed is None and self.revision > 0
            ),
            "Initial predecessor is only valid before the first commit",
        )
        _require(
            self.automatic_authorization is None
            or (
                isinstance(self.automatic_authorization, AutomaticAuthorization)
                and self.revision > 0
            ),
            "Invalid durable automatic authorization",
        )
        owner = self.execution_owner
        if owner is not None:
            _require(isinstance(owner, ExecutionOwner) and self.revision > 0,
                     "Invalid durable execution owner")
            if owner.kind == "MANUAL":
                _require(self.pending is None, "Manual owner cannot share a candidate")
            else:
                record = self.pending if self.pending is not None else self.committed
                _require(record is not None and owner.candidate_id == record.candidate_id,
                         "Refresh owner must match pending or just-committed candidate")
        if self.committed is not None and self.pending is not None:
            _require(
                self.pending.candidate.logical_months[-1]
                >= self.committed.candidate.logical_months[-1],
                "Pending window moved backwards",
            )
            _require(
                self.pending.candidate_id != self.committed.candidate_id,
                "Pending candidate has already been committed",
            )

    @property
    def effective_owner(self) -> ExecutionOwner | None:
        # Legacy V1/V2 pending records already reserve this exact candidate.
        # Interpret them conservatively without changing bytes on load.
        if self.execution_owner is not None:
            return self.execution_owner
        if self.pending is not None:
            return ExecutionOwner.refresh(self.pending.candidate_id)
        return None

    @property
    def committed_sources(self) -> CommittedSourceState | None:
        return self.committed.as_committed_source_state() if self.committed else None


def _candidate_to_dict(candidate: RefreshCandidate) -> dict:
    return {
        "candidate_id": candidate.candidate_id,
        "logical_months": list(candidate.logical_months),
        "boundary_month": candidate.boundary_month,
        "sources": [asdict(source) for source in candidate.sources],
    }


def _candidate_from_dict(value: object) -> RefreshCandidate:
    record = _object(value, {"candidate_id", "logical_months", "boundary_month", "sources"})
    sources = []
    for source in _array(record["sources"]):
        source = _object(source, {"metadata", "sha256"})
        metadata = _object(source["metadata"], set(SourceMetadata.__dataclass_fields__))
        sources.append(VerifiedSource(SourceMetadata(**metadata), source["sha256"]))
    candidate = RefreshCandidate(
        tuple(_array(record["logical_months"])), record["boundary_month"], tuple(sources)
    )
    _require(candidate.candidate_id == record["candidate_id"], "Candidate ID mismatch")
    return candidate


def _execution_to_dict(execution: ExecutionBinding | None) -> dict | None:
    if execution is None:
        return None
    return {**asdict(execution), "gold_release_id": execution.gold_release_id}


def _execution_from_dict(value: object) -> ExecutionBinding | None:
    if value is None:
        return None
    value = _object(value, {"dag_id", "run_id", "gold_release_id"})
    execution = ExecutionBinding(value["dag_id"], value["run_id"])
    _require(execution.gold_release_id == value["gold_release_id"], "Gold release ID mismatch")
    return execution


def _record_to_dict(record: PendingCandidate | CommittedWatermark) -> dict:
    value = {
        "candidate": _candidate_to_dict(record.candidate),
        "raw_references": [r.as_reader_reference() for r in record.raw_references],
        "execution": _execution_to_dict(record.execution),
    }
    if isinstance(record, CommittedWatermark):
        value["delivery"] = record.delivery.as_active_pointer()
    else:
        value["expected_delivery"] = (
            record.expected_delivery.as_active_pointer() if record.expected_delivery else None
        )
    return value


def _record_from_dict(value: object, *, committed: bool) -> PendingCandidate | CommittedWatermark:
    fields = {"candidate", "raw_references", "execution"}
    record = _object(value, fields | ({"delivery"} if committed else {"expected_delivery"}))
    candidate = _candidate_from_dict(record["candidate"])
    refs = tuple(
        RawRevisionReference(**_object(ref, set(RawRevisionReference.__dataclass_fields__)))
        for ref in _array(record["raw_references"])
    )
    execution = _execution_from_dict(record["execution"])
    if committed:
        _require(execution is not None, "Missing committed execution")
        return CommittedWatermark(
            candidate, refs, execution, DeliveryIdentity.from_active_pointer(record["delivery"])
        )
    expected = (
        DeliveryIdentity.from_active_pointer(record["expected_delivery"])
        if record["expected_delivery"] is not None else None
    )
    return PendingCandidate(candidate, refs, execution, expected)


def state_to_dict(state: RefreshState) -> dict:
    record = {
        "schema_version": SCHEMA_VERSION,
        "revision": state.revision,
        "committed": _record_to_dict(state.committed) if state.committed else None,
        "pending": _record_to_dict(state.pending) if state.pending else None,
    }

    # V1 records remain byte-compatible. V2 explicitly represents the historical
    # predecessor; it is not a fabricated committed source watermark.
    if state.initial_predecessor is not None:
        record["schema_version"] = 2
        record["initial_predecessor"] = state.initial_predecessor.as_active_pointer()
    if state.execution_owner is not None:
        record["schema_version"] = 3
        record["initial_predecessor"] = (
            state.initial_predecessor.as_active_pointer() if state.initial_predecessor else None
        )
        owner = state.execution_owner
        record["execution_owner"] = {
            "kind": owner.kind,
            "candidate_id": owner.candidate_id,
            "execution": _execution_to_dict(owner.execution),
        }
    if state.automatic_authorization is not None:
        record["schema_version"] = 4
        record.setdefault("initial_predecessor", None)
        record.setdefault("execution_owner", None)
        record["automatic_authorization"] = asdict(state.automatic_authorization)
    return record


def state_from_dict(value: object) -> RefreshState:
    """Fail closed on unknown versions, malformed fields or inconsistent identity."""
    try:
        fields = {"schema_version", "revision", "committed", "pending"}
        version = value.get("schema_version") if type(value) is dict else None
        _require(type(version) is int and version in (1, 2, 3, 4), "Unsupported refresh state schema")
        if version in (2, 3, 4):
            fields.add("initial_predecessor")
        owner = None
        if version in (3, 4):
            fields.add("execution_owner")
        if version == 4:
            fields.add("automatic_authorization")
        record = _object(value, fields)
        if version in (3, 4) and record["execution_owner"] is not None:
            encoded = _object(record["execution_owner"], {"kind", "candidate_id", "execution"})
            owner = ExecutionOwner(encoded["kind"], encoded["candidate_id"],
                                   _execution_from_dict(encoded["execution"]))
        state = RefreshState(
            revision=record["revision"],
            committed=_record_from_dict(record["committed"], committed=True)
            if record["committed"] is not None else None,
            pending=_record_from_dict(record["pending"], committed=False)
            if record["pending"] is not None else None,
            initial_predecessor=DeliveryIdentity.from_active_pointer(record["initial_predecessor"])
            if version in (2, 3, 4) and record["initial_predecessor"] is not None else None,
            execution_owner=owner,
            automatic_authorization=(
                AutomaticAuthorization(
                    **_object(
                        record["automatic_authorization"],
                        set(AutomaticAuthorization.__dataclass_fields__),
                    )
                )
                if version == 4 else None
            ),
        )
        _require(state_to_dict(state) == record, "Non-canonical refresh state")
        return state
    except RefreshStateError:
        raise
    except (ValueError, TypeError, KeyError, AttributeError, OverflowError) as exc:
        raise RefreshStateError("Invalid refresh state") from exc
