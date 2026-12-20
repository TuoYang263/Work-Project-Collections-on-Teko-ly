"""Single-host, atomic persistent refresh state; no AWS or Airflow calls.

All writers must use the same local filesystem and stable advisory lock.
Never unlink the lock or reset a missing/corrupt state automatically.
"""

from __future__ import annotations

import fcntl
import json
import os
import stat
import tempfile
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Callable, Iterator

from scripts.raw_revision_contract import RawRevisionReference
from scripts.refresh_candidate import RefreshCandidate
from scripts.refresh_state import (
    AutomaticAuthorization,
    DeliveryIdentity,
    ExecutionBinding,
    ExecutionOwner,
    PendingCandidate,
    RefreshState,
    RefreshStateError,
    state_from_dict,
    state_to_dict,
)

DEFAULT_STATE_DIR = Path(__file__).resolve().parents[1] / "data" / "control" / "refresh"
MAX_STATE_BYTES = 1024 * 1024


class RefreshStateConflict(RuntimeError):
    """Busy lock, stale revision, or conflicting candidate/evidence."""


class RefreshStateDurabilityError(RuntimeError):
    """The replacement may be visible, but durable acknowledgment failed."""


def _fsync_directory(directory: Path) -> None:
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _ensure_directory(directory: Path) -> None:
    if directory.is_symlink():
        raise RefreshStateError("Unsafe state directory")
    if directory.is_dir():
        return
    _ensure_directory(directory.parent)
    directory.mkdir(mode=0o700, exist_ok=True)
    if not directory.is_dir() or directory.is_symlink():
        raise RefreshStateError("Unsafe state directory")
    _fsync_directory(directory.parent)


def _unique_pairs(pairs: list[tuple]) -> dict:
    record = {}
    for key, value in pairs:
        if key in record:
            raise RefreshStateError(f"Duplicate state field: {key}")
        record[key] = value
    return record


def _reject_constant(value: str):
    raise RefreshStateError(f"Invalid JSON constant: {value}")


class RefreshStateStore:
    def __init__(self, directory: Path = DEFAULT_STATE_DIR):
        self.directory = Path(directory).absolute()
        self.path = self.directory / "refresh_state.json"
        self.lock_path = self.directory / ".refresh_state.lock"

    def _require_live_directory(self) -> None:
        if (self.directory.parent / ".control-volume-migrated").exists():
            raise RefreshStateError(
                "Control state migrated to Docker volume; use the Airflow container"
            )

    @contextmanager
    def _locked(self, *, bootstrap: bool = False) -> Iterator[bool]:
        self._require_live_directory()
        if not self.directory.is_dir() or self.directory.is_symlink():
            raise RefreshStateError("Missing or unsafe state directory")
        flags = os.O_RDWR | os.O_NOFOLLOW
        created = False
        state_exists = self.path.exists() or self.path.is_symlink()
        try:
            if bootstrap and not state_exists:
                # A pre-existing lock with no state is ambiguous (lost state or
                # interrupted initialization), never silently recreate it.
                fd = os.open(
                    self.lock_path, flags | os.O_CREAT | os.O_EXCL, 0o600
                )
                created = True
            else:
                fd = os.open(self.lock_path, flags)
        except FileNotFoundError as exc:
            raise RefreshStateError("Missing stable state lock; recovery required") from exc
        except FileExistsError as exc:
            raise RefreshStateError("State missing but lock exists; recovery required") from exc
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise RefreshStateError("Unsafe state lock")
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RefreshStateConflict("Refresh state is busy; retry after reload") from exc
            yield created
        finally:
            os.close(fd)  # Releases this lock; the lock file must remain.

    def initialize(self) -> RefreshState:
        """Explicit first bootstrap; never reset missing or corrupt state."""
        self._require_live_directory()
        _ensure_directory(self.directory)
        # Ensure a recently created state directory entry is durable.
        _fsync_directory(self.directory.parent)
        with self._locked(bootstrap=True) as created:
            if not created:
                return self._read_locked()
            if self.path.exists() or self.path.is_symlink():
                raise RefreshStateError("Unexpected state during initialization")
            state = RefreshState()
            self._write_locked(state)
            return state

    def load(self) -> RefreshState:
        with self._locked():
            return self._read_locked()

    def _read_locked(self) -> RefreshState:
        if not self.path.is_file() or self.path.is_symlink():
            raise RefreshStateError("Missing or unsafe refresh state; explicit recovery required")
        try:
            with self.path.open("rb") as stream:
                raw = stream.read(MAX_STATE_BYTES + 1)
            if len(raw) > MAX_STATE_BYTES:
                raise RefreshStateError("Refresh state exceeds size limit")
            record = json.loads(
                raw, object_pairs_hook=_unique_pairs, parse_constant=_reject_constant
            )
            state = state_from_dict(record)
        except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
            raise RefreshStateError("Invalid refresh state JSON") from exc
        # A previous replace may have succeeded before a crash or fsync failure.
        # Do not acknowledge that visible state until the directory is synced.
        _fsync_directory(self.directory)
        return state

    def _write_locked(self, state: RefreshState) -> None:
        record = state_to_dict(state)
        # Verify the exact data that will be restored by a new process.
        state_from_dict(record)
        payload = (json.dumps(record, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
        if len(payload) > MAX_STATE_BYTES:
            raise RefreshStateError("Refresh state exceeds size limit")
        fd, name = tempfile.mkstemp(prefix=".refresh-state-", suffix=".tmp", dir=self.directory)
        temporary = Path(name)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.path)
            try:
                _fsync_directory(self.directory)
            except OSError as exc:
                raise RefreshStateDurabilityError(
                    "State replaced but directory fsync failed; reload and reconcile"
                ) from exc
        finally:
            temporary.unlink(missing_ok=True)

    def _update_pending(
        self,
        expected_revision: int,
        transition: Callable[[RefreshState], PendingCandidate],
    ) -> RefreshState:
        if type(expected_revision) is not int or expected_revision < 0:
            raise RefreshStateError("Invalid expected revision")
        with self._locked():
            current = self._read_locked()
            if current.revision != expected_revision:
                raise RefreshStateConflict("Stale refresh state revision; reload")
            pending = transition(current)
            if pending == current.pending:
                return current
            updated = replace(
                current, revision=current.revision + 1, pending=pending,
                execution_owner=ExecutionOwner.refresh(pending.candidate_id),
            )
            self._write_locked(updated)
            return updated

    def bind_initial_predecessor(
        self, delivery: DeliveryIdentity, *, expected_revision: int
    ) -> RefreshState:
        """Explicitly adopt a verified historical cache, never a source watermark."""
        if not isinstance(delivery, DeliveryIdentity):
            raise RefreshStateError("Expected verified historical cache identity")
        if type(expected_revision) is not int or expected_revision < 0:
            raise RefreshStateError("Invalid expected revision")
        with self._locked():
            current = self._read_locked()
            if current.revision != expected_revision:
                raise RefreshStateConflict("Stale refresh state revision; reload")
            if current.committed is not None or current.effective_owner is not None:
                raise RefreshStateConflict("Historical baseline must precede candidate preparation")
            if current.initial_predecessor is not None:
                if current.initial_predecessor == delivery:
                    return current
                raise RefreshStateConflict("Historical baseline is already bound")
            updated = replace(current, revision=current.revision + 1,
                              initial_predecessor=delivery)
            self._write_locked(updated)
            return updated

    def begin_candidate(
        self, candidate: RefreshCandidate, *, expected_revision: int
    ) -> RefreshState:
        """Reserve one candidate; no execution or paid work is authorized."""
        proposed = PendingCandidate(candidate)

        def transition(state: RefreshState) -> PendingCandidate:
            if state.pending is not None:
                if state.pending.candidate_id == proposed.candidate_id:
                    return state.pending  # Retain original metadata and all pins.
                raise RefreshStateConflict("Another refresh candidate is pending")
            if state.effective_owner is not None:
                raise RefreshStateConflict("Another business execution owns shared resources")
            if state.committed is not None:
                if state.committed.candidate_id == proposed.candidate_id:
                    raise RefreshStateConflict("Candidate already committed")
                if candidate.logical_months[-1] < state.committed.candidate.logical_months[-1]:
                    raise RefreshStateConflict("Refresh window moved backwards")
            return proposed

        return self._update_pending(expected_revision, transition)

    def _change_owner(self, expected_revision, transition):
        """Short CAS transaction. No network/compute inside the file lock."""
        if type(expected_revision) is not int or expected_revision < 0:
            raise RefreshStateError("Invalid expected revision")
        with self._locked():
            current = self._read_locked()
            if current.revision != expected_revision:
                raise RefreshStateConflict("Stale refresh state revision; reload")
            owner = transition(current)
            if owner == current.execution_owner:
                return current
            updated = replace(current, revision=current.revision + 1, execution_owner=owner)
            self._write_locked(updated)
            return updated

    def _record_automatic_authorization(
        self, *, expected_revision, transition
    ) -> RefreshState:
        """Same durable CAS as ownership; trusted pure policy transition only."""
        if type(expected_revision) is not int or expected_revision < 0:
            raise RefreshStateError("Invalid expected revision")
        with self._locked():
            current = self._read_locked()
            if current.revision != expected_revision:
                raise RefreshStateConflict("Stale refresh state revision; reload")
            receipt = transition(current)
            if not isinstance(receipt, AutomaticAuthorization):
                raise RefreshStateError("Expected automatic authorization receipt")
            self._pending(current, receipt.candidate_id)
            if receipt == current.automatic_authorization:
                return current
            updated = replace(
                current,
                revision=current.revision + 1,
                automatic_authorization=receipt,
            )
            self._write_locked(updated)
            return updated

    def acquire_manual(self, execution, *, expected_revision):
        """Reserve a manual DAG run; caller verifies admission preflight first."""
        owner = ExecutionOwner.manual(execution)

        def transition(state):
            if state.effective_owner is None or state.effective_owner == owner:
                return owner
            raise RefreshStateConflict("Another business execution owns shared resources")

        return self._change_owner(expected_revision, transition)

    def _release_reconciled_owner(self, owner, *, expected_revision):
        """Private CAS boundary; use refresh_ownership evidence-checking entry points."""
        if not isinstance(owner, ExecutionOwner):
            raise RefreshStateError("Expected execution owner")

        def transition(state):
            if state.effective_owner != owner or state.pending is not None:
                raise RefreshStateConflict("Owner changed or refresh is still pending")
            return None

        return self._change_owner(expected_revision, transition)

    @staticmethod
    def _pending(state: RefreshState, candidate_id: str) -> PendingCandidate:
        if (state.pending is None or state.pending.candidate_id != candidate_id
            or state.effective_owner != ExecutionOwner.refresh(candidate_id)):
            raise RefreshStateConflict("Pending candidate identity mismatch")
        return state.pending

    def record_raw_reference(
        self,
        candidate_id: str,
        reference: RawRevisionReference,
        *,
        expected_revision: int,
    ) -> RefreshState:
        """Freeze one verified production reference; never replace a frozen pin."""
        if not isinstance(reference, RawRevisionReference):
            raise RefreshStateError("Expected a raw revision reference")

        def transition(state: RefreshState) -> PendingCandidate:
            pending = self._pending(state, candidate_id)
            references = {r.data_month: r for r in pending.raw_references}
            if reference.data_month in references:
                if references[reference.data_month] == reference:
                    return pending
                raise RefreshStateConflict("Raw revision is already pinned")
            if reference.data_month not in {s.metadata.data_month for s in pending.candidate.sources}:
                raise RefreshStateError("Raw month is outside candidate read scope")
            references[reference.data_month] = reference
            ordered = tuple(
                references[s.metadata.data_month]
                for s in pending.candidate.sources
                if s.metadata.data_month in references
            )
            return replace(pending, raw_references=ordered)

        return self._update_pending(expected_revision, transition)

    def bind_execution(
        self,
        candidate_id: str,
        *,
        dag_id: str,
        run_id: str,
        expected_revision: int,
    ) -> RefreshState:
        """Reserve the deterministic downstream run BEFORE external execution."""
        binding = ExecutionBinding(dag_id, run_id)

        def transition(state: RefreshState) -> PendingCandidate:
            pending = self._pending(state, candidate_id)
            if pending.execution is not None:
                if pending.execution == binding:
                    return pending
                raise RefreshStateConflict("Execution identity already bound")
            receipt = state.automatic_authorization
            if receipt is not None and receipt.candidate_id == candidate_id:
                from scripts.refresh_execution import DAG_ID

                if binding != ExecutionBinding(DAG_ID, receipt.run_id):
                    raise RefreshStateConflict("Automatic authorization reserved another run")
            return replace(pending, execution=binding)

        return self._update_pending(expected_revision, transition)

    def bind_expected_delivery(
        self,
        candidate_id: str,
        delivery: DeliveryIdentity,
        *,
        expected_revision: int,
    ) -> RefreshState:
        """Freeze the expected VPS identity BEFORE activation; not delivery proof."""
        if not isinstance(delivery, DeliveryIdentity):
            raise RefreshStateError("Expected a delivery identity")

        def transition(state: RefreshState) -> PendingCandidate:
            pending = self._pending(state, candidate_id)
            if pending.expected_delivery is not None:
                if pending.expected_delivery == delivery:
                    return pending
                raise RefreshStateConflict("Expected delivery identity already bound")
            return replace(pending, expected_delivery=delivery)

        return self._update_pending(expected_revision, transition)

    def commit_verified_delivery(self, candidate_id, evidence, *, expected_revision):
        """Commit externally verified evidence; not a production verifier."""
        from scripts.refresh_commit import (
            VerifiedDeliveryEvidence, matches_committed, validate_commit_evidence,
        )

        if type(expected_revision) is not int or expected_revision < 0:
            raise RefreshStateError("Invalid expected revision")
        if not isinstance(evidence, VerifiedDeliveryEvidence):
            raise RefreshStateError("Verified delivery evidence required")
        if candidate_id != evidence.candidate_id:
            raise RefreshStateError("Candidate identity mismatch")
        with self._locked():
            current = self._read_locked()
            if current.revision != expected_revision:
                raise RefreshStateConflict("Stale refresh state revision; reload")
            if current.pending is None:
                if current.committed is not None and matches_committed(current.committed, evidence):
                    return current
                raise RefreshStateConflict("No matching pending or committed candidate")
            pending = self._pending(current, candidate_id)
            committed = validate_commit_evidence(pending, evidence)
            updated = replace(current, revision=current.revision + 1,
                              committed=committed, pending=None, initial_predecessor=None,
                              execution_owner=ExecutionOwner.refresh(candidate_id))
            self._write_locked(updated)
            return updated
