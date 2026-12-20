"""Operator-controlled preparation of pinned raw revisions."""

import fcntl
import os
import stat

from contextlib import contextmanager
from functools import wraps

from dataclasses import dataclass
from pathlib import Path

from scripts import config
from scripts.refresh_state_store import RefreshStateConflict
from scripts.raw_revision_contract import RawRevisionReference
from scripts.refresh_execution import DAG_ID
from scripts.refresh_state import (
    ExecutionBinding,
    ExecutionOwner,
    RefreshStateError,
)
from scripts.revision_aware_downloader import (
    StagedRevision,
    download_revision,
)
from scripts.revision_aware_s3_ingestion import ingest_revision


@contextmanager
def preparation_lock(store):
    """Serialize raw preparation on the shared local filesystem."""

    directory = store.directory

    if not directory.is_dir() or directory.is_symlink():
        raise RefreshStateError("Missing or unsafe refresh state directory")

    lock_path = directory / ".refresh_preparation.lock"

    fd = os.open(
        lock_path,
        os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW,
        0o600,
    )

    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise RefreshStateError("Unsafe preparation lock")

        try:
            fcntl.flock(
                fd,
                fcntl.LOCK_EX | fcntl.LOCK_NB,
            )
        except BlockingIOError as exc:
            raise RefreshStateConflict("Raw preparation is already running") from exc

        yield

    finally:
        os.close(fd)


def exclusive_preparation(function):
    @wraps(function)
    def wrapped(store, *args, **kwargs):
        with preparation_lock(store):
            return function(store, *args, **kwargs)

    return wrapped


@dataclass(frozen=True)
class PreparationApproval:
    """Explicit operator intent, not an authentication credential."""

    candidate_id: str
    bucket: str
    run_id: str

    def __post_init__(self):
        if not isinstance(self.candidate_id, str):
            raise ValueError("Invalid candidate ID")

        if not self.candidate_id.startswith("refresh-"):
            raise ValueError("Invalid candidate ID")

        if (
            not isinstance(self.bucket, str)
            or not self.bucket.strip()
            or self.bucket != self.bucket.strip()
        ):
            raise ValueError("Invalid target bucket")

        ExecutionBinding(DAG_ID, self.run_id)


def _check_pending(state, approval, authorization_check=None):
    pending = state.pending

    if pending is None:
        raise RefreshStateError("No pending candidate")

    if pending.candidate_id != approval.candidate_id:
        raise RefreshStateError("Approval candidate mismatch")

    if state.effective_owner != ExecutionOwner.refresh(approval.candidate_id):
        raise RefreshStateConflict("Refresh does not own shared resources")

    receipt = state.automatic_authorization
    if (
        receipt is not None
        and receipt.candidate_id == pending.candidate_id
        and (pending.execution is None or pending.execution.run_id == receipt.run_id)
        and (approval.run_id != receipt.run_id or authorization_check is None)
    ):
        raise RefreshStateError("Automatic raw preparation requires its policy gate")

    if pending.expected_delivery is not None:
        raise RefreshStateError("Delivery is already bound")

    if pending.execution is not None:
        expected = ExecutionBinding(
            DAG_ID,
            approval.run_id,
        )

        if pending.execution != expected:
            raise RefreshStateError("Execution identity mismatch")

    if any(ref.bucket != approval.bucket for ref in pending.raw_references):
        raise RefreshStateError("Pinned bucket mismatch")

    return pending


def _resolve_staged(session, source, directory):
    path = (
        directory
        / "revisions"
        / source.metadata.data_month
        / f"{source.sha256}.parquet"
    )

    if path.is_symlink():
        raise RefreshStateError("Unsafe staged revision")

    if path.exists():
        if not path.is_file():
            raise RefreshStateError("Invalid staged revision")

        # ingest_revision independently checks the file
        # size, SHA-256 and Parquet validity.
        return StagedRevision(path, source)

    staged = download_revision(
        session,
        source.metadata,
        directory=directory,
    )

    if staged.verified_source != source:
        raise RefreshStateError("Downloaded source differs from approved candidate")

    return staged


@exclusive_preparation
def prepare_raw_revisions(
    store,
    session,
    s3_client,
    *,
    approval: PreparationApproval,
    staging_directory: Path | None = None,
    authorization_check=None,
):
    """Prepare exact raw references and reserve execution.

    Manual callers supply explicit operator approval. Automatic callers use
    prepare_automatic_raw_revisions, which rechecks policy before new effects.
    Does not trigger Airflow or provision infrastructure.
    """

    if not isinstance(approval, PreparationApproval):
        raise RefreshStateError("Explicit approval required")

    directory = Path(
        config.TMP_PARQUET_PATH if staging_directory is None else staging_directory
    )

    if authorization_check is not None:
        authorization_check()
    state = store.load()
    pending = _check_pending(state, approval, authorization_check)

    if pending.execution is not None:
        return state

    for source in pending.candidate.sources:
        state = store.load()
        current = _check_pending(state, approval, authorization_check)

        if current.execution is not None:
            return state

        pinned = {ref.data_month: ref for ref in current.raw_references}

        month = source.metadata.data_month

        if month in pinned:
            continue

        if authorization_check is not None:
            authorization_check()
        staged = _resolve_staged(
            session,
            source,
            directory,
        )

        # Recheck durable state before the external write.
        latest = store.load()

        if latest.revision != state.revision:
            raise RefreshStateError("Refresh state changed; reload before ingestion")

        _check_pending(latest, approval, authorization_check)
        if authorization_check is not None:
            authorization_check()

        result = ingest_revision(
            s3_client,
            approval.bucket,
            staged,
        )

        reference = RawRevisionReference.from_ingestion_result(result)

        if (
            reference.data_month != month
            or reference.sha256 != source.sha256
            or reference.bucket != approval.bucket
        ):
            raise RefreshStateError("Ingestion identity differs from approval")

        store.record_raw_reference(
            approval.candidate_id,
            reference,
            expected_revision=latest.revision,
        )

    state = store.load()
    pending = _check_pending(state, approval, authorization_check)

    if not pending.raw_ready:
        raise RefreshStateError("Incomplete raw references")

    if authorization_check is not None:
        authorization_check()
    return store.bind_execution(
        approval.candidate_id,
        dag_id=DAG_ID,
        run_id=approval.run_id,
        expected_revision=state.revision,
    )
