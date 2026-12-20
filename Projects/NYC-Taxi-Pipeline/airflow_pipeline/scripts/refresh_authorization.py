"""One-time policy approval and durable admission for the future refresh runtime.

No scheduling, provisioning, triggering, credential minting or cleanup here.
Trusted container code loads an operator-owned policy; the state receipt is
not an IAM credential. Check it again immediately before new side effects.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from scripts.refresh_execution import DAG_ID
from scripts.refresh_state import (
    AutomaticAuthorization,
    ExecutionBinding,
    ExecutionOwner,
    RefreshStateError,
)
from scripts.refresh_state_store import RefreshStateConflict

REGION = "eu-central-1"
MIN_START_INTERVAL_SECONDS = 86400
# Existing stack limits, not a currency budget or evidence of plan compliance.
STACK_SCOPE = (
    "nyc-v2",
    "nyc-v2-serving",
    "nyc-v2-serving-wg",
    4,  # base RPU
    4,  # max RPU
    2,  # daily RPU-hours, deactivate
)


class AuthorizationDenied(RefreshStateError):
    """Missing, disabled, expired or out-of-scope automatic approval."""


def _check(condition, reason):
    if not condition:
        raise AuthorizationDenied(reason)


@dataclass(frozen=True)
class RefreshAuthorizationPolicy:
    enabled: bool
    account_id: str
    role_name: str
    raw_bucket: str
    serving_bucket: str
    min_start_interval_seconds: int
    run_timeout_seconds: int

    def __post_init__(self):
        _check(type(self.enabled) is bool, "Invalid policy enabled flag")
        _check(
            isinstance(self.account_id, str)
            and re.fullmatch(r"[0-9]{12}", self.account_id) is not None,
            "Invalid approved AWS account",
        )
        # STS assumed-role ARN identifies a role by name, not IAM path.
        _check(
            isinstance(self.role_name, str)
            and re.fullmatch(r"[A-Za-z0-9_+=,.@-]{1,64}", self.role_name) is not None,
            "Invalid approved role name",
        )
        for bucket in (self.raw_bucket, self.serving_bucket):
            _check(
                isinstance(bucket, str)
                and re.fullmatch(r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]", bucket)
                is not None,
                "Invalid approved bucket",
            )
        _check(
            type(self.min_start_interval_seconds) is int
            and self.min_start_interval_seconds >= MIN_START_INTERVAL_SECONDS,
            "Automatic admissions must be at least one day apart",
        )
        _check(
            type(self.run_timeout_seconds) is int
            and 0 < self.run_timeout_seconds <= MIN_START_INTERVAL_SECONDS,
            "Invalid automatic execution timeout",
        )

    @property
    def digest(self):
        record = {
            "schema_version": 1,
            **asdict(self),
            "region": REGION,
            "stack": STACK_SCOPE,
        }
        return hashlib.sha256(
            json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()


def load_authorization_policy(path: Path) -> RefreshAuthorizationPolicy:
    """Read an explicit operator-controlled file. Missing/invalid means deny."""

    def unique_pairs(pairs):
        record = {}
        for key, value in pairs:
            _check(key not in record, "Duplicate authorization policy field")
            record[key] = value
        return record

    try:
        # Bounded load; no implicit enablement through AWS environment variables.
        with Path(path).open("rb") as stream:
            raw = stream.read(16385)
        _check(len(raw) <= 16384, "Authorization policy is too large")
        record = json.loads(raw, object_pairs_hook=unique_pairs)
        _check(
            type(record) is dict
            and set(record)
            == set(RefreshAuthorizationPolicy.__dataclass_fields__) | {"schema_version"}
            and type(record["schema_version"]) is int
            and record["schema_version"] == 1,
            "Unsupported authorization policy fields or schema",
        )
        record.pop("schema_version")
        return RefreshAuthorizationPolicy(**record)
    except AuthorizationDenied:
        raise
    except (OSError, ValueError, TypeError, RecursionError) as exc:
        raise AuthorizationDenied(
            "Invalid or missing automatic authorization policy"
        ) from exc


def _scope(policy, aws_session, raw_bucket, serving_bucket):
    _check(
        isinstance(policy, RefreshAuthorizationPolicy) and policy.enabled,
        "Automatic refresh policy is disabled or missing",
    )
    _check(
        raw_bucket == policy.raw_bucket and serving_bucket == policy.serving_bucket,
        "Bucket outside approved scope",
    )
    _check(aws_session.region_name == REGION, "AWS region outside approved scope")


def _identity(policy, aws_session):
    """Verify the same boto3 Session that the runtime will use for S3."""
    sts = aws_session.client("sts", region_name=REGION)
    try:
        identity = sts.get_caller_identity()
    finally:
        sts.close()
    arn = identity.get("Arn")
    prefix = f"arn:aws:sts::{policy.account_id}:assumed-role/{policy.role_name}/"
    _check(
        identity.get("Account") == policy.account_id
        and isinstance(arn, str)
        and arn.startswith(prefix)
        and re.fullmatch(r"[A-Za-z0-9_+=,.@-]{2,64}", arn[len(prefix) :]) is not None,
        "AWS caller is not the approved assumed role",
    )


def _pending(state, candidate_id, policy, *, new=False):
    pending = state.pending
    _check(
        pending is not None
        and pending.candidate_id == candidate_id
        and state.effective_owner == ExecutionOwner.refresh(candidate_id),
        "No matching owned refresh candidate",
    )
    _check(
        pending.expected_delivery is None,
        "Delivery recovery must use its existing path",
    )
    _check(
        all(ref.bucket == policy.raw_bucket for ref in pending.raw_references),
        "Pinned raw bucket outside approved scope",
    )
    if new:
        _check(
            pending.execution is None, "Do not automatically adopt an already bound run"
        )
    else:
        _check(
            pending.execution is None
            or pending.execution
            == ExecutionBinding(DAG_ID, "refresh__" + candidate_id),
            "Automatic execution identity changed",
        )
    return pending


def _live(receipt, policy, now):
    _check(receipt.policy_sha256 == policy.digest, "Authorization policy changed")
    _check(
        receipt.expires_at == receipt.admitted_at + policy.run_timeout_seconds
        and receipt.next_admission_at
        == receipt.admitted_at + policy.min_start_interval_seconds,
        "Authorization receipt disagrees with policy bounds",
    )
    _check(
        receipt.admitted_at <= now < receipt.expires_at,
        "Automatic authorization expired or clock moved backwards",
    )
    return receipt


def _propose(state, policy, candidate_id, now):
    previous = state.automatic_authorization
    same = previous is not None and previous.candidate_id == candidate_id
    _pending(state, candidate_id, policy, new=not same)
    if same:
        return _live(previous, policy, now)
    if previous is not None:
        _check(
            now
            >= max(
                previous.next_admission_at,
                previous.admitted_at + policy.min_start_interval_seconds,
            ),
            "Automatic refresh frequency limit reached",
        )
    return AutomaticAuthorization(
        candidate_id=candidate_id,
        run_id="refresh__" + candidate_id,
        policy_sha256=policy.digest,
        admitted_at=now,
        expires_at=now + policy.run_timeout_seconds,
        next_admission_at=now + policy.min_start_interval_seconds,
    )


def authorize_automatic_refresh(
    store, policy, aws_session, *, candidate_id, raw_bucket, serving_bucket
):
    """Admit one exact candidate; repeat calls return the original receipt.

    Use before raw preparation, not in discovery's NO_CHANGE or recovery paths.
    STS alone does not grant authorization; admission also requires durable
    ownership, matching scope and a successful revision CAS.
    """
    _scope(policy, aws_session, raw_bucket, serving_bucket)
    snapshot = store.load()
    _propose(snapshot, policy, candidate_id, int(time.time()))
    _identity(policy, aws_session)
    updated = store._record_automatic_authorization(
        expected_revision=snapshot.revision,
        transition=lambda state: _propose(
            state, policy, candidate_id, int(time.time())
        ),
    )
    return updated.automatic_authorization


def require_automatic_refresh(
    store, policy, aws_session, *, candidate_id, run_id, raw_bucket, serving_bucket
):
    """Revalidate before new writes/compute, never to block safe recovery.

    The caller must enforce operation deadlines and resource plans separately;
    this check cannot terminate already-running external operations.
    """
    _scope(policy, aws_session, raw_bucket, serving_bucket)

    def verify(state):
        _pending(state, candidate_id, policy)
        receipt = state.automatic_authorization
        _check(
            receipt is not None
            and receipt.candidate_id == candidate_id
            and receipt.run_id == run_id,
            "Missing exact automatic authorization",
        )
        return _live(receipt, policy, int(time.time()))

    snapshot = store.load()
    verify(snapshot)
    _identity(policy, aws_session)
    current = store.load()
    if current.revision != snapshot.revision:
        raise RefreshStateConflict("Refresh state changed during identity verification")
    return verify(current)


def prepare_automatic_raw_revisions(
    store,
    policy_path,
    aws_session,
    http_session,
    *,
    candidate_id,
    run_id,
    raw_bucket,
    serving_bucket,
    staging_directory=None,
):
    """Use only an existing authorization, with the same verified AWS session.

    Reload the operator-owned policy at each admission boundary, including
    before each S3 write. A completed ingestion still records its durable pin
    even if expiry occurs during the operation, so recovery has evidence.
    """
    from scripts.refresh_raw_preparation import (
        PreparationApproval,
        prepare_raw_revisions,
    )

    def check():
        return require_automatic_refresh(
            store,
            load_authorization_policy(policy_path),
            aws_session,
            candidate_id=candidate_id,
            run_id=run_id,
            raw_bucket=raw_bucket,
            serving_bucket=serving_bucket,
        )

    check()
    client = aws_session.client("s3", region_name=REGION)
    try:
        return prepare_raw_revisions(
            store,
            http_session,
            client,
            approval=PreparationApproval(candidate_id, raw_bucket, run_id),
            staging_directory=staging_directory,
            authorization_check=check,
        )
    finally:
        client.close()


def runtime_policy_path():
    """Unset means discovery-only; configuring AWS alone never enables refresh."""
    import os

    value = os.getenv("NYC_V2_REFRESH_POLICY_PATH")
    return Path(value) if value else None


def runtime_scope():
    import os

    path = runtime_policy_path()
    _check(path is not None, "Automatic refresh policy path is not configured")
    return path, os.getenv("NYC_V2_RAW_BUCKET"), os.getenv("NYC_V2_SERVING_BUCKET")


def runtime_aws_session():
    import os
    import boto3

    return boto3.Session(
        region_name=os.getenv("AWS_REGION", REGION),
        profile_name=os.getenv("AWS_PROFILE") or None,
    )


def require_runtime_authorization(store, *, candidate_id, run_id, aws_session=None):
    """Live task/trigger gate using the operator-mounted policy and runtime scope."""
    path, raw_bucket, serving_bucket = runtime_scope()
    policy = load_authorization_policy(path)
    _check(policy.enabled, "Automatic refresh policy is disabled or missing")
    if aws_session is None:
        aws_session = runtime_aws_session()
    return require_automatic_refresh(
        store,
        policy,
        aws_session,
        candidate_id=candidate_id,
        run_id=run_id,
        raw_bucket=raw_bucket,
        serving_bucket=serving_bucket,
    )
