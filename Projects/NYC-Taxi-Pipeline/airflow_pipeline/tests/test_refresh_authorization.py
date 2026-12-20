"""Offline B2.2 authorization tests with real state/CAS and mocked AWS."""

import json
from dataclasses import asdict, replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import refresh_authorization as auth
from scripts.refresh_commit import VerifiedDeliveryEvidence
from scripts.refresh_execution import DAG_ID
from scripts.refresh_state import (
    DeliveryIdentity,
    ExecutionOwner,
    RefreshStateError,
    state_from_dict,
    state_to_dict,
)
from scripts.refresh_state_store import RefreshStateConflict, RefreshStateStore
from test_refresh_raw_preparation import environment
from test_refresh_state import candidate, pointer, references


@pytest.fixture
def clock(monkeypatch):
    now = [1_800_000_000]
    monkeypatch.setattr(auth, "time", SimpleNamespace(time=lambda: now[0]))
    return now


@pytest.fixture
def policy():
    return auth.RefreshAuthorizationPolicy(
        enabled=True,
        account_id="123456789012",
        role_name="TestRefreshRole",
        raw_bucket="raw-bucket",
        serving_bucket="test-serving",
        min_start_interval_seconds=86400,
        run_timeout_seconds=3600,
    )


@pytest.fixture
def aws(policy):
    session = Mock()
    session.region_name = auth.REGION
    sts = Mock()
    sts.get_caller_identity.return_value = {
        "Account": policy.account_id,
        "Arn": f"arn:aws:sts::{policy.account_id}:assumed-role/{policy.role_name}/test-session",
    }
    s3 = Mock()
    session.client.side_effect = lambda name, **kwargs: {"sts": sts, "s3": s3}[name]
    return session, sts, s3


@pytest.fixture
def store(tmp_path):
    result = RefreshStateStore(tmp_path / "refresh")
    result.initialize()
    result.begin_candidate(candidate(), expected_revision=0)
    return result


def admit(store, policy, aws, **overrides):
    args = {
        "candidate_id": store.load().pending.candidate_id,
        "raw_bucket": policy.raw_bucket,
        "serving_bucket": policy.serving_bucket,
        **overrides,
    }
    return auth.authorize_automatic_refresh(store, policy, aws[0], **args)


def check(store, policy, aws, receipt, **overrides):
    args = {
        "candidate_id": receipt.candidate_id,
        "run_id": receipt.run_id,
        "raw_bucket": policy.raw_bucket,
        "serving_bucket": policy.serving_bucket,
        **overrides,
    }
    return auth.require_automatic_refresh(store, policy, aws[0], **args)


def write_policy(path, policy):
    path.write_text(json.dumps({"schema_version": 1, **asdict(policy)}))
    return path


def test_policy_is_explicit_and_strict(tmp_path, policy):
    path = tmp_path / "policy.json"
    with pytest.raises(auth.AuthorizationDenied):
        auth.load_authorization_policy(path)
    write_policy(path, policy)
    assert auth.load_authorization_policy(path) == policy
    for changes in (
        {"enabled": "true"},
        {"account_id": 123456789012},
        {"role_name": "role/path"},
        {"raw_bucket": "A"},
        {"min_start_interval_seconds": 86399},
        {"run_timeout_seconds": True},
        {"run_timeout_seconds": 86401},
        {"schema_version": True},
        {"extra": "unexpected"},
    ):
        path.write_text(json.dumps({"schema_version": 1, **asdict(policy), **changes}))
        with pytest.raises(auth.AuthorizationDenied):
            auth.load_authorization_policy(path)
    write_policy(path, policy)
    path.write_text(
        path.read_text().replace('"enabled": true', '"enabled": false, "enabled": true')
    )
    with pytest.raises(auth.AuthorizationDenied, match="Duplicate"):
        auth.load_authorization_policy(path)


def test_no_change_does_not_contact_aws(tmp_path, policy, aws):
    idle = RefreshStateStore(tmp_path / "idle")
    idle.initialize()
    with pytest.raises(auth.AuthorizationDenied, match="No matching"):
        auth.authorize_automatic_refresh(
            idle,
            policy,
            aws[0],
            candidate_id=candidate().candidate_id,
            raw_bucket=policy.raw_bucket,
            serving_bucket=policy.serving_bucket,
        )
    aws[0].client.assert_not_called()
    assert idle.load().revision == 0


@pytest.mark.parametrize(
    "reason", ["disabled", "region", "raw", "serving", "candidate"]
)
def test_scope_denied_before_aws(store, policy, aws, clock, reason):
    before = store.load()
    changes = {}
    if reason == "disabled":
        policy = replace(policy, enabled=False)
    elif reason == "region":
        aws[0].region_name = "us-east-1"
    elif reason == "raw":
        changes["raw_bucket"] = "other-raw"
    elif reason == "serving":
        changes["serving_bucket"] = "other-serving"
    else:
        changes["candidate_id"] = candidate(digest="b" * 64).candidate_id
    with pytest.raises(auth.AuthorizationDenied):
        admit(store, policy, aws, **changes)
    aws[0].client.assert_not_called()
    assert store.load() == before


@pytest.mark.parametrize(
    "arn",
    [
        "arn:aws:iam::123456789012:user/TestRefreshRole",
        "arn:aws:sts::123456789012:assumed-role/OtherRole/test-session",
        "arn:aws:sts::000000000000:assumed-role/TestRefreshRole/test-session",
        "arn:aws:sts::123456789012:assumed-role/TestRefreshRole/test-session/extra",
    ],
)
def test_wrong_role_denied(store, policy, aws, clock, arn):
    before = store.load()
    aws[1].get_caller_identity.return_value["Arn"] = arn
    with pytest.raises(auth.AuthorizationDenied, match="approved assumed role"):
        admit(store, policy, aws)
    aws[1].close.assert_called_once()
    assert store.load() == before


def test_admission_is_durable_and_idempotent(store, policy, aws, clock):
    previous = store.load()
    receipt = admit(store, policy, aws)
    after = store.load()
    assert after.revision == previous.revision + 1
    assert after.pending == previous.pending
    assert after.effective_owner == previous.effective_owner
    assert receipt.expires_at == clock[0] + 3600
    assert after.automatic_authorization == receipt
    assert state_to_dict(after)["schema_version"] == 4
    restarted = RefreshStateStore(store.directory)
    clock[0] += 60
    assert admit(restarted, policy, aws) == receipt
    assert check(restarted, policy, aws, receipt) == receipt
    assert restarted.load() == after


def test_expiry_policy_change_and_clock_rollback(store, policy, aws, clock):
    receipt = admit(store, policy, aws)
    before = store.load()
    with pytest.raises(auth.AuthorizationDenied, match="policy changed"):
        check(store, replace(policy, run_timeout_seconds=7200), aws, receipt)
    with pytest.raises(auth.AuthorizationDenied, match="Missing exact"):
        check(store, policy, aws, receipt, run_id="different")
    clock[0] = receipt.admitted_at - 1
    with pytest.raises(auth.AuthorizationDenied, match="clock moved backwards"):
        check(store, policy, aws, receipt)
    clock[0] = receipt.expires_at
    with pytest.raises(auth.AuthorizationDenied, match="expired"):
        admit(store, policy, aws)
    with pytest.raises(auth.AuthorizationDenied, match="expired"):
        check(store, policy, aws, receipt)
    assert store.load() == before


def test_cas_conflict_during_identity_check(store, policy, aws, clock):
    identity = aws[1].get_caller_identity.return_value

    def change_state():
        state = store.load()
        store.record_raw_reference(
            state.pending.candidate_id,
            references(state.pending.candidate)[0],
            expected_revision=state.revision,
        )
        return identity

    aws[1].get_caller_identity.side_effect = change_state
    with pytest.raises(RefreshStateConflict, match="Stale"):
        admit(store, policy, aws)
    assert store.load().automatic_authorization is None


def pin_all(store):
    state = store.load()
    for ref in references(state.pending.candidate):
        state = store.record_raw_reference(
            state.pending.candidate_id, ref, expected_revision=state.revision
        )
    return state


def test_no_automatic_adoption_of_manual_run(store, policy, aws, clock):
    state = pin_all(store)
    store.bind_execution(
        state.pending.candidate_id,
        dag_id=DAG_ID,
        run_id="manual",
        expected_revision=state.revision,
    )
    with pytest.raises(auth.AuthorizationDenied, match="already bound"):
        admit(store, policy, aws)
    aws[0].client.assert_not_called()


def test_authorized_run_identity_and_post_expiry_recovery(store, policy, aws, clock):
    receipt = admit(store, policy, aws)
    state = pin_all(store)
    for dag_id, run_id in ((DAG_ID, "wrong"), ("wrong", receipt.run_id)):
        with pytest.raises(RefreshStateConflict, match="reserved another run"):
            store.bind_execution(
                receipt.candidate_id,
                dag_id=dag_id,
                run_id=run_id,
                expected_revision=state.revision,
            )
    state = store.bind_execution(
        receipt.candidate_id,
        dag_id=DAG_ID,
        run_id=receipt.run_id,
        expected_revision=state.revision,
    )
    clock[0] = receipt.expires_at
    with pytest.raises(auth.AuthorizationDenied, match="expired"):
        check(store, policy, aws, receipt)
    # Expiry must not prevent recording verified delivery or safe reconciliation.
    delivery = DeliveryIdentity.from_active_pointer(pointer(state.pending.execution))
    state = store.bind_expected_delivery(
        receipt.candidate_id, delivery, expected_revision=state.revision
    )
    evidence = VerifiedDeliveryEvidence(
        receipt.candidate_id,
        state.pending.raw_references,
        state.pending.execution,
        delivery,
    )
    state = store.commit_verified_delivery(
        receipt.candidate_id, evidence, expected_revision=state.revision
    )
    # Simulate the already-tested verified ACK/owner-release boundary.
    state = store._release_reconciled_owner(
        ExecutionOwner.refresh(receipt.candidate_id), expected_revision=state.revision
    )
    assert state.automatic_authorization == receipt
    assert state.effective_owner is None
    assert state_from_dict(state_to_dict(state)) == state
    newer = candidate(digest="b" * 64)
    state = store.begin_candidate(newer, expected_revision=state.revision)
    with pytest.raises(auth.AuthorizationDenied, match="frequency limit"):
        admit(store, policy, aws)
    clock[0] = receipt.next_admission_at
    next_receipt = admit(store, policy, aws)
    assert next_receipt.candidate_id == newer.candidate_id
    assert next_receipt.admitted_at == receipt.next_admission_at


def test_invalid_receipt_state_fails_closed(store, policy, aws, clock):
    receipt = admit(store, policy, aws)
    state = state_to_dict(store.load())
    state["automatic_authorization"]["expires_at"] = receipt.admitted_at
    with pytest.raises(RefreshStateError, match="time bounds"):
        state_from_dict(state)


def test_automatic_raw_reloads_revoked_policy_before_write(
    environment, policy, aws, clock, tmp_path
):
    store, approval, downloader, ingestion, _ = environment
    policy = replace(policy, raw_bucket=approval.bucket)
    receipt = admit(store, policy, aws)
    path = write_policy(tmp_path / "policy.json", policy)
    download = downloader.side_effect

    def revoke_during_download(*args, **kwargs):
        staged = download(*args, **kwargs)
        write_policy(path, replace(policy, enabled=False))
        return staged

    downloader.side_effect = revoke_during_download
    with pytest.raises(auth.AuthorizationDenied, match="disabled"):
        auth.prepare_automatic_raw_revisions(
            store,
            path,
            aws[0],
            Mock(),
            candidate_id=receipt.candidate_id,
            run_id=receipt.run_id,
            raw_bucket=policy.raw_bucket,
            serving_bucket=policy.serving_bucket,
            staging_directory=tmp_path / "automatic-staging",
        )
    ingestion.assert_not_called()
    aws[2].close.assert_called_once()
    assert store.load().automatic_authorization == receipt
    assert not store.load().pending.raw_references


def test_automatic_raw_preserves_pin_if_expired_during_ingestion(
    environment, policy, aws, clock, tmp_path
):
    store, approval, downloader, ingestion, _ = environment
    policy = replace(policy, raw_bucket=approval.bucket)
    receipt = admit(store, policy, aws)
    path = write_policy(tmp_path / "policy.json", policy)
    ingest = ingestion.side_effect

    def expire_during_write(*args, **kwargs):
        result = ingest(*args, **kwargs)
        clock[0] = receipt.expires_at
        return result

    ingestion.side_effect = expire_during_write
    with pytest.raises(auth.AuthorizationDenied, match="expired"):
        auth.prepare_automatic_raw_revisions(
            store,
            path,
            aws[0],
            Mock(),
            candidate_id=receipt.candidate_id,
            run_id=receipt.run_id,
            raw_bucket=policy.raw_bucket,
            serving_bucket=policy.serving_bucket,
            staging_directory=tmp_path / "automatic-staging",
        )
    ingestion.assert_called_once()
    assert ingestion.call_args.args[0] is aws[2]
    assert len(store.load().pending.raw_references) == 1
    assert store.load().pending.execution is None


def test_automatic_raw_success(environment, policy, aws, clock, tmp_path):
    store, approval, downloader, ingestion, _ = environment
    policy = replace(policy, raw_bucket=approval.bucket)
    receipt = admit(store, policy, aws)
    path = write_policy(tmp_path / "policy.json", policy)
    state = auth.prepare_automatic_raw_revisions(
        store,
        path,
        aws[0],
        Mock(),
        candidate_id=receipt.candidate_id,
        run_id=receipt.run_id,
        raw_bucket=policy.raw_bucket,
        serving_bucket=policy.serving_bucket,
        staging_directory=tmp_path / "automatic-staging",
    )
    assert state.pending.execution.run_id == receipt.run_id
    assert state.automatic_authorization == receipt
    assert state.pending.raw_ready
    assert downloader.call_count == ingestion.call_count == 4
    aws[2].close.assert_called_once()


def test_legacy_raw_entry_cannot_bypass_automatic_gate(environment, policy, aws, clock):
    from scripts.refresh_raw_preparation import (
        PreparationApproval,
        prepare_raw_revisions,
    )

    store, approval, downloader, ingestion, run = environment
    policy = replace(policy, raw_bucket=approval.bucket)
    receipt = admit(store, policy, aws)
    with pytest.raises(RefreshStateError, match="requires its policy gate"):
        prepare_raw_revisions(
            store,
            Mock(),
            Mock(),
            approval=PreparationApproval(
                receipt.candidate_id, approval.bucket, receipt.run_id
            ),
        )
    with pytest.raises(RefreshStateError, match="requires its policy gate"):
        run()
    downloader.assert_not_called()
    ingestion.assert_not_called()


def test_automatic_raw_receipt_is_not_compute_permission(store, policy, aws, clock):
    from scripts.refresh_execution import CONF_KEY, bound_pending

    receipt = admit(store, policy, aws)
    state = pin_all(store)
    store.bind_execution(
        receipt.candidate_id,
        dag_id=DAG_ID,
        run_id=receipt.run_id,
        expected_revision=state.revision,
    )
    with pytest.raises(RefreshStateError, match="compute authorization is not wired"):
        bound_pending(
            store,
            dag_id=DAG_ID,
            run_id=receipt.run_id,
            conf={CONF_KEY: receipt.candidate_id},
        )
