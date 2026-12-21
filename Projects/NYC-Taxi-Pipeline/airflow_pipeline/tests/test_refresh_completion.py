"""B4 failure/replay tests with real durable state; no AWS, SSH or Terraform."""

import copy
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from scripts import refresh_completion as completion
from scripts import refresh_redshift_cleanup as cleanup
from scripts import refresh_redshift_infrastructure as infra
from scripts import serving_cache_activation as activation
from scripts import serving_cache_contract
from scripts.refresh_state import DeliveryIdentity, RefreshStateError
from scripts.run_evidence import (
    REDSHIFT_PHASES,
    load_durable_run_evidence,
    record_redshift_checkpoint,
    record_redshift_lifecycle,
)
from test_refresh_redshift_b3 import setup, store, policy, aws, clock, BUCKET, UUID
from test_refresh_execution import staged_manifest
from test_refresh_state import pointer


def inventory():
    values = {address: {"id": address} for address in infra.ADDRESSES}
    for address, kind in (
        (cleanup.WG_ADDRESS, "workgroup"),
        (cleanup.NS_ADDRESS, "namespace"),
    ):
        values[address][
            "arn"
        ] = f"arn:aws:redshift-serverless:{infra.REGION}:{infra.ACCOUNT}:{kind}/{UUID}"
    return values


def checkpoint_attempt(setup, *, through="CERTIFIED"):
    store, result, args, lineage = setup
    receipt = store.load().automatic_authorization
    release = lineage["gold_release_id"]
    resources = inventory()
    payloads = {
        "STARTED": {
            "candidate_id": result["candidate_id"],
            "release_id": release,
            "policy_sha256": receipt.policy_sha256,
        },
        "STAGED": {"bucket": BUCKET, "release_id": release},
        "PROVISION_INTENT": {
            "account": infra.ACCOUNT,
            "region": infra.REGION,
            "release_id": release,
            "namespace": infra.NAMESPACE,
            "workgroup": infra.WORKGROUP,
            "plan_sha256": "a" * 64,
        },
        "PROVISIONED": {
            "resources": resources,
            "workgroup_arn": resources[cleanup.WG_ADDRESS]["arn"],
            "namespace_arn": resources[cleanup.NS_ADDRESS]["arn"],
        },
        "CERTIFIED": {
            "manifest_json": json.dumps(staged_manifest(lineage)),
            "publication": {"status": "PUBLISHED_VERIFIED"},
            "reconciliation": {"status": "RECONCILED"},
        },
    }
    for phase in REDSHIFT_PHASES:
        record_redshift_checkpoint(
            result["run_id"],
            completion.DAG_ID,
            phase,
            payloads.get(phase, {}),
            directory=args["directory"],
        )
        if phase == through:
            break
    return {
        "candidate_id": result["candidate_id"],
        "release_id": release,
        "resources": resources,
    }


def lifecycle(setup, field, payload):
    _, result, args, _ = setup
    record_redshift_lifecycle(
        result["run_id"], completion.DAG_ID, field, payload, directory=args["directory"]
    )


def durable(setup):
    _, result, args, _ = setup
    return load_durable_run_evidence(
        result["run_id"], dag_id=completion.DAG_ID, directory=args["directory"]
    )


def discovery(setup):
    store, result, _, _ = setup
    return {
        "action": "PENDING_EXISTS" if store.load().pending else "RECOVERY_REQUIRED",
        "candidate_id": result["candidate_id"],
    }


def finish(setup, **kwargs):
    store, result, args, _ = setup
    return completion.finish_refresh(store, result, **args, **kwargs)


def test_no_change_does_not_read_state_or_invoke_adapters():
    store = Mock()
    assert completion.recovery_request(store, {"action": "NO_CHANGE"}) is None
    assert completion.certify_refresh(store, {"action": "SKIP"}) == {"action": "SKIP"}
    assert completion.finish_refresh(store, {"action": "SKIP"}, upstream_ok=True) == {
        "action": "SKIP"
    }
    store.load.assert_not_called()


@pytest.mark.parametrize("failure", ["PUBLISH", "ACK", "NONE"])
def test_certified_delivery_recovery_and_release(setup, monkeypatch, failure):
    store, result, args, _ = setup
    proof = checkpoint_attempt(setup)
    expected = DeliveryIdentity.from_active_pointer(
        pointer(store.load().pending.execution)
    )
    monkeypatch.setattr(serving_cache_contract, "validate_certified_release", Mock())
    monkeypatch.setattr(
        activation, "_pointer", Mock(return_value=expected.as_active_pointer())
    )
    transport = Mock()
    transport.publish.return_value = expected
    transport.acknowledge.return_value = expected

    def stop_owned(*a, **k):
        lifecycle(setup, "cleanup_intent", proof)
        lifecycle(setup, "cleanup_verified", proof)
        return proof

    stop = Mock(side_effect=stop_owned)
    if failure == "PUBLISH":
        transport.publish.side_effect = [OSError("lost publish"), expected]
    if failure == "ACK":
        transport.acknowledge.side_effect = [OSError("lost ACK"), expected, expected]

    if failure != "NONE":
        with pytest.raises(OSError):
            finish(setup, upstream_ok=True, transport=transport, cleanup=stop)
        assert store.load().effective_owner is not None
        assert (store.load().committed is not None) == (failure == "ACK")
        if failure == "PUBLISH":
            assert store.load().pending.expected_delivery == expected
        recover = completion.recovery_request(
            store, discovery(setup), directory=args["directory"]
        )
        assert recover["action"] == "RECOVER_PUBLICATION"
        new_compute = Mock()
        assert completion.certify_refresh(
            store, recover, directory=args["directory"], publication=new_compute
        ) == {"action": "RECOVERY"}
        new_compute.assert_not_called()
    completed = finish(setup, upstream_ok=True, transport=transport, cleanup=stop)
    assert completed["action"] == "COMPLETED"
    assert store.load().committed.delivery == expected
    assert store.load().effective_owner is None
    assert transport.publish.call_count == (2 if failure == "PUBLISH" else 1)
    # Lost task response after releasing ownership: no second destroy or publish.
    before = stop.call_count
    transport.acknowledge.side_effect = None
    assert (
        finish(setup, upstream_ok=True, transport=transport, cleanup=stop) == completed
    )
    assert stop.call_count == before


def test_upstream_failure_cleanup_leaf_does_not_deliver(setup):
    store, _, _, _ = setup
    proof = checkpoint_attempt(setup, through="PROVISIONED")
    transport = Mock()
    stop = Mock(return_value=proof)
    with pytest.raises(RefreshStateError, match="Upstream failure"):
        finish(setup, upstream_ok=False, transport=transport, cleanup=stop)
    stop.assert_called_once()
    transport.publish.assert_not_called()
    assert store.load().effective_owner is not None and store.load().committed is None


def test_cleanup_return_alone_is_not_durable_proof(setup):
    store, _, _, _ = setup
    proof = checkpoint_attempt(setup)
    transport = Mock()
    with pytest.raises(RefreshStateError, match="durably verified"):
        finish(
            setup,
            upstream_ok=True,
            transport=transport,
            cleanup=Mock(return_value=proof),
        )
    transport.publish.assert_not_called()
    assert store.load().effective_owner is not None


def test_hard_interruption_does_not_adopt_resources(setup, monkeypatch):
    store, _, args, _ = setup
    checkpoint_attempt(setup, through="PROVISIONED")
    import boto3

    factory = Mock()
    monkeypatch.setattr(boto3, "Session", factory)
    with pytest.raises(RuntimeError, match="may still be active"):
        cleanup.cleanup_stack(
            store, store.load(), durable(setup), directory=args["directory"]
        )
    factory.assert_not_called()


def destroy_plan(current):
    return {
        "prior_state": {
            "values": {
                "root_module": {
                    "resources": [
                        {"mode": "managed", "address": address, "values": identity}
                        for address, identity in current.items()
                    ]
                }
            }
        },
        "resource_changes": [
            {
                "mode": "managed",
                "address": address,
                "change": {"actions": ["delete"], "before": identity, "after": None},
            }
            for address, identity in current.items()
        ],
    }


@pytest.mark.parametrize(
    "case",
    ["create", "replace", "unowned", "different", "drift", "missing", "other_state"],
)
def test_destroy_plan_rejects_non_owned_changes(case):
    owned = inventory()
    plan = destroy_plan(copy.deepcopy(owned))
    change = plan["resource_changes"][0]
    if case == "create":
        change["change"]["actions"] = ["create"]
    elif case == "replace":
        change["change"]["actions"] = ["delete", "create"]
    elif case == "unowned":
        change["address"] = "aws_s3_bucket.raw"
    elif case == "different":
        change["change"]["before"]["id"] = "replacement"
    elif case == "drift":
        plan["resource_drift"] = [{"address": "unknown"}]
    elif case == "missing":
        plan["resource_changes"].pop()
    else:
        plan["prior_state"]["values"]["root_module"]["resources"].pop()
    with pytest.raises(RuntimeError):
        cleanup.verify_destroy_plan(plan, owned)


def test_destroy_verified_after_expiry_and_replay(setup, monkeypatch, clock):
    store, _, args, _ = setup
    proof = checkpoint_attempt(setup)
    clock[0] += 7200
    current = proof["resources"]
    # Real durable lifecycle with only external adapters substituted.
    import boto3

    factory = Mock(return_value=Mock())
    monkeypatch.setattr(boto3, "Session", factory)
    monkeypatch.setenv("NYC_V2_SOURCE_ROLE", "NYCV2RefreshSourceRole")
    monkeypatch.setattr(cleanup, "_identity", Mock())
    monkeypatch.setattr(cleanup, "_check_quiescence", Mock())
    monkeypatch.setattr(cleanup, "verify_stack_absent", Mock())
    monkeypatch.setattr(cleanup, "_verify_known_network_absent", Mock())
    tf = Mock()
    tf.inventory.side_effect = [current, {}]

    def tf_factory(module, *, gate, directory):
        def call(*args):
            gate()
            if args[0] == "plan":
                assert "-destroy" in args
                (Path(directory) / "approved.tfplan").write_bytes(b"destroy only")
            if args[0] == "show":
                return json.dumps(destroy_plan(current)).encode()
            return b""

        tf.call.side_effect = call
        return tf

    monkeypatch.setattr(cleanup, "Terraform", tf_factory)

    def verify_intent_before_apply(digest):
        assert durable(setup)["redshift_lifecycle"]["cleanup_intent"] == proof
        assert "cleanup_verified" not in durable(setup)["redshift_lifecycle"]

    tf.apply.side_effect = verify_intent_before_apply
    assert (
        cleanup.cleanup_stack(
            store, store.load(), durable(setup), directory=args["directory"]
        )
        == proof
    )
    tf.apply.assert_called_once()
    assert durable(setup)["redshift_lifecycle"]["cleanup_verified"] == proof
    factory.reset_mock()
    assert (
        cleanup.cleanup_stack(
            store, store.load(), durable(setup), directory=args["directory"]
        )
        == proof
    )
    factory.assert_not_called()


def test_unknown_partial_inventory_blocks_destroy(setup, monkeypatch):
    store, result, args, _ = setup
    checkpoint_attempt(setup, through="PROVISION_INTENT")
    lifecycle(
        setup,
        "publication_closed",
        {"candidate_id": result["candidate_id"], "outcome": "FAILED"},
    )
    import boto3

    monkeypatch.setattr(boto3, "Session", Mock(return_value=Mock()))
    monkeypatch.setenv("NYC_V2_SOURCE_ROLE", "NYCV2RefreshSourceRole")
    monkeypatch.setattr(cleanup, "_identity", Mock())
    tf = Mock()
    tf.inventory.return_value = inventory()
    monkeypatch.setattr(cleanup, "Terraform", Mock(return_value=tf))
    with pytest.raises(RuntimeError, match="unowned"):
        cleanup.cleanup_stack(
            store, store.load(), durable(setup), directory=args["directory"]
        )
    tf.apply.assert_not_called()


def test_active_sql_blocks_destroy():
    session = Mock()
    session.client.return_value.list_statements.return_value = {
        "Statements": [{"Id": "active"}]
    }
    with pytest.raises(RuntimeError, match="Active SQL"):
        cleanup._no_active_statements(session, Mock())
