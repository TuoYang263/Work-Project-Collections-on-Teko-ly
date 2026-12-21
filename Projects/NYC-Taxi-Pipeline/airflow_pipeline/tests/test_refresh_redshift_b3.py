"""B3 orchestration and infrastructure safety regression, no live cloud."""

import copy
import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import refresh_redshift_infrastructure as infra
from scripts import refresh_redshift_publication as pub
from scripts import refresh_authorization as auth
from scripts.run_evidence import (
    REDSHIFT_PHASES,
    load_run_evidence,
    record_redshift_checkpoint,
)
from test_refresh_authorization import aws, clock, store, write_policy
from test_refresh_runtime import child, reserved
from test_refresh_execution import publish_receipt, staged_manifest

BUCKET = "test-serving"
RELEASE = "airflow-demo-001"
UUID = "12345678-4321-4321-4321-210987654321"


@pytest.fixture
def policy():
    return auth.RefreshAuthorizationPolicy(
        True, infra.ACCOUNT, "NYCV2RuntimeRole", "raw-bucket", BUCKET, 86400, 3600
    )


def plan(workgroup_id=None):
    vals = {address: {} for address in infra.ADDRESSES}
    vals["aws_redshiftserverless_workgroup.serving"] = {
        "workgroup_name": infra.WORKGROUP,
        "base_capacity": 4,
        "max_capacity": 4,
        "publicly_accessible": False,
        "enhanced_vpc_routing": True,
    }
    vals["aws_redshiftserverless_namespace.serving"] = {
        "namespace_name": infra.NAMESPACE,
        "db_name": "nyc_v2",
        "manage_admin_password": True,
    }
    vals["aws_redshiftserverless_usage_limit.serving_daily"] = {
        "period": "daily",
        "amount": 2,
        "usage_type": "serverless-compute",
        "breach_action": "deactivate",
    }
    trust = {"Statement": [{"Sid": "AllowRedshiftAssumeRole"}]}
    if workgroup_id:
        trust["Statement"].append(
            {
                "Sid": "AllowApprovedServerlessDatabaseUser",
                "Condition": {
                    "StringEquals": {
                        "sts:ExternalId": f"arn:aws:redshift:{infra.REGION}:{infra.ACCOUNT}:dbuser:serverless-{infra.ACCOUNT}-{workgroup_id}/IAMR:NYCV2RuntimeRole"
                    }
                },
            }
        )
    vals[infra.ROLE_ADDRESS] = {
        "name": infra.COPY_ROLE,
        "permissions_boundary": f"arn:aws:iam::{infra.ACCOUNT}:policy/NYCV2RedshiftCopyBoundary",
        "assume_role_policy": json.dumps(trust),
    }
    for i, az in enumerate(infra.AZS):
        vals[f'aws_subnet.redshift_private["{az}"]'] = {
            "vpc_id": infra.VPC,
            "availability_zone": az,
            "cidr_block": f"172.31.{48+i}.0/24",
            "map_public_ip_on_launch": False,
        }
    policy_doc = json.dumps(
        {
            "Statement": [
                {
                    "Effect": "Allow",
                    "Action": "s3:GetObject",
                    "Resource": f"arn:aws:s3:::{BUCKET}/serving/releases/{RELEASE}/*",
                },
                {
                    "Effect": "Allow",
                    "Action": ["s3:ListBucket"],
                    "Resource": f"arn:aws:s3:::{BUCKET}",
                },
            ]
        }
    )
    vals["aws_vpc_endpoint.redshift_s3"] = {
        "vpc_id": infra.VPC,
        "service_name": f"com.amazonaws.{infra.REGION}.s3",
        "vpc_endpoint_type": "Gateway",
        "policy": policy_doc,
    }
    vals["aws_iam_role_policy.redshift_copy_s3"] = {"policy": policy_doc}
    changes = []
    for address, val in vals.items():
        before = copy.deepcopy(val) if workgroup_id else None
        actions = ["create"] if not workgroup_id else ["no-op"]
        if workgroup_id and address == infra.ROLE_ADDRESS:
            before["assume_role_policy"] = json.dumps(
                {"Statement": [{"Sid": "AllowRedshiftAssumeRole"}]}
            )
            actions = ["update"]
        changes.append(
            {
                "mode": "managed",
                "address": address,
                "change": {
                    "before": before,
                    "after": val,
                    "actions": actions,
                },
            }
        )
    return {"resource_changes": changes}


def change(value, address):
    return next(
        r["change"] for r in value["resource_changes"] if r["address"] == address
    )


@pytest.mark.parametrize("workgroup_id", [None, UUID])
def test_exact_two_terraform_plans(workgroup_id):
    assert len(infra.ADDRESSES) == 15
    infra.verify_plan(
        plan(workgroup_id), bucket=BUCKET, release_id=RELEASE, workgroup_id=workgroup_id
    )


@pytest.mark.parametrize(
    "case",
    [
        "unknown-resource",
        "missing-resource",
        "replace",
        "drift",
        "public",
        "capacity",
        "limit",
        "foreign-bucket",
        "wrong-vpc",
        "wrong-release",
        "import",
        "delete",
    ],
)
def test_unsafe_terraform_plan_fails_closed(case):
    value = plan()
    wg = change(value, "aws_redshiftserverless_workgroup.serving")
    if case == "unknown-resource":
        value["resource_changes"].append(
            {"mode": "managed", "address": "aws_s3_bucket.raw"}
        )
    elif case == "missing-resource":
        value["resource_changes"].pop()
    elif case == "replace":
        wg["actions"] = ["delete", "create"]
    elif case == "drift":
        value["resource_drift"] = [{"address": "changed"}]
    elif case == "public":
        wg["after"]["publicly_accessible"] = True
    elif case == "capacity":
        wg["after"]["max_capacity"] = 8
    elif case == "limit":
        change(value, "aws_redshiftserverless_usage_limit.serving_daily")["after"][
            "amount"
        ] = 10
    elif case == "foreign-bucket":
        change(value, "aws_iam_role_policy.redshift_copy_s3")["after"]["policy"] = (
            change(value, "aws_iam_role_policy.redshift_copy_s3")["after"][
                "policy"
            ].replace(BUCKET, "other")
        )
    elif case == "wrong-vpc":
        change(value, "aws_vpc_endpoint.redshift_s3")["after"]["vpc_id"] = "other"
    elif case == "wrong-release":
        change(value, "aws_vpc_endpoint.redshift_s3")["after"]["policy"] = change(
            value, "aws_vpc_endpoint.redshift_s3"
        )["after"]["policy"].replace(RELEASE, "unrelated-release")
    elif case == "import":
        wg["importing"] = {"id": "existing"}
    elif case == "delete":
        wg["actions"] = ["delete"]
    with pytest.raises(RuntimeError):
        infra.verify_plan(value, bucket=BUCKET, release_id=RELEASE)


def test_second_plan_cannot_modify_other_attributes():
    value = plan(UUID)
    change(value, infra.ROLE_ADDRESS)["after"]["description"] = "unexpected"
    with pytest.raises(RuntimeError, match="more than COPY trust"):
        infra.verify_plan(value, bucket=BUCKET, release_id=RELEASE, workgroup_id=UUID)


def test_second_plan_wrong_workgroup_rejected():
    with pytest.raises(RuntimeError, match="COPY trust"):
        infra.verify_plan(
            plan(UUID),
            bucket=BUCKET,
            release_id=RELEASE,
            workgroup_id="87654321-4321-4321-4321-210987654321",
        )


def test_reviewed_module_digest(tmp_path):
    module = Path(__file__).resolve().parents[2] / "infra/redshift_serverless"
    working = tmp_path / "work"
    working.mkdir()
    infra.Terraform(module, gate=Mock(), directory=working)
    (working / "backend.tf").write_text("different backend")
    second = tmp_path / "second"
    second.mkdir()
    with pytest.raises(RuntimeError, match="reviewed stack"):
        infra.Terraform(working, gate=Mock(), directory=second)


@pytest.fixture
def setup(store, policy, aws, clock, tmp_path, monkeypatch):
    receipt, pending = reserved(store, policy, aws)
    evidence = tmp_path / "evidence"
    lineage = publish_receipt(pending, tmp_path, evidence)
    result = {
        "action": "MONITOR",
        "candidate_id": receipt.candidate_id,
        "run_id": receipt.run_id,
    }
    monkeypatch.setenv("NYC_V2_REDSHIFT_RUNTIME_ENABLED", "true")
    monkeypatch.setenv("NYC_V2_REDSHIFT_MODULE_PATH", str(tmp_path))
    monkeypatch.setenv(
        "NYC_V2_REFRESH_POLICY_PATH",
        str(write_policy(tmp_path / "policy.json", policy)),
    )
    monkeypatch.setenv("NYC_V2_RAW_BUCKET", policy.raw_bucket)
    monkeypatch.setenv("NYC_V2_SERVING_BUCKET", policy.serving_bucket)
    monkeypatch.setattr(auth, "runtime_aws_session", Mock(return_value=aws[0]))
    args = {
        "directory": evidence,
        "base_dir": tmp_path,
        "lookup": Mock(
            return_value=child(receipt.candidate_id, receipt.run_id, "success")
        ),
    }
    return store, result, args, lineage


def checkpoints(setup):
    _, result, args, _ = setup
    record = load_run_evidence(
        result["run_id"], dag_id=pub.DAG_ID, directory=args["directory"]
    )
    assert record["status"] == "SUCCEEDED"
    return record.get("redshift_checkpoints", {})


def test_no_change_does_not_read_state_or_aws(monkeypatch):
    store = Mock()
    factory = Mock()
    monkeypatch.setattr(auth, "runtime_aws_session", factory)
    assert pub.run_publication(store, {"action": "SKIP"}) == {"action": "SKIP"}
    store.load.assert_not_called()
    factory.assert_not_called()


def test_b4_interlock_even_when_env_enabled(setup):
    store, result, args, _ = setup
    with pytest.raises(RuntimeError, match="B4 cleanup"):
        pub.run_publication(store, result, **args)
    assert not checkpoints(setup)
    auth.runtime_aws_session.assert_not_called()


def test_wrong_child_cannot_start(setup):
    store, result, args, _ = setup
    args["lookup"].return_value.state = "failed"
    with pytest.raises(RuntimeError, match="successful terminal"):
        pub.run_publication(store, result, cleanup_ready=True, **args)
    assert not checkpoints(setup)
    auth.runtime_aws_session.assert_not_called()


def test_duplicate_launch_has_only_one_owner(setup):
    _, result, args, _ = setup

    def claim(_):
        try:
            record_redshift_checkpoint(
                result["run_id"], pub.DAG_ID, "STARTED", {}, directory=args["directory"]
            )
            return True
        except (RuntimeError, BlockingIOError):
            return False

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert sum(pool.map(claim, range(16))) == 1
    assert list(checkpoints(setup)) == ["STARTED"]


def test_out_of_order_checkpoint(setup):
    _, result, args, _ = setup
    with pytest.raises(RuntimeError, match="checkpoint unresolved"):
        record_redshift_checkpoint(
            result["run_id"], pub.DAG_ID, "CERTIFIED", {}, directory=args["directory"]
        )


def test_incomplete_attempt_never_relaunches(setup, monkeypatch):
    store, result, args, _ = setup
    stage = Mock(side_effect=RuntimeError("simulated partial stage"))
    monkeypatch.setattr(pub, "_stage", stage)
    with pytest.raises(RuntimeError, match="partial stage"):
        pub.run_publication(store, result, cleanup_ready=True, **args)
    assert list(checkpoints(setup)) == ["STARTED"]
    with pytest.raises(RuntimeError, match="Interrupted B3"):
        pub.run_publication(store, result, cleanup_ready=True, **args)
    assert stage.call_count == 1


def test_expired_admission_stops_before_claim(setup, clock):
    store, result, args, _ = setup
    clock[0] += 3601
    with pytest.raises(auth.AuthorizationDenied):
        pub.run_publication(store, result, cleanup_ready=True, **args)
    assert not checkpoints(setup)


def test_full_b3_order_certificate_and_read_only_replay(setup, monkeypatch, clock):
    store, result, args, lineage = setup
    manifest = json.dumps(staged_manifest(lineage)).encode()
    prepared = {"manifest_bytes": manifest}
    release = (
        args["base_dir"] / "data/delta/serving_exports" / lineage["gold_release_id"]
    )
    contract = {"release_id": lineage["gold_release_id"], "bucket": BUCKET}
    target, deployment = object(), {}
    stage = Mock(return_value=(release, contract, prepared))
    monkeypatch.setattr(pub, "_stage", stage)

    def provision(**kw):
        for phase in ("PROVISION_INTENT", "PROVISIONED", "TRUST_BOUND"):
            kw["checkpoint"](phase, {})
        return target, deployment

    monkeypatch.setattr(pub, "provision", provision)
    monkeypatch.setattr(
        pub, "bootstrap", Mock(return_value={"verification_statement_id": "verified"})
    )

    def publish(*args):
        args[-1]("RECONCILED", {"reconciliation": {"status": "RECONCILED"}})
        return {"status": "RECONCILED"}, {"status": "PUBLISHED_VERIFIED"}

    monkeypatch.setattr(pub, "_publish", publish)
    certificate = Mock()
    monkeypatch.setattr(pub, "validate_certified_release", certificate)
    import boto3

    monkeypatch.setattr(boto3, "Session", Mock(return_value=object()))
    ret = pub.run_publication(store, result, cleanup_ready=True, **args)
    assert ret["action"] == "CERTIFIED"
    assert set(checkpoints(setup)) == set(REDSHIFT_PHASES)
    assert (
        checkpoints(setup)["CERTIFIED"]["publication"]["status"] == "PUBLISHED_VERIFIED"
    )
    original_state = store.load()
    auth.runtime_aws_session.reset_mock()
    clock[0] += 7200
    assert pub.run_publication(store, result, **args) == ret
    assert stage.call_count == 1
    auth.runtime_aws_session.assert_not_called()
    assert store.load() == original_state
    assert certificate.call_count == 2


def test_active_manifest_different_from_lineage_is_rejected(setup):
    store, _, args, lineage = setup
    pending = store.load().pending
    path = pub._manifest_for_gold(pending, lineage, args["base_dir"])
    value = json.loads(path.read_bytes())
    value["table_versions"][next(iter(value["table_versions"]))] += 1
    path.write_text(json.dumps(value))
    with pytest.raises(RuntimeError, match="differs from actual run"):
        pub._manifest_for_gold(pending, lineage, args["base_dir"])


def test_bootstrap_query_no_admin_credential_value():
    receipt = SimpleNamespace(expires_at=time.time() + 60)
    gate = Mock(return_value=receipt)
    client = Mock()
    client.execute_statement.return_value = {"Id": "s"}
    client.describe_statement.return_value = {
        "Id": "s",
        "Status": "FINISHED",
        "HasResultSet": True,
    }
    client.get_statement_result.return_value = {"Records": [[{"longValue": 1}]]}
    target = SimpleNamespace(workgroup_arn="arn:workgroup", database="nyc_v2")
    assert pub._bootstrap_query(
        client, target, gate, ["SELECT 1"], secret="arn:secret", key="verify"
    ) == ("s", [[1]])
    assert client.execute_statement.call_args.kwargs["SecretArn"] == "arn:secret"


def test_bootstrap_query_failure_never_resubmits():
    gate = Mock(return_value=SimpleNamespace(expires_at=time.time() + 60))
    client = Mock()
    client.execute_statement.return_value = {"Id": "s"}
    client.describe_statement.return_value = {"Id": "s", "Status": "FAILED"}
    target = SimpleNamespace(workgroup_arn="arn:workgroup", database="nyc_v2")
    with pytest.raises(RuntimeError, match="Bootstrap SQL failed"):
        pub._bootstrap_query(client, target, gate, ["SELECT 1"], key="verify")
    assert client.execute_statement.call_count == 1


def test_bootstrap_exact_admin_and_runtime_identity(monkeypatch):
    from scripts.redshift_cloud_integration import ApprovedDeployment

    target = ApprovedDeployment(
        infra.WORKGROUP,
        f"arn:aws:redshift-serverless:{infra.REGION}:{infra.ACCOUNT}:workgroup/{UUID}",
        f"arn:aws:redshift-serverless:{infra.REGION}:{infra.ACCOUNT}:namespace/{UUID}",
        infra.JOURNAL,
        f"arn:aws:iam::{infra.ACCOUNT}:role/{infra.COPY_ROLE}",
        "nyc_v2",
    )
    from dataclasses import asdict

    redshift, admin_data, runtime_data = Mock(), Mock(), Mock()
    secret = f"arn:aws:secretsmanager:{infra.REGION}:{infra.ACCOUNT}:secret:managed"
    redshift.get_namespace.return_value = {
        "namespace": {
            "namespaceArn": target.namespace_arn,
            "adminPasswordSecretArn": secret,
            "adminUsername": "admin",
        }
    }
    deploy, runtime = Mock(), Mock()
    deploy.client.side_effect = lambda name, **_: {
        "redshift-serverless": redshift,
        "redshift-data": admin_data,
    }[name]
    runtime.client.return_value = runtime_data
    query = Mock(
        side_effect=[
            ("runtime", [[pub.RUNTIME_USER, "nyc_v2"]]),
            ("admin", [["admin", "nyc_v2"]]),
            ("grants", []),
            ("verified", [[1]]),
        ]
    )
    monkeypatch.setattr(pub, "_bootstrap_query", query)
    result = pub.bootstrap(runtime, deploy, target, asdict(target), Mock())
    assert result["verification_statement_id"] == "verified"
    assert query.call_args_list[0].args[0] is runtime_data
    assert query.call_args_list[1].kwargs["secret"] == secret
    assert query.call_args_list[2].kwargs["secret"] == secret
    assert "CASE WHEN" in query.call_args_list[3].args[3][0]
    assert "secret" not in query.call_args_list[3].kwargs
    query.reset_mock(side_effect=True)
    query.return_value = ("runtime", [["unexpected", "nyc_v2"]])
    with pytest.raises(RuntimeError, match="Wrong runtime database identity"):
        pub.bootstrap(runtime, deploy, target, asdict(target), Mock())
    assert query.call_count == 1


def test_provision_persists_intent_before_apply_and_checks_both_plans(monkeypatch):
    from botocore.exceptions import ClientError
    from scripts.redshift_cloud_integration import ApprovedDeployment
    import boto3

    target = ApprovedDeployment(
        infra.WORKGROUP,
        f"arn:aws:redshift-serverless:{infra.REGION}:{infra.ACCOUNT}:workgroup/{UUID}",
        f"arn:aws:redshift-serverless:{infra.REGION}:{infra.ACCOUNT}:namespace/{UUID}",
        infra.JOURNAL,
        f"arn:aws:iam::{infra.ACCOUNT}:role/{infra.COPY_ROLE}",
        "nyc_v2",
    )
    runtime, deploy, source = Mock(), Mock(), Mock()
    monkeypatch.setenv("NYC_V2_SOURCE_ROLE", "NYCV2RefreshSourceRole")
    source.region_name = infra.REGION
    source.client.return_value.get_caller_identity.return_value = {
        "Account": infra.ACCOUNT,
        "Arn": f"arn:aws:sts::{infra.ACCOUNT}:assumed-role/NYCV2RefreshSourceRole/test",
    }
    monkeypatch.setattr(boto3, "Session", Mock(return_value=source))
    sts, redshift, iam, ec2 = Mock(), Mock(), Mock(), Mock()
    sts.get_caller_identity.return_value = {
        "Account": infra.ACCOUNT,
        "Arn": f"arn:aws:sts::{infra.ACCOUNT}:assumed-role/NYCV2TerraformDeployRole/test",
    }

    def absent(code):
        return ClientError({"Error": {"Code": code}}, "Get")

    redshift.get_workgroup.side_effect = absent("ResourceNotFoundException")
    redshift.get_namespace.side_effect = absent("ResourceNotFoundException")
    iam.get_role.side_effect = absent("NoSuchEntity")
    ec2.get_paginator.return_value.paginate.return_value = []
    deploy.client.side_effect = lambda name, **_: {
        "sts": sts,
        "redshift-serverless": redshift,
        "iam": iam,
        "ec2": ec2,
    }[name]
    deployment = {"namespace_name": infra.NAMESPACE}
    monkeypatch.setattr(infra, "verify_deployment", Mock(return_value=deployment))
    import scripts.redshift_cloud_integration as integration

    monkeypatch.setattr(integration, "verify_identity", Mock())
    calls = []
    tf = Mock()
    tf.plan.side_effect = ["digest1", "digest2"]
    tf.apply.side_effect = lambda digest: calls.append(("apply", digest))
    tf.target.return_value = (target, {"release_id": RELEASE, "bucket": BUCKET})
    tf.inventory.return_value = {
        address: {"id": address} for address in infra.ADDRESSES
    }
    monkeypatch.setattr(infra, "Terraform", Mock(return_value=tf))
    result = infra.provision(
        runtime=runtime,
        deploy=deploy,
        gate=Mock(),
        bucket=BUCKET,
        release_id=RELEASE,
        checkpoint=lambda phase, _: calls.append(("checkpoint", phase)),
        module_path="ignored",
    )
    assert result == (target, deployment)
    assert calls == [
        ("checkpoint", "PROVISION_INTENT"),
        ("apply", "digest1"),
        ("checkpoint", "PROVISIONED"),
        ("apply", "digest2"),
        ("checkpoint", "TRUST_BOUND"),
    ]
    assert tf.plan.call_args_list[1].kwargs["workgroup_id"] == UUID
    # A failed saved-plan apply could be a stale-plan failure. Never adopt
    # another writer's inventory from that unsuccessful operation.
    tf.reset_mock()
    tf.plan.side_effect = ["digest1"]
    tf.apply.side_effect = RuntimeError("stale saved plan")
    checkpoint = Mock()
    with pytest.raises(RuntimeError, match="stale saved plan"):
        infra.provision(
            runtime=runtime,
            deploy=deploy,
            gate=Mock(),
            bucket=BUCKET,
            release_id=RELEASE,
            checkpoint=checkpoint,
            module_path="ignored",
        )
    assert [call.args[0] for call in checkpoint.call_args_list] == ["PROVISION_INTENT"]
    tf.inventory.assert_not_called()
    # Pre-existing/unknown resource blocks even a first plan.
    tf.reset_mock()
    redshift.get_workgroup.side_effect = None
    with pytest.raises(RuntimeError, match="Existing temporary infrastructure"):
        infra.provision(
            runtime=runtime,
            deploy=deploy,
            gate=Mock(),
            bucket=BUCKET,
            release_id=RELEASE,
            checkpoint=Mock(),
            module_path="ignored",
        )
    tf.plan.assert_not_called()
