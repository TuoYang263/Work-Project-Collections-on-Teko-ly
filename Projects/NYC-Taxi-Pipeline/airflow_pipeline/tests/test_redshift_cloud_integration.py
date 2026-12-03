"""Offline tests for cloud-native guarded integration."""

from dataclasses import replace
from unittest.mock import Mock, MagicMock

import pytest

from scripts import redshift_cloud_integration as integration

from scripts.redshift_sql_executor import ExecutionStopped

# Synthetic AWS account used exclusively for tests.

ACCOUNT = "123456789012"

REGION = "eu-central-1"

WORKGROUP_ARN = (
    f"arn:aws:redshift-serverless:{REGION}:"
    f"{ACCOUNT}:workgroup/"
    "12345678-1234-1234-1234-123456789012"
)

NAMESPACE_ARN = (
    f"arn:aws:redshift-serverless:{REGION}:"
    f"{ACCOUNT}:namespace/"
    "87654321-4321-4321-4321-210987654321"
)


@pytest.fixture
def target():

    return integration.ApprovedDeployment(
        workgroup_name="test-serving-wg",
        workgroup_arn=WORKGROUP_ARN,
        namespace_arn=NAMESPACE_ARN,
        journal_arn=(f"arn:aws:dynamodb:{REGION}:" f"{ACCOUNT}:table/test-journal"),
        copy_role_arn=(f"arn:aws:iam::{ACCOUNT}:role/test-copy"),
        database="test_database",
    )


def test_deployment_parameters(target):

    assert target.account == ACCOUNT

    assert target.region == REGION

    assert target.journal_table_name == "test-journal"


@pytest.mark.parametrize(
    "field,message",
    [
        (
            "namespace_arn",
            "Approved namespace account mismatch",
        ),
        (
            "journal_arn",
            "Invalid approved journal ARN",
        ),
        (
            "copy_role_arn",
            "Invalid approved COPY role ARN",
        ),
    ],
)
def test_cross_account_resources_are_rejected(
    target,
    field,
    message,
):

    value = getattr(target, field)

    foreign = value.replace(
        ACCOUNT,
        "999999999999",
    )

    with pytest.raises(
        ExecutionStopped,
        match=message,
    ):

        replace(
            target,
            **{field: foreign},
        )


@pytest.fixture
def environment(target):

    workgroup = {
        "workgroupName": target.workgroup_name,
        "workgroupArn": target.workgroup_arn,
        "namespaceName": "test-serving",
        "status": "AVAILABLE",
        "baseCapacity": 4,
        "maxCapacity": 4,
        "publiclyAccessible": False,
        "enhancedVpcRouting": True,
    }

    namespace = {
        "namespaceArn": target.namespace_arn,
        "namespaceName": "test-serving",
        "dbName": target.database,
        "status": "AVAILABLE",
        "defaultIamRoleArn": target.copy_role_arn,
        "iamRoles": [
            target.copy_role_arn,
        ],
    }

    usage_limit = {
        "resourceArn": target.workgroup_arn,
        "usageType": "serverless-compute",
        "period": "daily",
        "amount": 2,
        "breachAction": "deactivate",
    }

    table = {
        "TableArn": target.journal_arn,
        "TableStatus": "ACTIVE",
        "KeySchema": [
            {
                "AttributeName": "operation_id",
                "KeyType": "HASH",
            }
        ],
        "AttributeDefinitions": [
            {
                "AttributeName": "operation_id",
                "AttributeType": "S",
            }
        ],
        "BillingModeSummary": {
            "BillingMode": "PAY_PER_REQUEST",
        },
        "DeletionProtectionEnabled": True,
    }

    redshift = MagicMock()

    dynamodb = MagicMock()

    redshift.get_workgroup.return_value = {
        "workgroup": workgroup,
    }

    redshift.get_namespace.return_value = {
        "namespace": namespace,
    }

    paginator = redshift.get_paginator.return_value

    paginator.paginate.return_value = [
        {"usageLimits": []},
        {"usageLimits": [usage_limit]},
    ]

    dynamodb.describe_table.return_value = {
        "Table": table,
    }

    return {
        "target": target,
        "redshift": redshift,
        "dynamodb": dynamodb,
        "workgroup": workgroup,
        "namespace": namespace,
        "usage_limit": usage_limit,
        "table": table,
    }


def check_deployment(environment):

    return integration.verify_deployment(
        environment["redshift"],
        environment["dynamodb"],
        target=environment["target"],
    )


def test_valid_deployment(environment):

    result = check_deployment(environment)

    assert result["status"] == "DEPLOYMENT_VERIFIED"

    assert result["daily_rpu_hours"] == 2

    assert result["namespace_arn"] == NAMESPACE_ARN

    assert result["account"] == ACCOUNT

    environment["redshift"].get_namespace.assert_called_once_with(
        namespaceName="test-serving",
    )

    environment["dynamodb"].describe_table.assert_called_once_with(
        TableName="test-journal",
    )


@pytest.mark.parametrize(
    "section,key,value,message",
    [
        (
            "workgroup",
            "workgroupArn",
            "wrong-arn",
            "Deployment identity mismatch",
        ),
        (
            "namespace",
            "status",
            "MODIFYING",
            "Redshift is not available",
        ),
        (
            "workgroup",
            "maxCapacity",
            8,
            "Unexpected RPU capacity",
        ),
        (
            "workgroup",
            "publiclyAccessible",
            True,
            "Unexpected Redshift network",
        ),
        (
            "workgroup",
            "enhancedVpcRouting",
            False,
            "Unexpected Redshift network",
        ),
        (
            "namespace",
            "defaultIamRoleArn",
            "wrong-role",
            "Unexpected COPY role",
        ),
        (
            "usage_limit",
            "amount",
            10,
            "Required daily usage limit",
        ),
        (
            "usage_limit",
            "breachAction",
            "log",
            "Required daily usage limit",
        ),
        (
            "table",
            "DeletionProtectionEnabled",
            False,
            "Unexpected execution journal configuration",
        ),
        (
            "table",
            "KeySchema",
            [],
            "Unexpected execution journal schema",
        ),
    ],
)
def test_unsafe_deployment_is_rejected(
    environment,
    section,
    key,
    value,
    message,
):

    environment[section][key] = value

    with pytest.raises(
        ExecutionStopped,
        match=message,
    ):

        check_deployment(environment)


def identity_session(
    account=ACCOUNT,
    region=REGION,
    role="NYCV2RuntimeRole",
):

    session = Mock()

    session.region_name = region

    session.client.return_value.get_caller_identity.return_value = {
        "Account": account,
        "Arn": (f"arn:aws:sts::{account}:" f"assumed-role/{role}/test-session"),
    }

    return session


def test_valid_runtime_identity(target):

    session = identity_session()

    result = integration.verify_identity(
        session,
        integration.RUNTIME_ROLE,
        target,
    )

    assert result.endswith("/test-session")


def test_wrong_runtime_identity(target):

    session = identity_session(
        role="UnexpectedRole",
    )

    with pytest.raises(
        ExecutionStopped,
        match="Unexpected AWS identity",
    ):

        integration.verify_identity(
            session,
            integration.RUNTIME_ROLE,
            target,
        )


def test_wrong_aws_account(target):

    session = identity_session(
        account="999999999999",
    )

    with pytest.raises(
        ExecutionStopped,
        match="Unexpected AWS identity",
    ):

        integration.verify_identity(
            session,
            integration.RUNTIME_ROLE,
            target,
        )


def test_wrong_session_region(target):

    session = identity_session(
        region="us-east-1",
    )

    with pytest.raises(
        ExecutionStopped,
        match="AWS session region mismatch",
    ):

        integration.verify_identity(
            session,
            integration.RUNTIME_ROLE,
            target,
        )

    session.client.assert_not_called()


@pytest.fixture
def runner(monkeypatch, target):

    components = {}

    names = [
        "verify_identity",
        "verify_deployment",
        "prepare_release",
        "DynamoDBExecutionJournal",
        "RedshiftSQLExecutor",
        "ReleaseLoadCoordinator",
        "DataReconciliationGate",
    ]

    for name in names:

        component = MagicMock()

        monkeypatch.setattr(
            integration,
            name,
            component,
        )

        components[name] = component

    components["verify_deployment"].return_value = {
        "status": "DEPLOYMENT_VERIFIED",
    }

    reader = Mock()

    components["prepare_release"].return_value = {
        "plan_bytes": b"plan",
        "manifest_bytes": b"manifest",
        "read_bytes": reader,
        "evidence": {
            "status": "SOURCE_VERIFIED",
        },
    }

    coordinator = components["ReleaseLoadCoordinator"].return_value

    coordinator.run_release.return_value = {
        "status": "LOADED_PENDING_RECONCILIATION",
    }

    gate = components["DataReconciliationGate"].return_value

    gate.run.return_value = {
        "status": "RECONCILED",
    }

    inputs = {
        "runtime_session": MagicMock(),
        "deployment_session": MagicMock(),
        "target": target,
        "bucket": "test-serving-bucket",
        "release_id": "test-release-001",
        "approved_manifest_sha256": "a" * 64,
        "approved_plan_sha256": "b" * 64,
        "approval_reference": "offline-test-only",
        "approved": True,
    }

    return components, inputs


def test_integration_requires_approval(runner):

    components, inputs = runner

    inputs["approved"] = False

    with pytest.raises(
        ExecutionStopped,
        match="approval required",
    ):

        integration.run_integration(**inputs)

    components["verify_identity"].assert_not_called()

    components["prepare_release"].assert_not_called()

    inputs["runtime_session"].client.assert_not_called()


def test_successful_integration(runner):

    components, inputs = runner

    report = integration.run_integration(
        **inputs,
        recover=True,
    )

    assert report["status"] == ("RECONCILED_PENDING_PUBLICATION")

    assert report["publication_allowed"] is False

    assert report["gold_release_id"] == (inputs["release_id"])

    assert components["verify_deployment"].call_count == 2

    prepare_args = components["prepare_release"].call_args.kwargs

    assert prepare_args["bucket"] == inputs["bucket"]

    assert prepare_args["release_id"] == (inputs["release_id"])

    coordinator = components["ReleaseLoadCoordinator"].return_value

    coordinator.run_release.assert_called_once()

    assert coordinator.run_release.call_args.kwargs["recover"] is True

    gate = components["DataReconciliationGate"].return_value

    gate.run.assert_called_once()

    assert gate.run.call_args.kwargs["read_bytes"] is (
        components["prepare_release"].return_value["read_bytes"]
    )

    journal_args = components["DynamoDBExecutionJournal"].call_args.kwargs

    assert journal_args["namespace_arn"] == (inputs["target"].namespace_arn)

    executor_args = components["RedshiftSQLExecutor"].call_args.kwargs

    assert executor_args["database"] == (inputs["target"].database)

    services = [
        call.args[0] for call in inputs["deployment_session"].client.call_args_list
    ]

    assert "redshift-data" not in services


def test_preflight_failure_blocks_load(runner):

    components, inputs = runner

    components["verify_deployment"].side_effect = ExecutionStopped(
        "Missing usage limit"
    )

    with pytest.raises(
        ExecutionStopped,
        match="Missing usage limit",
    ):

        integration.run_integration(**inputs)

    components["prepare_release"].assert_not_called()

    components["ReleaseLoadCoordinator"].assert_not_called()


def test_source_failure_blocks_load(runner):

    components, inputs = runner

    components["prepare_release"].side_effect = ValueError("Manifest SHA256 mismatch")

    with pytest.raises(
        ValueError,
        match="Manifest SHA256 mismatch",
    ):

        integration.run_integration(**inputs)

    components["ReleaseLoadCoordinator"].assert_not_called()


def test_second_guard_failure_blocks_load(runner):

    components, inputs = runner

    components["verify_deployment"].side_effect = [
        {"status": "DEPLOYMENT_VERIFIED"},
        ExecutionStopped("Usage limit changed"),
    ]

    with pytest.raises(
        ExecutionStopped,
        match="Usage limit changed",
    ):

        integration.run_integration(**inputs)

    components["prepare_release"].assert_called_once()

    components["ReleaseLoadCoordinator"].assert_not_called()


def test_load_failure_blocks_reconciliation(runner):

    components, inputs = runner

    coordinator = components["ReleaseLoadCoordinator"].return_value

    coordinator.run_release.side_effect = ExecutionStopped("Load outcome unknown")

    with pytest.raises(
        ExecutionStopped,
        match="Load outcome unknown",
    ):

        integration.run_integration(**inputs)

    components["DataReconciliationGate"].assert_not_called()


def test_failed_reconciliation_blocks_success(runner):

    components, inputs = runner

    gate = components["DataReconciliationGate"].return_value

    gate.run.return_value = {
        "status": "FAILED",
    }

    with pytest.raises(
        ExecutionStopped,
        match="Release reconciliation failed",
    ):

        integration.run_integration(**inputs)


@pytest.mark.parametrize(
    "status",
    ["in-sync", "adding", "removing"],
)
def test_live_copy_role_format(environment, status):

    arn = environment["target"].copy_role_arn

    environment["namespace"]["iamRoles"] = [
        f"IamRole(applyStatus={status}, iamRoleArn={arn})"
    ]

    if status == "in-sync":

        result = check_deployment(environment)

        assert result["status"] == "DEPLOYMENT_VERIFIED"

    else:

        with pytest.raises(
            ExecutionStopped,
            match="Unexpected COPY role",
        ):

            check_deployment(environment)


def test_usage_limit_query_parameters(environment):

    check_deployment(environment)

    paginator = environment["redshift"].get_paginator.return_value

    paginator.paginate.assert_called_once_with(
        resourceArn=environment["target"].workgroup_arn,
    )
