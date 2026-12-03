"""R4.4C.2: cloud-native guarded AWS integration."""

import re

from dataclasses import dataclass
from datetime import datetime, timezone

from botocore.config import Config

from scripts.redshift_cloud_runner import prepare_release

from scripts.redshift_execution_journal import (
    DynamoDBExecutionJournal,
    NAMESPACE_ARN,
)

from scripts.redshift_sql_executor import (
    RedshiftSQLExecutor,
    WORKGROUP_ARN,
    ExecutionStopped,
)

from scripts.redshift_load_coordinator import (
    ReleaseLoadCoordinator,
)

from scripts.redshift_reconciliation import (
    DataReconciliationGate,
)

ALLOWED_REGION = "eu-central-1"

ALLOWED_RPU = 4

DAILY_RPU_HOURS = 2

RUNTIME_ROLE = "NYCV2RuntimeRole"

DEPLOYMENT_ROLE = "NYCV2TerraformDeployRole"


API_CONFIG = Config(
    connect_timeout=10,
    read_timeout=30,
    retries={
        "mode": "standard",
        "total_max_attempts": 2,
    },
)


def require(condition, message):

    if not condition:

        raise ExecutionStopped(message)


def utc_now():

    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class ApprovedDeployment:
    """Immutable deployment identity supplied by the operator."""

    workgroup_name: str
    workgroup_arn: str
    namespace_arn: str
    journal_arn: str
    copy_role_arn: str
    database: str

    def __post_init__(self):

        require(
            isinstance(self.workgroup_arn, str)
            and WORKGROUP_ARN.fullmatch(self.workgroup_arn)
            and isinstance(self.namespace_arn, str)
            and NAMESPACE_ARN.fullmatch(self.namespace_arn),
            "Invalid approved deployment identity",
        )

        require(
            self.region == ALLOWED_REGION,
            "Unsupported deployment region",
        )

        prefix = f"arn:aws:redshift-serverless:" f"{self.region}:{self.account}:"

        require(
            self.namespace_arn.startswith(prefix),
            "Approved namespace account mismatch",
        )

        require(
            isinstance(self.journal_arn, str)
            and re.fullmatch(
                rf"arn:aws:dynamodb:{self.region}:"
                rf"{self.account}:table/"
                r"[A-Za-z0-9_.-]{3,255}",
                self.journal_arn,
            ),
            "Invalid approved journal ARN",
        )

        require(
            isinstance(self.copy_role_arn, str)
            and re.fullmatch(
                rf"arn:aws:iam::{self.account}:role/" r"[A-Za-z0-9_+=,.@/-]+",
                self.copy_role_arn,
            ),
            "Invalid approved COPY role ARN",
        )

        require(
            isinstance(self.workgroup_name, str)
            and re.fullmatch(
                r"[a-z0-9-]{3,64}",
                self.workgroup_name,
            ),
            "Invalid workgroup name",
        )

        require(
            isinstance(self.database, str)
            and re.fullmatch(
                r"[a-z_][a-z0-9_]{0,126}",
                self.database,
            ),
            "Invalid database name",
        )

    @property
    def account(self):

        return self.workgroup_arn.split(":")[4]

    @property
    def region(self):

        return self.workgroup_arn.split(":")[3]

    @property
    def journal_table_name(self):

        return self.journal_arn.split("/")[-1]


def verify_identity(session, role, target):

    require(
        session.region_name == target.region,
        "AWS session region mismatch",
    )

    identity = session.client(
        "sts",
        region_name=target.region,
        config=API_CONFIG,
    ).get_caller_identity()

    prefix = f"arn:aws:sts::{target.account}:" f"assumed-role/{role}/"

    require(
        identity.get("Account") == target.account
        and identity.get("Arn", "").startswith(prefix),
        f"Unexpected AWS identity: {role}",
    )

    return identity["Arn"]


def verify_deployment(
    redshift,
    dynamodb,
    *,
    target,
):

    workgroup = redshift.get_workgroup(
        workgroupName=target.workgroup_name,
    )["workgroup"]

    require(
        workgroup.get("workgroupArn") == target.workgroup_arn
        and workgroup.get("workgroupName") == target.workgroup_name,
        "Deployment identity mismatch",
    )

    namespace_name = workgroup.get("namespaceName")

    require(
        isinstance(namespace_name, str) and bool(namespace_name),
        "Missing namespace name",
    )

    # Discover the namespace through AWS.

    namespace = redshift.get_namespace(
        namespaceName=namespace_name,
    )["namespace"]

    require(
        namespace.get("namespaceArn") == target.namespace_arn,
        "Deployment identity mismatch",
    )

    require(
        namespace.get("namespaceName") == namespace_name
        and namespace.get("dbName") == target.database,
        "Unexpected namespace or database",
    )

    require(
        workgroup.get("status") == "AVAILABLE"
        and namespace.get("status") == "AVAILABLE",
        "Redshift is not available",
    )

    require(
        workgroup.get("baseCapacity") == ALLOWED_RPU
        and workgroup.get("maxCapacity") == ALLOWED_RPU,
        "Unexpected RPU capacity",
    )

    require(
        workgroup.get("publiclyAccessible") is False
        and workgroup.get("enhancedVpcRouting") is True,
        "Unexpected Redshift network configuration",
    )

    associated_roles = namespace.get("iamRoles", [])

    synced_role = "IamRole(applyStatus=in-sync, " f"iamRoleArn={target.copy_role_arn})"

    require(
        namespace.get("defaultIamRoleArn") == target.copy_role_arn
        and (
            target.copy_role_arn in associated_roles or synced_role in associated_roles
        ),
        "Unexpected COPY role",
    )

    paginator = redshift.get_paginator("list_usage_limits")

    limits = []

    for page in paginator.paginate(
        resourceArn=target.workgroup_arn,
    ):

        limits.extend(page.get("usageLimits", []))

    matching = [
        limit
        for limit in limits
        if limit.get("resourceArn") == target.workgroup_arn
        and limit.get("usageType") == "serverless-compute"
        and limit.get("period") == "daily"
        and limit.get("amount") == DAILY_RPU_HOURS
        and limit.get("breachAction") == "deactivate"
    ]

    require(
        len(matching) == 1,
        "Required daily usage limit not verified",
    )

    table = dynamodb.describe_table(
        TableName=target.journal_table_name,
    )["Table"]

    require(
        table.get("TableArn") == target.journal_arn
        and table.get("TableStatus") == "ACTIVE",
        "Execution journal is not available",
    )

    require(
        table.get("KeySchema")
        == [
            {
                "AttributeName": "operation_id",
                "KeyType": "HASH",
            }
        ]
        and table.get("AttributeDefinitions")
        == [
            {
                "AttributeName": "operation_id",
                "AttributeType": "S",
            }
        ],
        "Unexpected execution journal schema",
    )

    require(
        table.get("BillingModeSummary", {}).get("BillingMode") == "PAY_PER_REQUEST"
        and table.get("DeletionProtectionEnabled") is True,
        "Unexpected execution journal configuration",
    )

    return {
        "account": target.account,
        "region": target.region,
        "workgroup_name": target.workgroup_name,
        "workgroup_arn": target.workgroup_arn,
        "namespace_name": namespace_name,
        "namespace_arn": target.namespace_arn,
        "database": target.database,
        "base_capacity": ALLOWED_RPU,
        "max_capacity": ALLOWED_RPU,
        "daily_rpu_hours": DAILY_RPU_HOURS,
        "breach_action": "deactivate",
        "public_access": False,
        "enhanced_vpc_routing": True,
        "copy_role_arn": target.copy_role_arn,
        "journal_arn": target.journal_arn,
        "status": "DEPLOYMENT_VERIFIED",
    }


def run_integration(
    runtime_session,
    deployment_session,
    *,
    target,
    bucket,
    release_id,
    approved_manifest_sha256,
    approved_plan_sha256,
    approval_reference,
    approved=False,
    recover=False,
):
    """Run only against an explicitly approved deployment."""

    require(
        approved is True
        and isinstance(approval_reference, str)
        and bool(approval_reference.strip()),
        "Explicit integration approval required",
    )

    require(
        isinstance(target, ApprovedDeployment),
        "Approved deployment required",
    )

    started_at = utc_now()

    verify_identity(
        runtime_session,
        RUNTIME_ROLE,
        target,
    )

    verify_identity(
        deployment_session,
        DEPLOYMENT_ROLE,
        target,
    )

    redshift = deployment_session.client(
        "redshift-serverless",
        region_name=target.region,
        config=API_CONFIG,
    )

    dynamodb = runtime_session.client(
        "dynamodb",
        region_name=target.region,
        config=API_CONFIG,
    )

    verify_deployment(
        redshift,
        dynamodb,
        target=target,
    )

    s3 = runtime_session.client(
        "s3",
        region_name=target.region,
        config=API_CONFIG,
    )

    contract = {
        "bucket": bucket,
        "release_id": release_id,
        "approved_manifest_sha256": approved_manifest_sha256,
        "approved_plan_sha256": approved_plan_sha256,
    }

    prepared = prepare_release(
        s3,
        **contract,
    )

    # Recheck the deployment before SQL execution.

    deployment = verify_deployment(
        redshift,
        dynamodb,
        target=target,
    )

    table = runtime_session.resource(
        "dynamodb",
        region_name=target.region,
        config=API_CONFIG,
    ).Table(target.journal_table_name)

    journal = DynamoDBExecutionJournal(
        table,
        namespace_arn=target.namespace_arn,
    )

    data_api = runtime_session.client(
        "redshift-data",
        region_name=target.region,
        config=API_CONFIG,
    )

    executor = RedshiftSQLExecutor(
        data_api,
        journal,
        workgroup_arn=target.workgroup_arn,
        database=target.database,
        timeout_seconds=120,
        poll_seconds=2,
    )

    coordinator = ReleaseLoadCoordinator(executor)

    load_report = coordinator.run_release(
        prepared["plan_bytes"],
        prepared["manifest_bytes"],
        **contract,
        approved=True,
        recover=recover,
    )

    require(
        load_report["status"] == "LOADED_PENDING_RECONCILIATION",
        "Release load is incomplete",
    )

    gate = DataReconciliationGate(executor)

    reconciliation = gate.run(
        prepared["plan_bytes"],
        prepared["manifest_bytes"],
        **contract,
        read_bytes=prepared["read_bytes"],
        approved=True,
    )

    require(
        reconciliation["status"] == "RECONCILED",
        "Release reconciliation failed",
    )

    return {
        "schema_version": 1,
        "approval_reference": approval_reference,
        "started_at": started_at,
        "finished_at": utc_now(),
        "gold_release_id": release_id,
        "deployment": deployment,
        "source_verification": prepared["evidence"],
        "load": load_report,
        "reconciliation": reconciliation,
        "status": "RECONCILED_PENDING_PUBLICATION",
        "publication_allowed": False,
    }
