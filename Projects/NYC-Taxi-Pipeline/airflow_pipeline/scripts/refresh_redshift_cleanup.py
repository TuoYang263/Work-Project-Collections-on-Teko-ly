"""Destroy only temporary resources proven to belong to the exact admitted run."""

import hashlib
import json
import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from botocore.exceptions import ClientError
from scripts import refresh_authorization as auth
from scripts.redshift_cloud_integration import API_CONFIG, DEPLOYMENT_ROLE, RUNTIME_ROLE
from scripts.refresh_redshift_infrastructure import (
    ACCOUNT,
    ADDRESSES,
    REGION,
    NAMESPACE,
    WORKGROUP,
    Terraform,
    inventory_from_values,
    configured_source_role,
    resource_identity,
    require,
    verify_stack_absent,
)
from scripts.run_evidence import record_redshift_lifecycle
from scripts.refresh_state import ExecutionOwner, ExecutionBinding
from scripts.refresh_execution import DAG_ID

# Cleanup has a separate stop-only budget after admission expires. It cannot
# authorize any creation, SQL execution, S3 deletion or durable journal deletion.
CLEANUP_TIMEOUT = 20 * 60
WG_ADDRESS = "aws_redshiftserverless_workgroup.serving"
NS_ADDRESS = "aws_redshiftserverless_namespace.serving"


def verify_inventory(inventory):
    require(
        type(inventory) is dict and set(inventory) <= ADDRESSES,
        "Unknown cleanup inventory",
    )
    for identity in inventory.values():
        require(resource_identity(identity) == identity, "Unsafe resource identity")
    return inventory


def verify_subset(current, owned):
    verify_inventory(current)
    verify_inventory(owned)
    require(
        all(owned.get(address) == identity for address, identity in current.items()),
        "Terraform state contains a different or unowned resource",
    )


def verify_destroy_plan(plan, current):
    """No refresh drift, imports, replacements, or changes outside exact state."""
    verify_inventory(current)
    require(
        type(plan) is dict
        and not plan.get("errored")
        and not plan.get("resource_drift"),
        "Ambiguous destroy plan",
    )
    prior = inventory_from_values((plan.get("prior_state") or {}).get("values"))
    require(prior == current, "Destroy plan prior state differs from owned inventory")
    changes = {}
    for item in plan.get("resource_changes", []):
        if item["mode"] == "data":
            require(
                item["change"]["actions"] in (["read"], ["no-op"]),
                "Unexpected data source action",
            )
            continue
        address, change = item["address"], item["change"]
        require(
            item["mode"] == "managed"
            and address in current
            and address not in changes
            and change["actions"] == ["delete"]
            and not change.get("importing")
            and change.get("after") is None
            and resource_identity(change["before"]) == current[address],
            "Unapproved destroy action or identity",
        )
        changes[address] = True
    require(
        set(changes) == set(current),
        "Destroy plan does not cover exact remaining state",
    )


def _identity(session, role=None):
    value = session.client("sts", config=API_CONFIG).get_caller_identity()
    require(
        session.region_name == REGION
        and value["Account"] == ACCOUNT
        and (
            role is None
            or value["Arn"].startswith(f"arn:aws:sts::{ACCOUNT}:assumed-role/{role}/")
        ),
        "Cleanup AWS identity outside approved scope",
    )


def _no_active_statements(session, gate):
    client = session.client("redshift-data", config=API_CONFIG)
    # ListStatements defaults to finished statements. Query each active state
    # explicitly, across sessions of this role, within the known workgroup.
    for status in ("SUBMITTED", "PICKED", "STARTED"):
        args = {"WorkgroupName": WORKGROUP, "RoleLevel": True, "Status": status}
        seen = set()
        while True:
            gate()
            response = client.list_statements(**args)
            require(not response["Statements"], "Active SQL prevents cleanup")
            token = response.get("NextToken")
            if not token:
                break
            require(token not in seen, "Repeated SQL pagination token")
            seen.add(token)
            args["NextToken"] = token


def _check_quiescence(deploy, runtime, owned, gate, *, sql_possible):
    gate()
    try:
        workgroup = deploy.client(
            "redshift-serverless", config=API_CONFIG
        ).get_workgroup(workgroupName=WORKGROUP)["workgroup"]
    except ClientError as exc:
        require(
            exc.response["Error"]["Code"] == "ResourceNotFoundException",
            "Workgroup readback failed",
        )
        return
    require(
        workgroup["workgroupArn"] == owned.get(WG_ADDRESS, {}).get("arn")
        and workgroup["status"] == "AVAILABLE",
        "Workgroup identity or state unresolved",
    )
    if sql_possible:
        _identity(runtime, RUNTIME_ROLE)
        _no_active_statements(runtime, gate)
        _no_active_statements(deploy, gate)


def _verify_known_network_absent(deploy, owned, gate):
    """Tags alone cannot prove a previously recorded resource is gone."""
    ec2 = deploy.client("ec2", config=API_CONFIG)
    queries = {
        "aws_subnet": (
            "describe_subnets",
            "SubnetIds",
            "Subnets",
            "InvalidSubnetID.NotFound",
        ),
        "aws_route_table": (
            "describe_route_tables",
            "RouteTableIds",
            "RouteTables",
            "InvalidRouteTableID.NotFound",
        ),
        "aws_security_group": (
            "describe_security_groups",
            "GroupIds",
            "SecurityGroups",
            "InvalidGroup.NotFound",
        ),
        "aws_vpc_endpoint": (
            "describe_vpc_endpoints",
            "VpcEndpointIds",
            "VpcEndpoints",
            "InvalidVpcEndpointId.NotFound",
        ),
    }
    for address, identity in owned.items():
        kind = address.split(".", 1)[0]
        if kind not in queries:
            continue
        operation, argument, key, missing = queries[kind]
        gate()
        try:
            response = getattr(ec2, operation)(**{argument: [identity["id"]]})
        except ClientError as exc:
            require(
                exc.response["Error"]["Code"] == missing,
                "Owned network readback failed",
            )
        else:
            require(not response[key], "Owned network resource still exists")


def cleanup_stack(store, state, record, *, directory):
    """Reconcile a stopped attempt; repeat only the remaining exact deletes.

    An unresolved partial apply lacking immutable IDs is never adopted.
    A process/host death before publication closure or certification is an
    operational recovery blocker, not proof that its cloud writers stopped.
    """
    receipt = state.automatic_authorization
    entry = state.pending if state.pending is not None else state.committed
    require(
        receipt is not None
        and state.effective_owner == ExecutionOwner.refresh(receipt.candidate_id)
        and entry is not None
        and entry.candidate_id == receipt.candidate_id
        and entry.execution == ExecutionBinding(DAG_ID, receipt.run_id)
        and record.get("dag_id") == DAG_ID
        and record.get("run_id") == receipt.run_id
        and record.get("status") == "SUCCEEDED"
        and store.load() == state,
        "Cleanup does not match the exact admitted execution owner",
    )
    checkpoints = record["redshift_checkpoints"]
    lifecycle = record.get("redshift_lifecycle", {})
    started, staged, intent = (
        checkpoints["STARTED"],
        checkpoints["STAGED"],
        checkpoints["PROVISION_INTENT"],
    )
    require(
        receipt is not None
        and started["candidate_id"] == receipt.candidate_id
        and started["policy_sha256"] == receipt.policy_sha256
        and started["release_id"] == staged["release_id"] == intent["release_id"]
        and intent["account"] == ACCOUNT
        and intent["region"] == REGION
        and intent["namespace"] == NAMESPACE
        and intent["workgroup"] == WORKGROUP,
        "Cleanup intent differs from admitted scope",
    )
    require(
        "CERTIFIED" in checkpoints
        or lifecycle.get("publication_closed")
        == {"candidate_id": receipt.candidate_id, "outcome": "FAILED"},
        "Publication process may still be active; reconcile before cleanup",
    )
    provisioned = checkpoints.get("PROVISIONED")
    if provisioned is not None:
        owned = verify_inventory(provisioned.get("resources"))
        require(
            set(owned) == ADDRESSES
            and owned[WG_ADDRESS].get("arn") == provisioned["workgroup_arn"]
            and owned[NS_ADDRESS].get("arn") == provisioned["namespace_arn"],
            "Provisioned inventory does not match certified target",
        )
    else:
        partial = lifecycle.get("partial_inventory", {})
        owned = verify_inventory(partial.get("resources", {}))

    proof = {
        "candidate_id": receipt.candidate_id,
        "release_id": started["release_id"],
        "resources": owned,
    }
    if "cleanup_verified" in lifecycle:
        require(
            lifecycle["cleanup_verified"] == lifecycle.get("cleanup_intent") == proof,
            "Cleanup proof mismatch",
        )
        require(store.load() == state, "Owner changed after cleanup")
        return proof

    deadline = time.time() + CLEANUP_TIMEOUT

    def gate():
        require(store.load() == state, "Cleanup ownership changed")
        require(time.time() < deadline, "Cleanup deadline expired")
        return SimpleNamespace(expires_at=deadline)

    def persist(field):
        gate()
        record_redshift_lifecycle(
            receipt.run_id, record["dag_id"], field, proof, directory=directory
        )

    import boto3

    gate()
    module_path = os.environ.get("NYC_V2_REDSHIFT_MODULE_PATH")
    require(module_path, "Trusted Terraform module mount required for cleanup")
    source = boto3.Session(profile_name="nyc-v2", region_name=REGION)
    deploy = boto3.Session(profile_name="nyc-v2-deploy", region_name=REGION)
    _identity(source, configured_source_role())
    _identity(deploy, DEPLOYMENT_ROLE)
    with TemporaryDirectory(prefix="nyc-v2-cleanup-") as working:
        tf = Terraform(module_path, gate=gate, directory=working)
        tf.call("init", "-input=false", "-lockfile=readonly", "-no-color")
        current = tf.inventory()
        verify_subset(current, owned)
        if current:
            # Even a failed bootstrap may have accepted SQL. No new SQL or
            # cancellation of unidentified statements is authorized here.
            runtime = auth.runtime_aws_session() if provisioned else None
            _check_quiescence(
                deploy, runtime, owned, gate, sql_possible=bool(provisioned)
            )
            workgroup_arn = owned.get(WG_ADDRESS, {}).get("arn")
            tf.variables(
                bucket=staged["bucket"],
                release_id=staged["release_id"],
                workgroup_id=(
                    workgroup_arn.rsplit("/", 1)[-1] if workgroup_arn else None
                ),
            )
            tf.call(
                "plan",
                "-destroy",
                "-input=false",
                "-lock-timeout=30s",
                "-var-file=approved.tfvars.json",
                "-out=approved.tfplan",
                "-no-color",
            )
            verify_destroy_plan(
                json.loads(tf.call("show", "-json", "approved.tfplan")), current
            )
            digest = hashlib.sha256(
                (Path(working) / "approved.tfplan").read_bytes()
            ).hexdigest()
            persist("cleanup_intent")
            tf.apply(digest)
        else:
            persist("cleanup_intent")
        require(not tf.inventory(), "Temporary Terraform state is not empty")
        gate()
        verify_stack_absent(deploy)
        _verify_known_network_absent(deploy, owned, gate)
        gate()
        persist("cleanup_verified")
    return proof
