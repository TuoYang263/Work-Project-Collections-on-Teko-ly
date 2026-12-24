"""B3: guarded, fresh temporary Terraform stack; never adopts or destroys one."""

import hashlib
import ipaddress
import json
import os
import re
import shutil
import signal
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from botocore.exceptions import ClientError
from scripts.refresh_aws_identity import INSTANCE, source_mode, terraform_metadata_environment
from scripts.redshift_cloud_integration import ApprovedDeployment, verify_deployment

REGION = "eu-central-1"
ACCOUNT = "438336772967"
VPC = "vpc-0c9ec662214c94fca"
NAMESPACE = "nyc-v2-serving"
WORKGROUP = "nyc-v2-serving-wg"
COPY_ROLE = "nyc-v2-redshift-copy"
JOURNAL = f"arn:aws:dynamodb:{REGION}:{ACCOUNT}:table/nyc-v2-execution-journal"
MODULE_FILES = (
    "backend.tf",
    "endpoints.tf",
    "iam.tf",
    "network.tf",
    "outputs.tf",
    "providers.tf",
    "redshift.tf",
    "security.tf",
    "variables.tf",
    "versions.tf",
    ".terraform.lock.hcl",
)
# Reviewed module at 6f24cae; changes require a conscious plan-contract review.
MODULE_SHA256 = {
    "backend.tf": "31df8758a76e55f62bf92b48c428bf5d5a7882b01d581a5abfaa85a9a9fa8122",
    "endpoints.tf": "6e5fd7e67b09ad0bcba9852cb6fd1a9572f773f4e86964ce7c84d61dde4770ee",
    "iam.tf": "947f32efdd690dce59a1872efef2518913429ccb6cb00c26f8b8dfdf59725d6a",
    "network.tf": "854fe8cc7414742dd6e51b118c3d4f02baf8e70d115d4537de9a172ca54b19b7",
    "outputs.tf": "c218cd39e6102cbcab7f38600c22596b0319bbeff8270f8797fcfffdbce8ca5d",
    "providers.tf": "ff38f1f57dd71e4106849164d61c4c8f262d4cd69e61a99d1f90966ceeb6bde6",
    "redshift.tf": "1930e915e1ca91dd9b88e0845f60b028d57acffb080e851c61d14ce0d1e12e7d",
    "security.tf": "ae16e40efcd8ea7e5dad32fe1ab2503dddc5c675fe0c71db57c56867ff3c95ce",
    "variables.tf": "a31ffde75bfe85f0becc3e7a46abf7693f5bf91c5b09eafe80022cd8d89f730d",
    "versions.tf": "4e56da972290b93efc147ebb153da4a728553cead1ebe9324f199ad2921abe0d",
    ".terraform.lock.hcl": "ca9068030dd79a0b01eac42cd227eb03f8e4df5d9eca1580870c160d4fb6b6e9",
}
ROLE_ADDRESS = "aws_iam_role.redshift_copy"
AZS = tuple(f"{REGION}{letter}" for letter in "abc")
ADDRESSES = {
    "aws_redshiftserverless_namespace.serving",
    "aws_redshiftserverless_workgroup.serving",
    "aws_redshiftserverless_usage_limit.serving_daily",
    ROLE_ADDRESS,
    "aws_iam_role_policy.redshift_copy_s3",
    "aws_route_table.redshift_private",
    "aws_security_group.redshift",
    "aws_vpc_security_group_egress_rule.redshift_s3",
    "aws_vpc_endpoint.redshift_s3",
    *(f'aws_subnet.redshift_private["{az}"]' for az in AZS),
    *(f'aws_route_table_association.redshift_private["{az}"]' for az in AZS),
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def configured_source_role():
    """The backend/role broker is a separately approved workload role."""
    from scripts.redshift_cloud_integration import DEPLOYMENT_ROLE, RUNTIME_ROLE

    role = os.getenv("NYC_V2_SOURCE_ROLE", "")
    require(
        re.fullmatch(r"[A-Za-z0-9_+=,.@-]{1,64}", role)
        and role not in {DEPLOYMENT_ROLE, RUNTIME_ROLE},
        "Missing or invalid approved AWS source role",
    )
    return role


def verify_source_identity(session):
    from scripts.redshift_cloud_integration import API_CONFIG

    role = configured_source_role()
    identity = session.client("sts", config=API_CONFIG).get_caller_identity()
    require(
        session.region_name == REGION
        and identity["Account"] == ACCOUNT
        and identity.get("Arn", "").startswith(
            f"arn:aws:sts::{ACCOUNT}:assumed-role/{role}/"
        ),
        "Unexpected Terraform source workload role",
    )


def verify_plan(plan, *, bucket, release_id, workgroup_id=None):
    """Accept only the existing 15-resource creation or exact COPY trust update."""
    require(
        type(plan) is dict
        and not plan.get("errored")
        and not plan.get("resource_drift"),
        "Invalid Terraform plan",
    )
    changes = [r for r in plan["resource_changes"] if r["mode"] == "managed"]
    require(
        len(changes) == len(ADDRESSES) and {r["address"] for r in changes} == ADDRESSES,
        "Unexpected managed Terraform inventory",
    )
    by_address = {r["address"]: r["change"] for r in changes}
    for address, change in by_address.items():
        expected = (
            ["create"]
            if workgroup_id is None
            else (["update"] if address == ROLE_ADDRESS else ["no-op"])
        )
        require(
            change["actions"] == expected, "Unexpected Terraform action: " + address
        )
        require(not change.get("importing"), "Terraform import is not authorized")

    def after(address):
        return by_address[address]["after"]

    wg = after("aws_redshiftserverless_workgroup.serving")
    ns = after("aws_redshiftserverless_namespace.serving")
    limit = after("aws_redshiftserverless_usage_limit.serving_daily")
    role = after(ROLE_ADDRESS)
    require(
        wg["workgroup_name"] == WORKGROUP
        and wg["base_capacity"] == wg["max_capacity"] == 4
        and wg["publicly_accessible"] is False
        and wg["enhanced_vpc_routing"] is True
        and ns["namespace_name"] == NAMESPACE
        and ns["db_name"] == "nyc_v2"
        and ns["manage_admin_password"] is True
        and limit["period"] == "daily"
        and limit["amount"] == 2
        and limit["usage_type"] == "serverless-compute"
        and limit["breach_action"] == "deactivate"
        and role["name"] == COPY_ROLE
        and role["permissions_boundary"]
        == f"arn:aws:iam::{ACCOUNT}:policy/NYCV2RedshiftCopyBoundary",
        "Terraform capacity, access, cost or identity scope mismatch",
    )
    for index, az in enumerate(AZS):
        subnet = after(f'aws_subnet.redshift_private["{az}"]')
        require(
            subnet["vpc_id"] == VPC
            and subnet["availability_zone"] == az
            and subnet["cidr_block"] == f"172.31.{48 + index}.0/24"
            and subnet["map_public_ip_on_launch"] is False,
            "Subnet scope mismatch",
        )
    endpoint = after("aws_vpc_endpoint.redshift_s3")
    require(
        endpoint["vpc_id"] == VPC
        and endpoint["service_name"] == f"com.amazonaws.{REGION}.s3"
        and endpoint["vpc_endpoint_type"] == "Gateway",
        "S3 endpoint scope mismatch",
    )
    expected_object = f"arn:aws:s3:::{bucket}/serving/releases/{release_id}/*"
    expected_bucket = f"arn:aws:s3:::{bucket}"
    for raw in (
        endpoint["policy"],
        after("aws_iam_role_policy.redshift_copy_s3")["policy"],
    ):
        statements = json.loads(raw)["Statement"]
        resources = {
            resource
            for statement in statements
            for resource in (
                [statement["Resource"]]
                if isinstance(statement["Resource"], str)
                else statement["Resource"]
            )
        }
        actions = {
            action
            for statement in statements
            for action in (
                [statement["Action"]]
                if isinstance(statement["Action"], str)
                else statement["Action"]
            )
        }
        require(
            resources == {expected_object, expected_bucket}
            and actions <= {"s3:GetObject", "s3:ListBucket", "s3:GetBucketLocation"}
            and all(s["Effect"] == "Allow" for s in statements),
            "COPY access outside selected release",
        )
    trust = json.loads(role["assume_role_policy"])["Statement"]
    external = [
        s for s in trust if s.get("Sid") == "AllowApprovedServerlessDatabaseUser"
    ]
    if workgroup_id is None:
        require(not external, "Unexpected workgroup trust on initial plan")
    else:
        require(
            len(external) == 1
            and external[0]["Condition"]["StringEquals"]["sts:ExternalId"]
            in (
                f"arn:aws:redshift:{REGION}:{ACCOUNT}:dbuser:serverless-{ACCOUNT}-{workgroup_id}/IAMR:NYCV2RuntimeRole",
                [
                    f"arn:aws:redshift:{REGION}:{ACCOUNT}:dbuser:serverless-{ACCOUNT}-{workgroup_id}/IAMR:NYCV2RuntimeRole"
                ],
            ),
            "Incorrect workgroup-bound COPY trust",
        )
        old = by_address[ROLE_ADDRESS]["before"]
        require(
            {k: v for k, v in old.items() if k != "assume_role_policy"}
            == {k: v for k, v in role.items() if k != "assume_role_policy"},
            "Second plan changes more than COPY trust",
        )


def _absent(call, error_code):
    try:
        call()
    except ClientError as exc:
        require(exc.response["Error"]["Code"] == error_code, "Inventory check failed")
    else:
        raise RuntimeError(
            "Existing temporary infrastructure: reconcile ownership first"
        )


def verify_stack_absent(deploy):
    """Read back named and project-tagged temporary inventory in the fixed VPC."""
    from scripts.redshift_cloud_integration import API_CONFIG

    redshift = deploy.client("redshift-serverless", config=API_CONFIG)
    iam = deploy.client("iam", config=API_CONFIG)
    _absent(
        lambda: redshift.get_workgroup(workgroupName=WORKGROUP),
        "ResourceNotFoundException",
    )
    _absent(
        lambda: redshift.get_namespace(namespaceName=NAMESPACE),
        "ResourceNotFoundException",
    )
    _absent(lambda: iam.get_role(RoleName=COPY_ROLE), "NoSuchEntity")
    # A missing workgroup is not evidence that an interrupted apply left no
    # network resources. Block on existing project-owned inventory or CIDRs.
    ec2 = deploy.client("ec2", config=API_CONFIG)
    for operation, response_key in (
        ("describe_subnets", "Subnets"),
        ("describe_route_tables", "RouteTables"),
        ("describe_security_groups", "SecurityGroups"),
        ("describe_vpc_endpoints", "VpcEndpoints"),
    ):
        for page in ec2.get_paginator(operation).paginate(
            Filters=[
                {"Name": "vpc-id", "Values": [VPC]},
                {"Name": "tag:Project", "Values": ["nyc-v2"]},
            ]
        ):
            require(
                not page[response_key],
                "Existing NYC V2 network inventory; reconcile first",
            )
    intended = [ipaddress.ip_network(f"172.31.{i}.0/24") for i in range(48, 51)]
    for page in ec2.get_paginator("describe_subnets").paginate(
        Filters=[
            {"Name": "vpc-id", "Values": [VPC]},
        ]
    ):
        for subnet in page["Subnets"]:
            require(
                not any(
                    cidr.overlaps(ipaddress.ip_network(subnet["CidrBlock"]))
                    for cidr in intended
                ),
                "Approved private subnet CIDR already allocated",
            )


IDENTITY_FIELDS = (
    "id",
    "arn",
    "unique_id",
    "namespace_id",
    "workgroup_id",
    "resource_arn",
)


def resource_identity(values):
    require(type(values) is dict, "Missing Terraform resource values")
    identity = {key: values[key] for key in IDENTITY_FIELDS if values.get(key)}
    require(
        isinstance(identity.get("id"), str)
        and all(isinstance(value, str) for value in identity.values()),
        "Missing immutable Terraform resource identity",
    )
    return identity


def inventory_from_values(values):
    """Only store identity attributes, never Terraform secrets or full state."""
    root = (values or {}).get("root_module") or {}
    require(not root.get("child_modules"), "Unexpected Terraform child module")
    inventory = {}
    for resource in root.get("resources", []):
        if resource["mode"] == "data":
            continue
        address = resource["address"]
        require(
            resource["mode"] == "managed"
            and address in ADDRESSES
            and address not in inventory,
            "Foreign or duplicate Terraform resource",
        )
        inventory[address] = resource_identity(resource["values"])
    return inventory


class UnresolvedTerraformProcess(RuntimeError):
    """The subprocess group has not been proven to exit."""


def _verify_group_exit(pid):
    from scripts.pipeline_runner import _wait_group_exit

    try:
        _wait_group_exit(pid)
    except BaseException as exc:
        raise UnresolvedTerraformProcess(
            "Terraform process group not proven stopped"
        ) from exc


class Terraform:
    """Isolate local plan files; preserve remote backend and lock semantics."""

    def __init__(self, path, *, gate, directory):
        self.path = Path(directory)
        self.gate = gate
        for name in MODULE_FILES:
            source = Path(path) / name
            require(
                source.is_file() and not source.is_symlink(),
                "Missing trusted Terraform module file",
            )
            require(
                hashlib.sha256(source.read_text().encode()).hexdigest()
                == MODULE_SHA256[name],
                "Terraform module differs from reviewed stack: " + name,
            )
            shutil.copyfile(source, self.path / name)

    def call(self, *args):
        receipt = self.gate()
        # The existing module explicitly uses nyc-v2 for backend and provider.
        # Avoid captured AWS credentials or ambient Terraform overrides.
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith("TF_") and not k.startswith("AWS_")
        }
        for key in ("AWS_CONFIG_FILE", "AWS_SHARED_CREDENTIALS_FILE"):
            if key in os.environ:
                env[key] = os.environ[key]
        env.update(
            AWS_PROFILE="nyc-v2",
            AWS_REGION=REGION,
            AWS_DEFAULT_REGION=REGION,
            TF_IN_AUTOMATION="1",
        )
        metadata = terraform_metadata_environment()
        if source_mode() == INSTANCE:
            env["TF_VAR_deployment_session_name"] = "nyc-v2-ec2-terraform"
            # Cleanup may run after the admission preflight. Revalidate profile
            # shape without requiring a currently enabled paid-work policy.
            from scripts.refresh_runtime_preflight import validate_profiles

            validate_profiles(
                env.get("AWS_CONFIG_FILE"),
                env.get("AWS_SHARED_CREDENTIALS_FILE"),
                mode=INSTANCE,
            )
        env.update(metadata)
        remaining = receipt.expires_at - time.time()
        require(remaining > 0, "Refresh deadline expired")
        process = subprocess.Popen(
            ["terraform", *args],
            cwd=self.path,
            env=env,
            start_new_session=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            stdout, _ = process.communicate(timeout=remaining)
        except BaseException:
            try:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait(timeout=10)
                _verify_group_exit(process.pid)
            except BaseException as exc:
                raise UnresolvedTerraformProcess(
                    "Terraform process group not proven stopped"
                ) from exc
            raise
        _verify_group_exit(process.pid)
        require(process.returncode == 0, "Terraform command failed: " + args[0])
        return stdout

    def variables(self, *, bucket, release_id, workgroup_id=None):
        values = {
            "aws_region": REGION,
            "vpc_id": VPC,
            "serving_bucket_name": bucket,
            "serving_release_id": release_id,
            "approved_copy_workgroup_id": workgroup_id,
        }
        (self.path / "approved.tfvars.json").write_text(json.dumps(values))

    def inventory(self):
        state = json.loads(self.call("show", "-json"))
        require(type(state) is dict, "Unexpected Terraform state")
        return inventory_from_values(state.get("values"))

    def plan(self, *, bucket, release_id, workgroup_id=None):
        self.variables(bucket=bucket, release_id=release_id, workgroup_id=workgroup_id)
        self.call(
            "plan",
            "-input=false",
            "-lock-timeout=30s",
            "-var-file=approved.tfvars.json",
            "-out=approved.tfplan",
            "-no-color",
        )
        raw = self.call("show", "-json", "approved.tfplan")
        verify_plan(
            json.loads(raw),
            bucket=bucket,
            release_id=release_id,
            workgroup_id=workgroup_id,
        )
        return hashlib.sha256((self.path / "approved.tfplan").read_bytes()).hexdigest()

    def apply(self, digest):
        require(
            hashlib.sha256((self.path / "approved.tfplan").read_bytes()).hexdigest()
            == digest,
            "Terraform saved plan changed",
        )
        self.call(
            "apply", "-input=false", "-lock-timeout=30s", "-no-color", "approved.tfplan"
        )

    def target(self):
        output = json.loads(self.call("output", "-json", "serving_deployment"))
        target = ApprovedDeployment(
            workgroup_name=output["workgroup_name"],
            workgroup_arn=output["workgroup_arn"],
            namespace_arn=output["namespace_arn"],
            copy_role_arn=output["copy_role_arn"],
            database=output["database"],
            journal_arn=JOURNAL,
        )
        require(
            target.account == ACCOUNT
            and target.workgroup_name == WORKGROUP
            and target.copy_role_arn == f"arn:aws:iam::{ACCOUNT}:role/{COPY_ROLE}"
            and target.database == "nyc_v2",
            "Unexpected Terraform deployment output",
        )
        return target, output


def provision(*, runtime, deploy, gate, bucket, release_id, checkpoint, module_path):
    """Do not enable until B4 has wired bounded cleanup for every failure."""
    from dataclasses import asdict
    from scripts.redshift_cloud_integration import (
        API_CONFIG,
        verify_identity,
        DEPLOYMENT_ROLE,
    )
    import boto3

    source = boto3.Session(profile_name="nyc-v2", region_name=REGION)
    verify_source_identity(source)
    identity = deploy.client("sts", config=API_CONFIG).get_caller_identity()
    require(
        identity["Account"] == ACCOUNT
        and identity["Arn"].startswith(
            f"arn:aws:sts::{ACCOUNT}:assumed-role/{DEPLOYMENT_ROLE}/"
        ),
        "Unexpected deployment role",
    )
    if source_mode() == INSTANCE:
        require(identity["Arn"] == f"arn:aws:sts::{ACCOUNT}:assumed-role/{DEPLOYMENT_ROLE}/nyc-v2-ec2-deploy",
                "Unexpected EC2 deployment session")
    redshift = deploy.client("redshift-serverless", config=API_CONFIG)
    dynamodb = runtime.client("dynamodb", config=API_CONFIG)
    gate()
    verify_stack_absent(deploy)
    gate()
    with TemporaryDirectory(prefix="nyc-v2-terraform-") as directory:
        tf = Terraform(module_path, gate=gate, directory=directory)
        tf.call("init", "-input=false", "-lockfile=readonly", "-no-color")
        digest = tf.plan(bucket=bucket, release_id=release_id)
        checkpoint(
            "PROVISION_INTENT",
            {
                "account": ACCOUNT,
                "region": REGION,
                "release_id": release_id,
                "namespace": NAMESPACE,
                "workgroup": WORKGROUP,
                "plan_sha256": digest,
            },
        )
        applied = False
        try:
            tf.apply(digest)
            applied = True
            target, output = tf.target()
            require(
                output["bucket"] == bucket and output["release_id"] == release_id,
                "Terraform release output mismatch",
            )
            inventory = tf.inventory()
            require(
                set(inventory) == ADDRESSES, "Provisioned state inventory incomplete"
            )
            checkpoint("PROVISIONED", {**asdict(target), "resources": inventory})
        except UnresolvedTerraformProcess:
            raise
        except Exception:
            # A returned successful saved-plan apply proves this operation
            # made the state transition. A failed apply (including a stale
            # plan) may instead expose another writer's state. Do not adopt
            # that inventory, even in the original worker.
            if applied:
                try:
                    checkpoint("PARTIAL_INVENTORY", {"resources": tf.inventory()})
                except Exception:
                    # Missing evidence blocks automatic deletion.
                    pass
            raise
        verify_identity(deploy, DEPLOYMENT_ROLE, target)
        verify_deployment(redshift, dynamodb, target=target)
        workgroup_id = target.workgroup_arn.rsplit("/", 1)[-1]
        require(
            re.fullmatch(r"[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}", workgroup_id),
            "Unexpected workgroup UUID",
        )
        digest = tf.plan(
            bucket=bucket, release_id=release_id, workgroup_id=workgroup_id
        )
        tf.apply(digest)
        final, _ = tf.target()
        require(final == target, "Deployment changed during trust binding")
        require(tf.inventory() == inventory, "Terraform resource identities changed")
        deployment = verify_deployment(redshift, dynamodb, target=target)
        require(deployment["namespace_name"] == NAMESPACE, "Unexpected namespace")
        checkpoint("TRUST_BOUND", {"plan_sha256": digest, "deployment": deployment})
        return target, deployment
