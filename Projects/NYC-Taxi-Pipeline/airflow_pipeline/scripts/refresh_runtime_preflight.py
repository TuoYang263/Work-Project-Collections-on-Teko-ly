"""B5 runtime admission checks and explicitly invoked, read-only STS preflight.

The local guard never calls a credential helper, contacts AWS/SSH, runs a
Terraform plan, changes durable business state, or enables the scheduler.
A valid config is not proof of actual IAM grants or unattended renewal.
"""

import argparse
import configparser
import hashlib
import json
import os
import shlex
import shutil
import stat
import subprocess
from pathlib import Path

from scripts import refresh_authorization as auth
from scripts.redshift_cloud_integration import API_CONFIG, DEPLOYMENT_ROLE, RUNTIME_ROLE
from scripts.refresh_redshift_infrastructure import (
    ACCOUNT,
    REGION,
    MODULE_SHA256,
    configured_source_role,
    verify_source_identity,
)
from scripts.refresh_ssh_transport import SSHTransport
from scripts.refresh_aws_identity import EXTERNAL, INSTANCE, source_mode

SOURCE_PROFILE = "nyc-v2"
RUNTIME_PROFILE = "nyc-v2-runtime"
DEPLOY_PROFILE = "nyc-v2-deploy"
REQUIRED_PROFILES = {
    SOURCE_PROFILE: None,
    RUNTIME_PROFILE: RUNTIME_ROLE,
    DEPLOY_PROFILE: DEPLOYMENT_ROLE,
}
STATIC_OR_AMBIENT_CREDENTIALS = (
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "AWS_SECURITY_TOKEN",
    "AWS_WEB_IDENTITY_TOKEN_FILE",
    "AWS_ROLE_ARN",
    "AWS_CONTAINER_CREDENTIALS_RELATIVE_URI",
    "AWS_CONTAINER_CREDENTIALS_FULL_URI",
    "AWS_CONTAINER_AUTHORIZATION_TOKEN",
    "AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE",
)
TERRAFORM_VERSION = "1.14.6"


class PreflightDenied(RuntimeError):
    """Fixed local diagnostic, suitable for operator logs."""


def require(condition, message):
    if not condition:
        raise PreflightDenied(message)


def _file(path, label, *, private=False):
    require(path and Path(path).is_absolute(), f"Missing absolute {label} path")
    path = Path(path)
    require(
        path.is_file() and not path.is_symlink() and os.access(path, os.R_OK),
        f"Missing or unsafe {label} file",
    )
    mode = stat.S_IMODE(path.stat().st_mode)
    require(
        not mode & (0o077 if private else 0o022), f"Unsafe {label} file permissions"
    )
    return path


def validate_profiles(config_path, credentials_path, *, mode=EXTERNAL):
    """Only one explicitly configured renewable external source and two roles.

    The helper is an operator-installed, trusted executable. Do NOT execute it
    just to validate the local file. Renewal remains a live acceptance check.
    """
    require(mode in (EXTERNAL, INSTANCE), "Unknown AWS source mode")
    config = _file(config_path, "AWS profile configuration", private=True)
    credentials = _file(credentials_path, "empty AWS credentials", private=True)
    require(
        credentials.stat().st_size == 0,
        "The runtime AWS shared credentials file must be empty",
    )
    parser = configparser.ConfigParser(interpolation=None, strict=True)
    try:
        with config.open() as stream:
            parser.read_file(stream)
    except (OSError, configparser.Error, UnicodeError):
        raise RuntimeError("Invalid runtime AWS profile configuration") from None
    require(
        not parser.defaults()
        and set(parser.sections()) == {f"profile {name}" for name in REQUIRED_PROFILES},
        "Unexpected or missing AWS runtime profiles",
    )
    for name, role in REQUIRED_PROFILES.items():
        values = parser[f"profile {name}"]
        require(values.get("region") == REGION, "AWS profile region mismatch")
        if role is None:
            if mode == INSTANCE:
                # The SDK and Terraform backend use this named, region-only
                # profile directly. Only the instance provider may supply it.
                require(set(values) == {"region"}, "EC2 source profile must be region-only")
                continue
            require(
                set(values) == {"region", "credential_process"},
                "AWS source must use only a trusted credential_process",
            )
            try:
                args = shlex.split(values["credential_process"])
            except ValueError:
                raise RuntimeError("Invalid credential helper command") from None
            require(
                bool(args) and Path(args[0]).is_absolute(),
                "Credential helper must be an absolute executable",
            )
            helper = _file(args[0], "credential helper")
            require(os.access(helper, os.X_OK), "Credential helper is not executable")
        else:
            require(
                set(values)
                <= {
                    "region",
                    "role_arn",
                    "source_profile",
                    "credential_source",
                    "role_session_name",
                    "duration_seconds",
                }
                and values.get("role_arn") == f"arn:aws:iam::{ACCOUNT}:role/{role}"
                and (
                    (
                        mode == EXTERNAL
                        and values.get("source_profile") == SOURCE_PROFILE
                        and "credential_source" not in values
                    )
                    or (
                        mode == INSTANCE
                        and values.get("credential_source") == "Ec2InstanceMetadata"
                        and "source_profile" not in values
                    )
                ),
                "AWS role profile outside approved chain",
            )
            if mode == INSTANCE:
                expected_session = {
                    RUNTIME_PROFILE: "nyc-v2-ec2-runtime",
                    DEPLOY_PROFILE: "nyc-v2-ec2-deploy",
                }[name]
                require(values.get("role_session_name") == expected_session,
                        "Unexpected EC2 role session name")
            if "duration_seconds" in values:
                require(
                    values["duration_seconds"].isdigit()
                    and 900 <= int(values["duration_seconds"]) <= 3600,
                    "Invalid chained role session duration",
                )


def _tool_versions():
    for tool in ("terraform", "ssh"):
        require(shutil.which(tool), f"Required worker tool missing: {tool}")
    try:
        result = subprocess.run(
            ["terraform", "version", "-json"],
            capture_output=True,
            check=True,
            timeout=15,
            env={**os.environ, "CHECKPOINT_DISABLE": "1"},
        )
        actual = json.loads(result.stdout)["terraform_version"]
    except (OSError, ValueError, KeyError, subprocess.SubprocessError):
        raise RuntimeError("Could not verify local Terraform version") from None
    require(actual == TERRAFORM_VERSION, "Unexpected Terraform binary version")


def _module():
    value = os.getenv("NYC_V2_REDSHIFT_MODULE_PATH")
    require(value and Path(value).is_absolute(), "Missing trusted Terraform mount")
    for name, digest in MODULE_SHA256.items():
        source = Path(value) / name
        require(
            source.is_file() and not source.is_symlink(),
            "Missing trusted Terraform module file",
        )
        require(
            hashlib.sha256(source.read_text().encode()).hexdigest() == digest,
            "Terraform module content differs from B3 review",
        )


def validate_runtime_configuration(policy=None, *, require_enabled=True):
    """Fail closed before reserving/admitting a NEW automatic refresh."""
    path = _file(
        os.getenv("NYC_V2_REFRESH_POLICY_PATH"), "refresh authorization policy"
    )
    actual = auth.load_authorization_policy(path)
    require(
        policy is None or policy == actual, "Refresh policy changed during preflight"
    )
    require(
        actual.account_id == ACCOUNT
        and actual.role_name == RUNTIME_ROLE
        and actual.raw_bucket == os.getenv("NYC_V2_RAW_BUCKET")
        and actual.serving_bucket == os.getenv("NYC_V2_SERVING_BUCKET"),
        "Refresh authorization differs from B3 runtime scope",
    )
    flag = os.getenv("NYC_V2_REDSHIFT_RUNTIME_ENABLED", "false")
    require(flag in ("true", "false"), "Invalid Redshift runtime enable flag")
    require(
        not require_enabled or (actual.enabled and flag == "true"),
        "Full automatic runtime is not enabled",
    )
    require(
        not any(os.getenv(name) for name in STATIC_OR_AMBIENT_CREDENTIALS)
        and not any(
            value and name.startswith("AWS_ENDPOINT_URL")
            for name, value in os.environ.items()
        ),
        "Ambient AWS credentials or endpoint overrides are prohibited",
    )
    require(
        os.getenv("AWS_PROFILE") == RUNTIME_PROFILE
        and os.getenv("AWS_DEFAULT_PROFILE", RUNTIME_PROFILE) == RUNTIME_PROFILE
        and os.getenv("AWS_REGION") == REGION
        and os.getenv("AWS_DEFAULT_REGION", REGION) == REGION,
        "Unexpected runtime AWS environment",
    )
    mode = source_mode()
    require(
        os.getenv("AWS_EC2_METADATA_DISABLED") == ("false" if mode == INSTANCE else "true"),
        "Unexpected runtime metadata setting",
    )
    configured_source_role()
    validate_profiles(
        os.getenv("AWS_CONFIG_FILE"), os.getenv("AWS_SHARED_CREDENTIALS_FILE"), mode=mode
    )
    _tool_versions()
    _module()
    transport = SSHTransport.from_environment()
    require(
        not transport.use_agent, "Automatic SSH must not rely on an interactive agent"
    )
    _file(transport.identity_file, "delivery private key", private=True)
    _file(transport.known_hosts, "delivery known_hosts")
    transport.command()  # Validate command construction only; no connection.
    return actual


def before_new_candidate():
    """Don't strand a new candidate if enabled runtime/identity is broken."""
    path = auth.runtime_policy_path()
    if path is not None:
        policy = auth.load_authorization_policy(path)
        if policy.enabled:
            validate_runtime_configuration(policy)
            # A change was found, but no candidate has been reserved yet.
            # Verify all temporary identities before admitting any new work.
            verify_live_identities()


def verify_live_identities():
    """Explicit read-only STS request. Does not imply effective IAM permission review."""
    import boto3
    from botocore.credentials import RefreshableCredentials

    mode = source_mode()
    for profile, role in REQUIRED_PROFILES.items():
        session = boto3.Session(profile_name=profile, region_name=REGION)
        credentials = session.get_credentials()
        expected_method = (
            ("iam-role" if mode == INSTANCE else "custom-process")
            if role is None
            else "assume-role"
        )
        require(
            isinstance(credentials, RefreshableCredentials)
            and credentials.method == expected_method,
            "AWS profile did not return refreshable temporary credentials",
        )
        if role is None:
            verify_source_identity(session)
        else:
            identity = session.client("sts", config=API_CONFIG).get_caller_identity()
            require(
                identity["Account"] == ACCOUNT
                and identity["Arn"].startswith(
                    f"arn:aws:sts::{ACCOUNT}:assumed-role/{role}/"
                ),
                "AWS provider returned an unexpected role",
            )
            if mode == INSTANCE:
                expected_session = {
                    RUNTIME_PROFILE: "nyc-v2-ec2-runtime",
                    DEPLOY_PROFILE: "nyc-v2-ec2-deploy",
                }[profile]
                require(identity["Arn"] == f"arn:aws:sts::{ACCOUNT}:assumed-role/{role}/{expected_session}",
                        "Unexpected EC2 role session identity")
        print(f"{profile}: STS identity and refreshable SDK provider verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--aws", action="store_true", help="explicitly request read-only STS"
    )
    args = parser.parse_args()
    try:
        policy = validate_runtime_configuration(require_enabled=False)
        from scripts.refresh_state_store import RefreshStateStore

        state = RefreshStateStore().load()
        print("Local runtime configuration: PASS")
        print(f"Policy enabled: {policy.enabled}")
        print(
            f"Redshift runtime enabled: {os.getenv('NYC_V2_REDSHIFT_RUNTIME_ENABLED', 'false')}"
        )
        print(
            f"State revision: {state.revision}; owner present: {state.effective_owner is not None}; "
            f"pending candidate: {state.pending is not None}; committed: {state.committed is not None}"
        )
        if args.aws:
            verify_live_identities()
            print(
                "STS preflight: PASS; IAM scope and real credential renewal still need acceptance"
            )
        else:
            print("AWS and SSH not contacted")
    except Exception as exc:
        # External credential helpers and clients can include sensitive detail.
        # Do not echo arbitrary exception messages to operator/worker logs.
        if isinstance(exc, PreflightDenied):
            print(f"Preflight blocked: {exc}")
        else:
            print(f"Preflight blocked: {type(exc).__name__}")
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
