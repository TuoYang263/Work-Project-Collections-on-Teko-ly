"""B5 local validation and simulated renewal; never access AWS or SSH."""

import json
import os
from pathlib import Path
from unittest.mock import Mock

import pytest

from scripts import refresh_authorization as auth
from scripts import refresh_runtime_preflight as preflight
from scripts import refresh_redshift_infrastructure as infra


def profile_text(helper):
    return f"""[profile nyc-v2]
region = {infra.REGION}
credential_process = {helper}

[profile nyc-v2-runtime]
region = {infra.REGION}
role_arn = arn:aws:iam::{infra.ACCOUNT}:role/NYCV2RuntimeRole
source_profile = nyc-v2
role_session_name = nyc-v2-runtime
duration_seconds = 3600

[profile nyc-v2-deploy]
region = {infra.REGION}
role_arn = arn:aws:iam::{infra.ACCOUNT}:role/NYCV2TerraformDeployRole
source_profile = nyc-v2
role_session_name = nyc-v2-deploy
"""


def write(path, content, mode=0o600):
    path.write_text(content)
    path.chmod(mode)
    return path


@pytest.fixture
def local_runtime(tmp_path, monkeypatch):
    helper = write(tmp_path / "helper", "#!/bin/sh\nexit 99\n", 0o700)
    config_path = write(tmp_path / "config", profile_text(helper))
    creds = write(tmp_path / "empty_credentials", "")
    policy = {
        "schema_version": 1,
        "enabled": True,
        "account_id": infra.ACCOUNT,
        "role_name": "NYCV2RuntimeRole",
        "raw_bucket": "raw-test-bucket",
        "serving_bucket": "serving-test-bucket",
        "run_timeout_seconds": 3600,
        "min_start_interval_seconds": 86400,
    }
    policy_path = write(tmp_path / "policy.json", json.dumps(policy))
    key = write(tmp_path / "key", "synthetic not a real key")
    known = write(tmp_path / "known_hosts", "synthetic host key")
    module = Path(__file__).resolve().parents[2] / "infra/redshift_serverless"
    env = {
        "AWS_CONFIG_FILE": config_path,
        "AWS_SHARED_CREDENTIALS_FILE": creds,
        "AWS_PROFILE": preflight.RUNTIME_PROFILE,
        "AWS_DEFAULT_PROFILE": preflight.RUNTIME_PROFILE,
        "AWS_REGION": infra.REGION,
        "AWS_DEFAULT_REGION": infra.REGION,
        "AWS_EC2_METADATA_DISABLED": "true",
        "NYC_V2_SOURCE_ROLE": "NYCV2RefreshSourceRole",
        "NYC_V2_REFRESH_POLICY_PATH": policy_path,
        "NYC_V2_RAW_BUCKET": policy["raw_bucket"],
        "NYC_V2_SERVING_BUCKET": policy["serving_bucket"],
        "NYC_V2_REDSHIFT_RUNTIME_ENABLED": "true",
        "NYC_V2_REDSHIFT_MODULE_PATH": module,
        "NYC_V2_DELIVERY_HOST": "example.test",
        "NYC_V2_DELIVERY_USER": "delivery",
        "NYC_V2_DELIVERY_IDENTITY_FILE": key,
        "NYC_V2_DELIVERY_KNOWN_HOSTS": known,
        "NYC_V2_DELIVERY_REMOTE_PROJECT": "/srv/nyc/airflow_pipeline",
        "NYC_V2_DELIVERY_REMOTE_PYTHON": "/srv/nyc/venv/bin/python",
        "NYC_V2_DELIVERY_CACHE_ROOT": "/srv/nyc/cache",
        "NYC_V2_DELIVERY_MAX_BYTES": "33554432",
        "NYC_V2_DELIVERY_USE_AGENT": "false",
    }
    for name in preflight.STATIC_OR_AMBIENT_CREDENTIALS:
        monkeypatch.delenv(name, raising=False)
    for name in os.environ.copy():
        if name.startswith("AWS_ENDPOINT_URL"):
            monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, str(value))
    versions = Mock()
    monkeypatch.setattr(preflight, "_tool_versions", versions)
    return config_path, creds, policy_path, policy, helper, key


def test_local_checks_do_not_execute_credential_helper(local_runtime, monkeypatch):
    process = Mock(side_effect=AssertionError("Must not start external process"))
    monkeypatch.setattr(preflight.subprocess, "run", process)
    result = preflight.validate_runtime_configuration()
    assert result.enabled
    process.assert_not_called()


@pytest.mark.parametrize(
    "bad",
    [
        "static_env",
        "role_env",
        "endpoint",
        "profile",
        "region",
        "source",
        "static_file",
        "extra_profile",
        "wrong_role",
        "sso",
        "bad_helper",
        "agent",
        "key_permissions",
        "module",
        "flag",
    ],
)
def test_bad_runtime_config_rejected_without_cloud(local_runtime, monkeypatch, bad):
    config, creds, _, _, helper, key = local_runtime
    if bad == "static_env":
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", "synthetic")
    elif bad == "role_env":
        monkeypatch.setenv("AWS_ROLE_ARN", "synthetic")
    elif bad == "endpoint":
        monkeypatch.setenv("AWS_ENDPOINT_URL_STS", "https://example.test")
    elif bad == "profile":
        monkeypatch.setenv("AWS_PROFILE", "developer")
    elif bad == "region":
        monkeypatch.setenv("AWS_REGION", "us-east-1")
    elif bad == "source":
        monkeypatch.setenv("NYC_V2_SOURCE_ROLE", "NYCV2RuntimeRole")
    elif bad == "static_file":
        creds.write_text("[default]\naws_access_key_id=synthetic\n")
    elif bad == "extra_profile":
        config.write_text(config.read_text() + "\n[default]\nregion=eu-central-1\n")
    elif bad == "wrong_role":
        config.write_text(
            config.read_text().replace("NYCV2TerraformDeployRole", "Admin")
        )
    elif bad == "sso":
        config.write_text(
            config.read_text().replace(
                f"credential_process = {helper}", "sso_session = developer"
            )
        )
    elif bad == "bad_helper":
        config.write_text(config.read_text().replace(str(helper), "relative-helper"))
    elif bad == "agent":
        monkeypatch.setenv("NYC_V2_DELIVERY_USE_AGENT", "true")
    elif bad == "key_permissions":
        key.chmod(0o644)
    elif bad == "module":
        monkeypatch.setenv("NYC_V2_REDSHIFT_MODULE_PATH", str(key.parent))
    elif bad == "flag":
        monkeypatch.setenv("NYC_V2_REDSHIFT_RUNTIME_ENABLED", "false")
    with pytest.raises(RuntimeError):
        preflight.validate_runtime_configuration()


def test_disabled_policy_preflight_is_read_only(local_runtime, monkeypatch):
    _, _, path, policy, _, _ = local_runtime
    path.write_text(json.dumps({**policy, "enabled": False}))
    monkeypatch.setenv("NYC_V2_REDSHIFT_RUNTIME_ENABLED", "false")
    assert not preflight.validate_runtime_configuration(require_enabled=False).enabled
    with pytest.raises(RuntimeError):
        preflight.validate_runtime_configuration()
    # Discovery-only mode does not request automatic runtime admission.
    assert preflight.before_new_candidate() is None


def test_source_identity_must_be_named_assumed_role(local_runtime):
    session = Mock()
    session.region_name = infra.REGION
    sts = session.client.return_value
    sts.get_caller_identity.return_value = {
        "Account": infra.ACCOUNT,
        "Arn": f"arn:aws:sts::{infra.ACCOUNT}:assumed-role/NYCV2RefreshSourceRole/test",
    }
    infra.verify_source_identity(session)
    sts.get_caller_identity.return_value["Arn"] = (
        f"arn:aws:iam::{infra.ACCOUNT}:user/Developer"
    )
    with pytest.raises(RuntimeError, match="source workload role"):
        infra.verify_source_identity(session)


def test_sdk_external_process_can_refresh_without_network(local_runtime, tmp_path):
    """Actual botocore provider, synthetic one-minute sessions; NOT live IAM proof."""
    import boto3
    from botocore.credentials import RefreshableCredentials

    config, _, _, _, helper, _ = local_runtime
    count = tmp_path / "invocations"
    write(
        helper,
        f"""#!/usr/bin/env python3
import datetime, json
from pathlib import Path
count = Path({str(count)!r})
n = int(count.read_text()) + 1 if count.exists() else 1
count.write_text(str(n))
print(json.dumps({{
    "Version": 1, "AccessKeyId": "SYNTHETIC" + str(n),
    "SecretAccessKey": "synthetic", "SessionToken": "synthetic",
    "Expiration": (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=60)).isoformat()
}}))
""",
        0o700,
    )
    config.write_text(profile_text(helper))
    session = boto3.Session(
        profile_name=preflight.SOURCE_PROFILE, region_name=infra.REGION
    )
    credentials = session.get_credentials()
    assert isinstance(credentials, RefreshableCredentials)
    assert credentials.method == "custom-process"
    first = credentials.get_frozen_credentials()
    second = credentials.get_frozen_credentials()
    assert int(count.read_text()) >= 2
    assert first.access_key != second.access_key


def test_changed_candidate_checks_all_identities_before_reservation(
    local_runtime, monkeypatch
):
    live = Mock(side_effect=RuntimeError("AWS identity unavailable"))
    monkeypatch.setattr(preflight, "verify_live_identities", live)
    with pytest.raises(RuntimeError, match="identity unavailable"):
        preflight.before_new_candidate()
    live.assert_called_once_with()


def test_runtime_overlay_preserves_existing_volumes_and_worker_only_credentials():
    import yaml

    project = Path(__file__).resolve().parents[2]
    compose = yaml.safe_load(
        (project / "docker-compose.nyc-v2-runtime.yaml").read_text()
    )
    for name in ("nyc-v2-control", "nyc-v2-delta"):
        assert compose["volumes"][name] == {"name": name, "external": True}
    worker = compose["services"]["airflow-worker"]
    for key in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"):
        assert worker["environment"][key] == ""
    assert worker["environment"]["NYC_V2_REDSHIFT_RUNTIME_ENABLED"].endswith(":-false}")
    assert worker["environment"]["NYC_V2_DELIVERY_USE_AGENT"] == "false"
    binds = [mount for mount in worker["volumes"] if mount["type"] == "bind"]
    assert {mount["target"] for mount in binds} == {
        "/run/nyc-v2",
        "/opt/nyc-v2/infra/redshift_serverless",
        "/opt/airflow/creds",
    }
    assert worker["environment"]["GOOGLE_APPLICATION_CREDENTIALS"] == ""
    isolation = next(
        mount for mount in binds if mount["target"] == "/opt/airflow/creds"
    )
    assert isolation["source"].startswith("${NYC_V2_EMPTY_GCP_DIR:?")
    assert isolation["read_only"] is True
    assert isolation["bind"]["create_host_path"] is False
    assert all(
        mount["read_only"] and not mount["bind"]["create_host_path"] for mount in binds
    )
    for service, spec in compose["services"].items():
        if service != "airflow-worker":
            assert "environment" not in spec
            assert not any(mount["type"] == "bind" for mount in spec["volumes"])
