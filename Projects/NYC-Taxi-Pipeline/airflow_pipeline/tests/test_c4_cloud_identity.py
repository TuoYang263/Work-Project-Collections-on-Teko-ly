"""Offline C4 identity regression against the existing runtime preflight."""
from unittest.mock import Mock, patch

import pytest

from scripts import refresh_aws_identity as identity
from scripts import refresh_redshift_infrastructure as infra
from scripts import refresh_runtime_preflight as preflight
from test_refresh_runtime_preflight import local_runtime


def cloud_config(local_runtime, monkeypatch):
    config, creds, *_ = local_runtime
    project = __import__("pathlib").Path(__file__).resolve().parents[2]
    config.write_text((project / "cloud-runtime/aws-config.ec2.example").read_text())
    monkeypatch.setenv(identity.MODE_ENV, identity.INSTANCE)
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "false")
    monkeypatch.setenv("AWS_EC2_METADATA_V1_DISABLED", "true")
    monkeypatch.setenv("NYC_V2_SOURCE_ROLE", "NYCV2EC2SourceRole")
    return config, creds


def test_cloud_preflight_checks_local_files_only(local_runtime, monkeypatch):
    cloud_config(local_runtime, monkeypatch)
    with patch.object(preflight, "verify_live_identities", side_effect=AssertionError):
        assert preflight.validate_runtime_configuration().enabled


@pytest.mark.parametrize("bad", [
    "disabled", "v1", "metadata_endpoint", "both_sources", "wrong_source",
    "static_profile", "external_helper", "wrong_mode", "ambient", "legacy_session",
])
def test_cloud_rejects_bad_identity(local_runtime, monkeypatch, bad):
    config, _ = cloud_config(local_runtime, monkeypatch)
    if bad == "disabled":
        monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    elif bad == "v1":
        monkeypatch.delenv("AWS_EC2_METADATA_V1_DISABLED")
    elif bad == "metadata_endpoint":
        monkeypatch.setenv("AWS_EC2_METADATA_SERVICE_ENDPOINT", "http://example.test")
    elif bad == "both_sources":
        config.write_text(config.read_text().replace("credential_source = Ec2InstanceMetadata", "credential_source = Ec2InstanceMetadata\nsource_profile = nyc-v2"))
    elif bad == "wrong_source":
        config.write_text(config.read_text().replace("Ec2InstanceMetadata", "Environment"))
    elif bad == "static_profile":
        config.write_text(config.read_text().replace("[profile nyc-v2]\n", "[profile nyc-v2]\naws_access_key_id = fake\n"))
    elif bad == "external_helper":
        config.write_text(config.read_text().replace("[profile nyc-v2]\n", "[profile nyc-v2]\ncredential_process = /bin/false\n"))
    elif bad == "legacy_session":
        config.write_text(config.read_text().replace("nyc-v2-ec2-deploy", "nyc-v2-deploy"))
    elif bad == "wrong_mode":
        monkeypatch.setenv(identity.MODE_ENV, "auto")
    else:
        monkeypatch.setenv("AWS_SESSION_TOKEN", "fake")
    with pytest.raises(RuntimeError):
        preflight.validate_runtime_configuration()


def test_source_profile_uses_actual_sdk_imds_provider(local_runtime, monkeypatch):
    cloud_config(local_runtime, monkeypatch)
    import boto3
    from botocore.credentials import RefreshableCredentials
    from botocore.utils import InstanceMetadataFetcher
    # Stub the metadata transport, not botocore's credential provider chain.
    from datetime import datetime, timezone, timedelta
    count = 0

    def fake_metadata():
        nonlocal count
        count += 1
        return {
            "access_key": "SYNTHETIC" + str(count), "secret_key": "synthetic",
            "token": "synthetic", "expiry_time": (datetime.now(timezone.utc) + timedelta(seconds=60)).isoformat(),
            "role_name": "NYCV2EC2SourceRole",
        }

    mocked = Mock(side_effect=fake_metadata)
    monkeypatch.setattr(InstanceMetadataFetcher, "retrieve_iam_role_credentials", mocked)
    source = boto3.Session(profile_name="nyc-v2", region_name=infra.REGION).get_credentials()
    assert isinstance(source, RefreshableCredentials) and source.method == "iam-role"
    first = source.get_frozen_credentials()
    second = source.get_frozen_credentials()
    assert first.access_key.startswith("SYNTHETIC")
    assert first.access_key != second.access_key
    for profile in ("nyc-v2-runtime", "nyc-v2-deploy"):
        creds = boto3.Session(profile_name=profile, region_name=infra.REGION).get_credentials()
        assert isinstance(creds, RefreshableCredentials) and creds.method == "assume-role"
    assert mocked.call_count >= 3


def test_terraform_source_contract_preserves_external_and_ec2_modes():
    assert identity.terraform_metadata_environment({}) == {"AWS_EC2_METADATA_DISABLED": "true"}
    assert identity.terraform_metadata_environment({
        identity.MODE_ENV: identity.INSTANCE,
        "AWS_EC2_METADATA_DISABLED": "false",
        "AWS_EC2_METADATA_V1_DISABLED": "true",
    }) == {"AWS_EC2_METADATA_DISABLED": "false", "AWS_EC2_METADATA_V1_DISABLED": "true"}
    with pytest.raises(RuntimeError):
        identity.terraform_metadata_environment({identity.MODE_ENV: identity.INSTANCE})


@pytest.mark.parametrize("mode", [identity.EXTERNAL, identity.INSTANCE])
def test_terraform_subprocess_has_only_selected_identity(local_runtime, monkeypatch, tmp_path, mode):
    if mode == identity.INSTANCE:
        cloud_config(local_runtime, monkeypatch)
    else:
        monkeypatch.delenv(identity.MODE_ENV, raising=False)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "fake-not-forwarded")
    monkeypatch.setenv("TF_VAR_impostor", "fake-not-forwarded")
    receipt = Mock(expires_at=infra.time.time() + 60)
    tf = object.__new__(infra.Terraform)
    tf.path = tmp_path
    tf.gate = Mock(return_value=receipt)
    proc = Mock(returncode=0)
    proc.communicate.return_value = (b"{}", b"")
    with patch.object(infra.subprocess, "Popen", return_value=proc) as popen, patch.object(infra, "_verify_group_exit"):
        assert tf.call("show", "-json") == b"{}"
    env = popen.call_args.kwargs["env"]
    assert env["AWS_PROFILE"] == "nyc-v2"
    assert env["AWS_EC2_METADATA_DISABLED"] == ("false" if mode == identity.INSTANCE else "true")
    assert "AWS_ACCESS_KEY_ID" not in env and "TF_VAR_impostor" not in env
    if mode == identity.INSTANCE:
        assert env["TF_VAR_deployment_session_name"] == "nyc-v2-ec2-terraform"
    else:
        assert "TF_VAR_deployment_session_name" not in env
    assert (env.get("AWS_EC2_METADATA_V1_DISABLED") == "true") is (mode == identity.INSTANCE)
