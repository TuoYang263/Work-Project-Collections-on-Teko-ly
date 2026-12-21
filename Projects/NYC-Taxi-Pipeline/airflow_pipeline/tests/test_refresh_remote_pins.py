import base64
import io
import json
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from scripts.refresh_remote_pins import verify_remote_pins
from scripts.refresh_state import RefreshStateError


@pytest.fixture
def remote():
    digest = "a" * 64
    checksum = base64.b64encode(bytes.fromhex(digest)).decode()
    metadata = NS(data_month="2026-01", size_bytes=100, url="https://example.com/data")
    ref = NS(
        data_month=metadata.data_month,
        bucket="test",
        sha256=digest,
        raw_key="raw",
        raw_version_id="v1",
        manifest_key="manifest",
        manifest_version_id="v2",
    )
    pending = NS(
        candidate=NS(sources=(NS(metadata=metadata, sha256=digest),)),
        raw_references=(ref,),
    )
    client = Mock()
    client.head_object.return_value = dict(
        VersionId="v1",
        ContentLength=100,
        ChecksumSHA256=checksum,
        ServerSideEncryption="AES256",
    )
    manifest = dict(
        schema_version=2,
        source="NYC TLC Yellow Taxi",
        source_url=metadata.url,
        data_month=metadata.data_month,
        sha256=digest,
        s3=dict(
            bucket="test",
            key="raw",
            version_id="v1",
            size_bytes=100,
            checksum_sha256=checksum,
            encryption="AES256",
        ),
        verification=dict(scope="local_vs_s3", result="PASS"),
    )
    body = io.BytesIO(json.dumps(manifest).encode())
    client.get_object.return_value = dict(VersionId="v2", Body=body)
    return client, pending, body


def test_valid_pins(remote):
    client, pending, body = remote
    verify_remote_pins(client, pending, "test")
    client.head_object.assert_called_once_with(
        Bucket="test", Key="raw", VersionId="v1", ChecksumMode="ENABLED"
    )
    client.get_object.assert_called_once_with(
        Bucket="test", Key="manifest", VersionId="v2"
    )
    assert body.closed


@pytest.mark.parametrize(
    "field", ["VersionId", "ContentLength", "ChecksumSHA256", "ServerSideEncryption"]
)
def test_bad_head(remote, field):
    client, pending, _ = remote
    client.head_object.return_value[field] = None
    with pytest.raises(RefreshStateError, match="Raw object verification failed"):
        verify_remote_pins(client, pending, "test")
    client.get_object.assert_not_called()


@pytest.mark.parametrize("failure", ["version", "identity", "oversize", "json"])
def test_bad_manifest(remote, failure):
    client, pending, body = remote
    if failure == "version":
        client.get_object.return_value["VersionId"] = "wrong"
    else:
        body.seek(0)
        body.truncate()
        body.write({"identity": b"{}", "oversize": b"x" * 65537, "json": b"!"}[failure])
        body.seek(0)
    with pytest.raises((RefreshStateError, json.JSONDecodeError)):
        verify_remote_pins(client, pending, "test")
    assert body.closed


def test_missing_pin(remote):
    client, pending, _ = remote
    pending.raw_references = ()
    with pytest.raises(RefreshStateError, match="Incomplete raw pins"):
        verify_remote_pins(client, pending, "test")
    client.head_object.assert_not_called()
