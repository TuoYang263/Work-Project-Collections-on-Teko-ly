import base64
import hashlib
from unittest.mock import Mock

import pytest
from botocore.exceptions import ClientError

from scripts import revision_aware_s3_ingestion as mod
from scripts.revision_aware_downloader import StagedRevision
from scripts.source_change_detection import VerifiedSource
from scripts.source_discovery import SourceMetadata


@pytest.fixture
def setup(tmp_path, monkeypatch):

    body = b"example parquet bytes"
    digest = hashlib.sha256(body).hexdigest()

    path = tmp_path / f"{digest}.parquet"
    path.write_bytes(body)

    source = SourceMetadata(
        "2026-10",
        mod.generate_url(2026, 10),
        '"etag"',
        "date",
        len(body),
    )

    staged = StagedRevision(
        path,
        VerifiedSource(source, digest),
    )

    remote = dict(
        size=len(body),
        checksum_sha256=base64.b64encode(
            bytes.fromhex(digest)
        ).decode(),
        version_id="v1",
        encryption="AES256",
    )

    client = Mock()

    client.put_object.return_value = {
        "VersionId": "v1",
    }

    monkeypatch.setattr(
        mod,
        "_valid_parquet",
        lambda path: True,
    )

    head = Mock(return_value=remote)

    publish = Mock(
        return_value={
            "status": "PUBLISHED",
            "version_id": "m1",
        }
    )

    monkeypatch.setattr(
        mod,
        "get_raw_object_metadata",
        head,
    )

    monkeypatch.setattr(
        mod,
        "publish_raw_manifest",
        publish,
    )

    return staged, remote, client, head, publish


def test_reuse(setup):

    staged, remote, client, head, publish = setup

    result = mod.ingest_revision(
        client,
        "bucket",
        staged,
    )

    assert result["raw_status"] == "REUSED"

    assert result["raw_key"].endswith(
        staged.path.name
    )

    assert result["manifest_version_id"] == "m1"

    client.put_object.assert_not_called()

    assert (
        publish.call_args.args[3]["sha256"]
        == staged.verified_source.sha256
    )


def test_upload(setup):

    staged, remote, client, head, publish = setup

    head.side_effect = [None, remote]

    assert (
        mod.ingest_revision(
            client,
            "bucket",
            staged,
        )["raw_status"]
        == "UPLOADED"
    )

    args = client.put_object.call_args.kwargs

    assert args["IfNoneMatch"] == "*"

    assert (
        args["ChecksumSHA256"]
        == remote["checksum_sha256"]
    )

    assert args["ContentLength"] == remote["size"]


def test_race(setup):

    staged, remote, client, head, publish = setup

    head.side_effect = [None, remote]

    client.put_object.side_effect = ClientError(
        {
            "Error": {
                "Code": "PreconditionFailed",
            }
        },
        "PutObject",
    )

    assert (
        mod.ingest_revision(
            client,
            "bucket",
            staged,
        )["raw_status"]
        == "REUSED_AFTER_RACE"
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("size", 0),
        ("checksum_sha256", "wrong"),
        ("version_id", None),
        ("version_id", "null"),
        ("encryption", "wrong"),
    ],
)
def test_remote_mismatch(setup, field, value):

    staged, remote, client, head, publish = setup

    remote[field] = value

    with pytest.raises(ValueError):
        mod.ingest_revision(
            client,
            "bucket",
            staged,
        )

    publish.assert_not_called()


def test_local_mutation(setup):

    staged, remote, client, head, publish = setup

    staged.path.write_bytes(
        b"x" * remote["size"]
    )

    with pytest.raises(ValueError):
        mod.ingest_revision(
            client,
            "bucket",
            staged,
        )

    head.assert_not_called()


def test_upload_version_mismatch(setup):

    staged, remote, client, head, publish = setup

    head.side_effect = [None, remote]

    client.put_object.return_value = {
        "VersionId": "other",
    }

    with pytest.raises(ValueError):
        mod.ingest_revision(
            client,
            "bucket",
            staged,
        )

    publish.assert_not_called()


def test_manifest_failure(setup):

    staged, remote, client, head, publish = setup

    publish.side_effect = RuntimeError("failure")

    with pytest.raises(RuntimeError):
        mod.ingest_revision(
            client,
            "bucket",
            staged,
        )


def test_access_denied(setup):

    staged, remote, client, head, publish = setup

    head.side_effect = [None]

    client.put_object.side_effect = ClientError(
        {
            "Error": {
                "Code": "AccessDenied",
            }
        },
        "PutObject",
    )

    with pytest.raises(ClientError):
        mod.ingest_revision(
            client,
            "bucket",
            staged,
        )

    publish.assert_not_called()
