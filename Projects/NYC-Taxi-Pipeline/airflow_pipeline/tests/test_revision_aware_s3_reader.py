import base64
import hashlib
import json

from datetime import datetime
from io import BytesIO
from pathlib import Path
from unittest.mock import MagicMock

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts.load_nyc_yellow_taxi_data import generate_url
from scripts.s3_raw_reader import (
    read_raw_manifest,
    download_versioned_raw,
)


@pytest.fixture
def revision():
    output = BytesIO()

    pq.write_table(
        pa.table({
            "tpep_pickup_datetime": [
                datetime(2026, 1, 15, 10)
            ],
            "tpep_dropoff_datetime": [
                datetime(2026, 1, 15, 10, 20)
            ],
            "PULocationID": [100],
            "DOLocationID": [200],
        }),
        output,
    )

    raw = output.getvalue()

    digest = hashlib.sha256(raw).hexdigest()

    checksum = base64.b64encode(
        bytes.fromhex(digest)
    ).decode("ascii")

    key = (
        "raw/nyc_tlc/yellow/revisions/"
        f"2026/01/{digest}.parquet"
    )

    reference = {
        "data_month": "2026-01",
        "bucket": "test-bucket",
        "sha256": digest,
        "raw_key": key,
        "raw_version_id": "raw-v1",
        "manifest_key": f"{key}.manifest.json",
        "manifest_version_id": "manifest-v1",
    }

    manifest = {
        "schema_version": 2,
        "source": "NYC TLC Yellow Taxi",
        "source_url": generate_url(2026, 1),
        "data_month": "2026-01",
        "sha256": digest,
        "s3": {
            "bucket": "test-bucket",
            "key": key,
            "version_id": "raw-v1",
            "size_bytes": len(raw),
            "checksum_sha256": checksum,
            "encryption": "AES256",
        },
        "verification": {
            "scope": "local_vs_s3",
            "result": "PASS",
        },
    }

    return reference, manifest, raw


def fake_client(
    reference,
    manifest,
    raw,
    manifest_version="manifest-v1",
    raw_version="raw-v1",
):
    client = MagicMock()

    def get_object(**kwargs):
        if kwargs["Key"] == reference["manifest_key"]:
            return {
                "Body": BytesIO(
                    json.dumps(manifest).encode()
                ),
                "VersionId": manifest_version,
            }

        return {
            "Body": BytesIO(raw),
            "VersionId": raw_version,
        }

    client.get_object.side_effect = get_object

    return client


def test_reads_exact_manifest_version(revision):
    reference, manifest, raw = revision

    client = fake_client(reference, manifest, raw)

    assert read_raw_manifest(
        client, reference
    ) == manifest

    client.get_object.assert_called_once_with(
        Bucket=reference["bucket"],
        Key=reference["manifest_key"],
        VersionId="manifest-v1",
    )


def test_download_exact_raw_version(
    revision, tmp_path
):
    reference, manifest, raw = revision

    client = fake_client(reference, manifest, raw)

    path = download_versioned_raw(
        client, reference, tmp_path
    )

    assert Path(path).read_bytes() == raw

    assert client.get_object.call_count == 2

    assert client.get_object.call_args.kwargs == {
        "Bucket": reference["bucket"],
        "Key": reference["raw_key"],
        "VersionId": "raw-v1",
    }

    assert not list(tmp_path.glob("*.part"))


@pytest.mark.parametrize(
    "field",
    [
        "sha256",
        "manifest_version_id",
        "raw_version_id",
    ],
)
def test_missing_identity(revision, field):
    reference, manifest, raw = revision

    del reference[field]

    client = fake_client(reference, manifest, raw)

    with pytest.raises(ValueError):
        read_raw_manifest(client, reference)

    client.get_object.assert_not_called()


@pytest.mark.parametrize(
    "field,value",
    [
        ("sha256", "invalid"),
        ("manifest_version_id", "null"),
        ("raw_version_id", ""),
        ("raw_key", "raw/incorrect.parquet"),
        ("manifest_key", "raw/incorrect.json"),
    ],
)
def test_invalid_reference(
    revision, field, value
):
    reference, manifest, raw = revision

    reference[field] = value

    client = fake_client(reference, manifest, raw)

    with pytest.raises(ValueError):
        read_raw_manifest(client, reference)

    client.get_object.assert_not_called()


@pytest.mark.parametrize(
    "field,value",
    [
        ("schema_version", 1),
        ("data_month", "2026-02"),
        ("sha256", "b" * 64),
        ("source_url", "https://example.com"),
        ("source", "Unknown"),
    ],
)
def test_invalid_manifest(
    revision, field, value
):
    reference, manifest, raw = revision

    manifest[field] = value

    client = fake_client(reference, manifest, raw)

    with pytest.raises(ValueError):
        read_raw_manifest(client, reference)


@pytest.mark.parametrize(
    "field,value",
    [
        ("checksum_sha256", "wrong"),
        ("version_id", "raw-v2"),
        ("size_bytes", 0),
        ("bucket", "other-bucket"),
        ("key", "raw/other.parquet"),
        ("encryption", "incorrect"),
    ],
)
def test_invalid_manifest_metadata(
    revision, field, value
):
    reference, manifest, raw = revision

    manifest["s3"][field] = value

    client = fake_client(reference, manifest, raw)

    with pytest.raises(ValueError):
        read_raw_manifest(client, reference)


def test_wrong_manifest_version(revision):
    reference, manifest, raw = revision

    client = fake_client(
        reference,
        manifest,
        raw,
        manifest_version="manifest-v2",
    )

    with pytest.raises(
        ValueError,
        match="unexpected manifest version",
    ):
        read_raw_manifest(client, reference)


def test_wrong_raw_version(revision, tmp_path):
    reference, manifest, raw = revision

    client = fake_client(
        reference,
        manifest,
        raw,
        raw_version="raw-v2",
    )

    with pytest.raises(
        ValueError,
        match="unexpected raw version",
    ):
        download_versioned_raw(
            client, reference, tmp_path
        )

    assert not list(tmp_path.iterdir())


def test_corrupt_raw_content(revision, tmp_path):
    reference, manifest, raw = revision

    corrupt = bytes([raw[0] ^ 1]) + raw[1:]

    client = fake_client(
        reference, manifest, corrupt
    )

    with pytest.raises(
        ValueError,
        match="SHA-256 mismatch",
    ):
        download_versioned_raw(
            client, reference, tmp_path
        )

    assert not list(tmp_path.iterdir())


def test_truncated_raw_content(revision, tmp_path):
    reference, manifest, raw = revision

    client = fake_client(
        reference, manifest, raw[:-1]
    )

    with pytest.raises(
        ValueError,
        match="size mismatch",
    ):
        download_versioned_raw(
            client, reference, tmp_path
        )

    assert not list(tmp_path.iterdir())


def test_manifest_unavailable(revision, tmp_path):
    reference, _, _ = revision

    client = MagicMock()

    client.get_object.side_effect = RuntimeError(
        "Requested manifest version unavailable"
    )

    with pytest.raises(
        RuntimeError,
        match="manifest version unavailable",
    ):
        download_versioned_raw(
            client, reference, tmp_path
        )

    assert client.get_object.call_count == 1
    assert not list(tmp_path.iterdir())



TEST_PREFIX = "tmp/integration/r61d/" + "a" * 32

PRODUCTION_PREFIX = "raw/nyc_tlc/yellow/revisions"


def isolated_revision(revision):
    reference, manifest, raw = revision

    key = reference["raw_key"].replace(
        PRODUCTION_PREFIX,
        TEST_PREFIX,
        1,
    )

    reference["raw_key"] = key
    reference["manifest_key"] = (
        f"{key}.manifest.json"
    )

    manifest["s3"]["key"] = key

    return reference, manifest, raw


def test_isolated_manifest_read(revision):
    reference, manifest, raw = isolated_revision(
        revision
    )

    client = fake_client(
        reference, manifest, raw
    )

    result = read_raw_manifest(
        client,
        reference,
        prefix=TEST_PREFIX,
    )

    assert result == manifest

    client.get_object.assert_called_once_with(
        Bucket=reference["bucket"],
        Key=reference["manifest_key"],
        VersionId=reference["manifest_version_id"],
    )


def test_isolated_raw_download(revision, tmp_path):
    reference, manifest, raw = isolated_revision(
        revision
    )

    client = fake_client(
        reference, manifest, raw
    )

    path = download_versioned_raw(
        client,
        reference,
        tmp_path,
        prefix=TEST_PREFIX,
    )

    assert Path(path).read_bytes() == raw
    assert client.get_object.call_count == 2

    assert client.get_object.call_args.kwargs == {
        "Bucket": reference["bucket"],
        "Key": reference["raw_key"],
        "VersionId": reference["raw_version_id"],
    }


def test_default_rejects_test_reference(revision):
    reference, manifest, raw = isolated_revision(
        revision
    )

    client = fake_client(
        reference, manifest, raw
    )

    with pytest.raises(
        ValueError,
        match="key mismatch",
    ):
        read_raw_manifest(client, reference)

    client.get_object.assert_not_called()


def test_isolated_reader_rejects_production_reference(
    revision,
):
    reference, manifest, raw = revision

    client = fake_client(
        reference, manifest, raw
    )

    with pytest.raises(
        ValueError,
        match="key mismatch",
    ):
        read_raw_manifest(
            client,
            reference,
            prefix=TEST_PREFIX,
        )

    client.get_object.assert_not_called()


def test_isolated_reader_rejects_other_test_run(
    revision,
):
    reference, manifest, raw = isolated_revision(
        revision
    )

    client = fake_client(
        reference, manifest, raw
    )

    other_prefix = (
        "tmp/integration/r61d/" + "b" * 32
    )

    with pytest.raises(
        ValueError,
        match="key mismatch",
    ):
        read_raw_manifest(
            client,
            reference,
            prefix=other_prefix,
        )

    client.get_object.assert_not_called()


@pytest.mark.parametrize(
    "prefix",
    [
        "",
        None,
        "raw",
        "tmp/integration",
        "tmp/integration/r61d",
        "tmp/integration/r61d/../raw",
        "tmp/integration/r61d/invalid",
        TEST_PREFIX + "/",
    ],
)
def test_invalid_reader_prefix(revision, prefix):
    reference, manifest, raw = revision

    client = fake_client(
        reference, manifest, raw
    )

    with pytest.raises(
        ValueError,
        match="Invalid revision prefix",
    ):
        read_raw_manifest(
            client,
            reference,
            prefix=prefix,
        )

    client.get_object.assert_not_called()


def test_isolated_reader_rejects_legacy_reference():
    key = (
        "raw/nyc_tlc/yellow/2024/01/"
        "yellow_tripdata_2024-01.parquet"
    )

    reference = {
        "data_month": "2024-01",
        "bucket": "test-bucket",
        "raw_key": key,
        "raw_version_id": "raw-v1",
        "manifest_key": f"{key}.manifest.json",
    }

    client = MagicMock()

    with pytest.raises(
        ValueError,
        match="Legacy references are not allowed",
    ):
        read_raw_manifest(
            client,
            reference,
            prefix=TEST_PREFIX,
        )

    client.get_object.assert_not_called()
