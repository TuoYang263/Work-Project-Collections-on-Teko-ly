"""Verify version-pinned raw objects and manifests before compute admission."""

import base64
import json

from scripts.refresh_state import RefreshStateError


def verify_remote_pins(client, pending, bucket):
    sources = {s.metadata.data_month: s for s in pending.candidate.sources}
    pins = pending.raw_references
    if len(pins) != len(sources) or {r.data_month for r in pins} != set(sources):
        raise RefreshStateError("Incomplete raw pins")
    for ref in pins:
        source = sources[ref.data_month]
        if ref.bucket != bucket or ref.sha256 != source.sha256:
            raise RefreshStateError("Raw pin identity mismatch")
        checksum = base64.b64encode(bytes.fromhex(ref.sha256)).decode("ascii")
        head = client.head_object(
            Bucket=bucket,
            Key=ref.raw_key,
            VersionId=ref.raw_version_id,
            ChecksumMode="ENABLED",
        )
        if (
            head.get("VersionId") != ref.raw_version_id
            or head.get("ContentLength") != source.metadata.size_bytes
            or head.get("ChecksumSHA256") != checksum
            or head.get("ServerSideEncryption") != "AES256"
        ):
            raise RefreshStateError("Raw object verification failed")
        response = client.get_object(
            Bucket=bucket, Key=ref.manifest_key, VersionId=ref.manifest_version_id
        )
        body = response["Body"]
        try:
            if response.get("VersionId") != ref.manifest_version_id:
                raise RefreshStateError("Manifest version mismatch")
            payload = body.read(65537)
            if len(payload) > 65536:
                raise RefreshStateError("Manifest too large")
            manifest = json.loads(payload)
        finally:
            body.close()
        expected = {
            "schema_version": 2,
            "source": "NYC TLC Yellow Taxi",
            "source_url": source.metadata.url,
            "data_month": ref.data_month,
            "sha256": ref.sha256,
            "s3": {
                "bucket": bucket,
                "key": ref.raw_key,
                "version_id": ref.raw_version_id,
                "size_bytes": source.metadata.size_bytes,
                "checksum_sha256": checksum,
                "encryption": "AES256",
            },
            "verification": {"scope": "local_vs_s3", "result": "PASS"},
        }
        if manifest != expected:
            raise RefreshStateError("Manifest identity mismatch")
