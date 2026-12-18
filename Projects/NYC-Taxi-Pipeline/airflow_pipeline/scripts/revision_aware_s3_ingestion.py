"""Publish immutable, content-addressed raw objects and manifests."""

from __future__ import annotations

import base64
import hashlib
import re
from pathlib import Path

from botocore.exceptions import ClientError

from scripts.revision_aware_downloader import StagedRevision
from scripts.load_nyc_yellow_taxi_data import (
    generate_url,
    _valid_parquet,
)
from scripts.s3_raw_ingestion import (
    get_raw_object_metadata,
    publish_raw_manifest,
)


DEFAULT_PREFIX = "raw/nyc_tlc/yellow/revisions"


def ingest_revision(
    s3_client,
    bucket: str,
    staged: StagedRevision,
    *,
    prefix: str = DEFAULT_PREFIX,
) -> dict:
    """Return a raw reference after object and manifest verification."""

    if prefix != DEFAULT_PREFIX and not re.fullmatch(
        r"tmp/integration/r61d/[0-9a-f]{32}", prefix
    ):
        raise ValueError("Invalid ingestion prefix")

    evidence = staged.verified_source
    source = evidence.metadata
    month, digest = source.data_month, evidence.sha256

    if not re.fullmatch(r"[0-9]{4}-(0[1-9]|1[0-2])", month):
        raise ValueError("Invalid source month")

    year, number = map(int, month.split("-"))

    if source.url != generate_url(year, number):
        raise ValueError("Unexpected source URL")

    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("Invalid digest")

    path = Path(staged.path)

    if (
        path.is_symlink()
        or not path.is_file()
        or path.name != f"{digest}.parquet"
        or not _valid_parquet(path)
    ):
        raise ValueError("Invalid staged revision")

    checksum = base64.b64encode(
        bytes.fromhex(digest)
    ).decode("ascii")

    key = (
        f"{prefix}/"
        f"{year:04d}/{number:02d}/{digest}.parquet"
    )

    manifest_key = f"{key}.manifest.json"

    with path.open("rb") as stream:

        if (
            path.stat().st_size != source.size_bytes
            or hashlib.file_digest(
                stream, "sha256"
            ).hexdigest() != digest
        ):
            raise ValueError("Staged content identity mismatch")

        stream.seek(0)

        remote = get_raw_object_metadata(
            s3_client,
            bucket,
            key,
        )

        status = "REUSED"
        uploaded_version = None

        if remote is None:
            try:
                response = s3_client.put_object(
                    Bucket=bucket,
                    Key=key,
                    Body=stream,
                    ContentLength=source.size_bytes,
                    IfNoneMatch="*",
                    ChecksumSHA256=checksum,
                    ServerSideEncryption="AES256",
                )

                uploaded_version = response.get("VersionId")

                if (
                    not uploaded_version
                    or uploaded_version == "null"
                ):
                    raise ValueError("S3 versioning required")

                status = "UPLOADED"

            except ClientError as exc:

                if (
                    exc.response.get(
                        "ResponseMetadata", {}
                    ).get("HTTPStatusCode") != 412
                    and exc.response.get(
                        "Error", {}
                    ).get("Code")
                    not in {"412", "PreconditionFailed"}
                ):
                    raise

                status = "REUSED_AFTER_RACE"

            remote = get_raw_object_metadata(
                s3_client,
                bucket,
                key,
            )

    if (
        remote is None
        or remote["size"] != source.size_bytes
        or remote["checksum_sha256"] != checksum
        or remote["encryption"] != "AES256"
        or not remote["version_id"]
        or remote["version_id"] == "null"
        or (
            uploaded_version is not None
            and remote["version_id"] != uploaded_version
        )
    ):
        raise ValueError("S3 revision verification failed")

    manifest = {
        "schema_version": 2,
        "source": "NYC TLC Yellow Taxi",
        "source_url": source.url,
        "data_month": month,
        "sha256": digest,
        "s3": {
            "bucket": bucket,
            "key": key,
            "version_id": remote["version_id"],
            "size_bytes": remote["size"],
            "checksum_sha256": checksum,
            "encryption": remote["encryption"],
        },
        "verification": {
            "scope": "local_vs_s3",
            "result": "PASS",
        },
    }

    published = publish_raw_manifest(
        s3_client,
        bucket,
        manifest_key,
        manifest,
    )

    if (
        not published.get("version_id")
        or published["version_id"] == "null"
    ):
        raise ValueError("Manifest versioning required")

    return {
        "data_month": month,
        "bucket": bucket,
        "sha256": digest,
        "raw_key": key,
        "raw_version_id": remote["version_id"],
        "raw_status": status,
        "manifest_key": manifest_key,
        "manifest_version_id": published["version_id"],
        "manifest_status": published["status"],
    }
