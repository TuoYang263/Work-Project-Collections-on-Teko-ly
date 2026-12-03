"""R4.4C: controlled cloud integration for NYC V2."""

import hashlib
import json

from contextlib import closing

from scripts.redshift_copy_plan import (
    BUCKET,
    SHA256,
    RELEASE_PATTERN,
    build_copy_plan,
    matches,
    require,
)

from scripts.serving_snapshot_integrity import (
    json_bytes,
)

CHUNK_BYTES = 1024 * 1024

MAX_MANIFEST_BYTES = 64 * 1024

DEFAULT_MAX_RELEASE_BYTES = 32 * 1024 * 1024

DEFAULT_MAX_FILE_BYTES = 32 * 1024 * 1024


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def read_s3_object(
    s3,
    bucket,
    key,
    *,
    limit,
    collect=True,
    expected_size=None,
):
    """Stream an S3 object and calculate its SHA256."""

    response = s3.get_object(
        Bucket=bucket,
        Key=key,
    )

    hasher = hashlib.sha256()

    received = 0

    payload = bytearray() if collect else None

    with closing(response["Body"]) as body:

        size = response["ContentLength"]

        require(
            type(size) is int and 0 <= size <= limit,
            f"Object exceeds size limit: {key}",
        )

        if expected_size is not None:

            require(
                size == expected_size,
                f"Object size mismatch: {key}",
            )

        while chunk := body.read(CHUNK_BYTES):

            received += len(chunk)

            require(
                received <= size,
                f"Unexpected object length: {key}",
            )

            hasher.update(chunk)

            if payload is not None:

                payload.extend(chunk)

    require(
        received == size,
        f"Incomplete S3 object: {key}",
    )

    return (
        bytes(payload) if payload is not None else None,
        hasher.hexdigest(),
        received,
    )


def verify_parquet(
    s3,
    bucket,
    file,
    *,
    collect=False,
):

    prefix = f"s3://{bucket}/"

    url = file["url"]

    require(
        url.startswith(prefix),
        "Unexpected Parquet bucket",
    )

    key = url[len(prefix) :]

    raw, actual_sha256, size = read_s3_object(
        s3,
        bucket,
        key,
        limit=file["size_bytes"],
        expected_size=file["size_bytes"],
        collect=collect,
    )

    require(
        actual_sha256 == file["sha256"],
        f"Parquet integrity mismatch: {key}",
    )

    return raw, size


def prepare_release(
    s3,
    *,
    bucket,
    release_id,
    approved_manifest_sha256,
    approved_plan_sha256,
    max_release_bytes=DEFAULT_MAX_RELEASE_BYTES,
    max_file_bytes=DEFAULT_MAX_FILE_BYTES,
):
    """Verify a release without retaining all Parquet bytes."""

    require(
        matches(BUCKET, bucket),
        "Invalid bucket",
    )

    require(
        matches(RELEASE_PATTERN, release_id),
        "Invalid release ID",
    )

    require(
        matches(SHA256, approved_manifest_sha256)
        and matches(SHA256, approved_plan_sha256),
        "Invalid approved SHA256",
    )

    require(
        type(max_release_bytes) is int
        and max_release_bytes > 0
        and type(max_file_bytes) is int
        and max_file_bytes > 0,
        "Invalid download limits",
    )

    prefix = f"serving/releases/{release_id}"

    manifest_bytes, _, manifest_size = read_s3_object(
        s3,
        bucket,
        f"{prefix}/release_manifest.json",
        limit=MAX_MANIFEST_BYTES,
    )

    plan = build_copy_plan(
        manifest_bytes,
        approved_sha256=approved_manifest_sha256,
        bucket=bucket,
        release_id=release_id,
    )

    plan_bytes = (
        json.dumps(
            plan,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")

    require(
        digest(plan_bytes) == approved_plan_sha256,
        "Plan SHA256 mismatch",
    )

    files = [file for table in plan["tables"] for file in table["files"]]

    total_bytes = sum(file["size_bytes"] for file in files)

    require(
        total_bytes <= max_release_bytes,
        "Release exceeds approved download limit",
    )

    require(
        all(file["size_bytes"] <= max_file_bytes for file in files),
        "Parquet exceeds single-file limit",
    )

    verified_files = {}

    verified_objects = 1

    verified_bytes = manifest_size

    uri_prefix = f"s3://{bucket}/"

    for table in plan["tables"]:

        manifest_key = table["copy_manifest"][len(uri_prefix) :]

        raw, _, size = read_s3_object(
            s3,
            bucket,
            manifest_key,
            limit=MAX_MANIFEST_BYTES,
        )

        require(
            raw == json_bytes(table["expected_copy_manifest"]),
            "COPY manifest mismatch",
        )

        verified_objects += 1

        verified_bytes += size

        for file in table["files"]:

            _, size = verify_parquet(
                s3,
                bucket,
                file,
                collect=False,
            )

            # Retain metadata only.

            verified_files[file["url"]] = dict(file)

            verified_objects += 1

            verified_bytes += size

    def read_bytes(url):
        """Read one verified file on demand."""

        require(
            url in verified_files,
            "Unverified Parquet URL",
        )

        file = verified_files[url]

        raw, _ = verify_parquet(
            s3,
            bucket,
            file,
            collect=True,
        )

        return raw

    return {
        "manifest_bytes": manifest_bytes,
        "plan_bytes": plan_bytes,
        "read_bytes": read_bytes,
        "evidence": {
            "gold_release_id": release_id,
            "manifest_sha256": approved_manifest_sha256,
            "plan_sha256": approved_plan_sha256,
            "tables": len(plan["tables"]),
            "parquet_count": len(verified_files),
            "parquet_bytes": total_bytes,
            "verified_objects": verified_objects,
            "verified_bytes": verified_bytes,
            "max_release_bytes": max_release_bytes,
            "max_file_bytes": max_file_bytes,
            "expected_rows": sum(table["expected_rows"] for table in plan["tables"]),
            "verification_mode": "STREAMING_SHA256",
            "reader_mode": "ON_DEMAND",
            "status": "SOURCE_VERIFIED",
            "publication_allowed": False,
        },
    }
