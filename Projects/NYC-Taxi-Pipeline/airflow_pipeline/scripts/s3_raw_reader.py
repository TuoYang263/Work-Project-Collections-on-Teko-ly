"""Read and validate S3 raw manifests for Bronze."""
import re
import os
import json
import base64
import hashlib
import tempfile
from pathlib import Path

from scripts.load_nyc_yellow_taxi_data import generate_url
from scripts.revision_aware_s3_ingestion import DEFAULT_PREFIX

from scripts.s3_raw_ingestion import (
    build_raw_object_key,
    build_raw_manifest_key,
)
from scripts.load_nyc_yellow_taxi_data import _valid_parquet


def _validate_revision_prefix(prefix: str) -> None:
    if not isinstance(prefix, str):
        raise ValueError("Invalid revision prefix")

    if prefix == DEFAULT_PREFIX:
        return

    if not re.fullmatch(
        r"tmp/integration/r61d/[0-9a-f]{32}",
        prefix,
    ):
        raise ValueError("Invalid revision prefix")


def _require_version_id(value, field: str) -> str:
    if (
        not isinstance(value, str)
        or not value.strip()
        or value == "null"
    ):
        raise ValueError(f"Invalid {field}")

    return value


def read_raw_manifest(
    s3_client,
    reference: dict,
    *,
    prefix: str = DEFAULT_PREFIX,
) -> dict:
    """Verify legacy or revision-aware raw manifest."""

    _validate_revision_prefix(prefix)

    data_month = reference["data_month"]

    if (
        not isinstance(data_month, str)
        or not re.fullmatch(
            r"[0-9]{4}-(0[1-9]|1[0-2])",
            data_month,
        )
    ):
        raise ValueError("Invalid data month")

    year, month = map(int, data_month.split("-"))

    if year < 2009:
        raise ValueError("Invalid data month")

    raw_version = _require_version_id(
        reference.get("raw_version_id"),
        "raw_version_id",
    )

    bucket = reference.get("bucket")

    if not isinstance(bucket, str) or not bucket.strip():
        raise ValueError("Invalid S3 bucket")

    legacy_key = build_raw_object_key(year, month)

    # Legacy references remain supported only at the
    # exact legacy object path.
    is_revision = (
        reference.get("raw_key") != legacy_key
        or "sha256" in reference
    )

    if prefix != DEFAULT_PREFIX and not is_revision:
        raise ValueError(
            "Legacy references are not allowed "
            "under an integration prefix"
        )

    request = {"Bucket": bucket}

    if is_revision:
        digest = reference.get("sha256")

        if (
            not isinstance(digest, str)
            or not re.fullmatch(r"[0-9a-f]{64}", digest)
        ):
            raise ValueError("Invalid revision SHA-256")

        manifest_version = _require_version_id(
            reference.get("manifest_version_id"),
            "manifest_version_id",
        )

        expected_raw_key = (
            f"{prefix}/"
            f"{year:04d}/{month:02d}/{digest}.parquet"
        )

        expected_manifest_key = (
            f"{expected_raw_key}.manifest.json"
        )

        request["VersionId"] = manifest_version

    else:
        expected_raw_key = legacy_key
        expected_manifest_key = build_raw_manifest_key(
            year, month
        )

    if (
        reference.get("raw_key") != expected_raw_key
        or reference.get("manifest_key")
        != expected_manifest_key
    ):
        raise ValueError("S3 raw reference key mismatch")

    request["Key"] = expected_manifest_key

    response = s3_client.get_object(**request)

    body = response["Body"]

    try:
        if (
            is_revision
            and response.get("VersionId")
            != manifest_version
        ):
            raise ValueError(
                "S3 returned unexpected manifest version"
            )

        payload = body.read(65537)

    finally:
        body.close()

    if len(payload) > 65536:
        raise ValueError("S3 manifest exceeds size limit")

    try:
        manifest = json.loads(payload)

    except (ValueError, UnicodeDecodeError) as exc:
        raise ValueError(
            "Invalid S3 manifest JSON"
        ) from exc

    if not isinstance(manifest, dict):
        raise ValueError("Invalid S3 manifest structure")

    metadata = manifest.get("s3")
    verification = manifest.get("verification")

    if (
        not isinstance(metadata, dict)
        or not isinstance(verification, dict)
    ):
        raise ValueError("Invalid S3 manifest structure")

    expected_schema = 2 if is_revision else 1

    if (
        type(manifest.get("schema_version")) is not int
        or manifest["schema_version"] != expected_schema
        or manifest.get("data_month") != data_month
        or metadata.get("bucket") != bucket
        or metadata.get("key") != expected_raw_key
        or metadata.get("version_id") != raw_version
        or not metadata.get("checksum_sha256")
        or type(metadata.get("size_bytes")) is not int
        or metadata["size_bytes"] <= 0
        or metadata.get("encryption") != "AES256"
        or verification.get("result") != "PASS"
    ):
        raise ValueError(
            "S3 manifest does not match requested raw version"
        )

    if is_revision:
        expected_checksum = base64.b64encode(
            bytes.fromhex(digest)
        ).decode("ascii")

        if (
            manifest.get("sha256") != digest
            or metadata["checksum_sha256"]
            != expected_checksum
            or manifest.get("source_url")
            != generate_url(year, month)
            or manifest.get("source")
            != "NYC TLC Yellow Taxi"
            or verification.get("scope")
            != "local_vs_s3"
        ):
            raise ValueError(
                "S3 revision manifest identity mismatch"
            )

    return manifest


def download_versioned_raw(
    s3_client,
    reference: dict,
    output_dir: str | Path,
    *,
    prefix: str = DEFAULT_PREFIX,
) -> str:
    """Download and verify an exact S3 raw object version."""

    manifest = read_raw_manifest(
        s3_client,
        reference,
        prefix=prefix,
    )

    metadata = manifest["s3"]
    version_id = metadata["version_id"]

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    version_tag = hashlib.sha256(version_id.encode("utf-8")).hexdigest()[:12]

    destination = output_dir / (
        f"yellow_tripdata_{reference['data_month']}_" f"{version_tag}.parquet"
    )

    temp_path = None

    try:
        response = s3_client.get_object(
            Bucket=reference["bucket"],
            Key=reference["raw_key"],
            VersionId=version_id,
        )

        body = response["Body"]

        try:
            if response.get("VersionId") != version_id:
                raise ValueError("S3 returned unexpected raw version")

            checksum = hashlib.sha256()
            downloaded_size = 0

            with tempfile.NamedTemporaryFile(
                mode="wb",
                prefix=f".{destination.name}.",
                suffix=".part",
                dir=output_dir,
                delete=False,
            ) as temporary:
                temp_path = Path(temporary.name)

                while True:
                    chunk = body.read(1024 * 1024)

                    if not chunk:
                        break

                    temporary.write(chunk)
                    checksum.update(chunk)
                    downloaded_size += len(chunk)

                temporary.flush()
                os.fsync(temporary.fileno())

        finally:
            body.close()

        if downloaded_size != metadata["size_bytes"]:
            raise ValueError("S3 raw size mismatch")

        actual_checksum = base64.b64encode(checksum.digest()).decode("ascii")

        if actual_checksum != metadata["checksum_sha256"]:
            raise ValueError("S3 raw SHA-256 mismatch")

        if not _valid_parquet(temp_path):
            raise ValueError("S3 raw is not a valid NYC TLC Parquet")

        os.replace(temp_path, destination)

        return str(destination)

    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def resolve_versioned_raw_paths(
    s3_client,
    raw_file_months: list[str],
    raw_references: list[dict],
    output_dir: str | Path,
) -> list[str]:
    """Resolve exact S3 raw versions for Bronze input."""

    if not raw_file_months:
        raise ValueError("Bronze raw file months must not be empty")

    if (
        not isinstance(raw_references, list)
        or len(raw_references) != len(raw_file_months)
        or any(not isinstance(ref, dict) for ref in raw_references)
        or [ref.get("data_month") for ref in raw_references] != raw_file_months
    ):
        raise ValueError("Raw references do not match execution read scope")

    local_paths = []

    for reference in raw_references:
        local_path = download_versioned_raw(
            s3_client=s3_client,
            reference=reference,
            output_dir=output_dir,
        )

        local_paths.append(local_path)

    return local_paths
