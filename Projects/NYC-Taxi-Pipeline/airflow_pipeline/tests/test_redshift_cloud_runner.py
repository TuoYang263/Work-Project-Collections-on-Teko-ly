"""Offline tests for streaming release verification."""

import hashlib
import io
import json

import pytest

from scripts.redshift_cloud_runner import (
    prepare_release,
)

from scripts.redshift_copy_plan import (
    build_copy_plan,
)

from scripts.serving_snapshot_integrity import (
    TABLES,
    json_bytes,
)

BUCKET = "nyc-test-bucket"

RELEASE = "airflow-a521894129ca813bd8977d28"


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


class TrackingBody(io.BytesIO):

    def __init__(self, raw, read_sizes):

        super().__init__(raw)

        self.read_sizes = read_sizes

    def read(self, size=-1):

        self.read_sizes.append(size)

        return super().read(size)


class FakeS3:

    def __init__(self, objects):

        self.objects = objects
        self.requests = []
        self.read_sizes = []
        self.content_lengths = {}

    def get_object(self, Bucket, Key):

        self.requests.append(Key)

        assert Bucket == BUCKET

        raw = self.objects[Key]

        return {
            "ContentLength": self.content_lengths.get(
                Key,
                len(raw),
            ),
            "Body": TrackingBody(
                raw,
                self.read_sizes,
            ),
        }


@pytest.fixture
def environment():

    prefix = f"serving/releases/{RELEASE}"

    suffix = digest(RELEASE.encode())[:12]

    objects = {}

    tables = {}

    for name in TABLES:

        staging = f"{name}_r{suffix}"

        copy_key = f"{prefix}/copy_manifests/{name}.json"

        entries = []

        files = []

        part_count = 2 if name == TABLES[-1] else 1

        for index in range(part_count):

            key = f"{prefix}/{name}/" f"part-{index:05d}-abcd.parquet"

            raw = f"{name}-part-{index}".encode()

            objects[key] = raw

            url = f"s3://{BUCKET}/{key}"

            entries.append(
                {
                    "url": url,
                    "mandatory": True,
                    "meta": {
                        "content_length": len(raw),
                    },
                }
            )

            files.append(
                {
                    "url": url,
                    "size_bytes": len(raw),
                    "sha256": digest(raw),
                }
            )

        objects[copy_key] = json_bytes(
            {
                "entries": entries,
            }
        )

        tables[name] = {
            "row_count": 3,
            "columns": ["trip_count"],
            "staging_table": staging,
            "create_table_sql": (
                f'CREATE TABLE nyc_stage."{staging}" (\n' '  "trip_count" BIGINT\n' ");"
            ),
            "copy_manifest": f"s3://{BUCKET}/{copy_key}",
            "files": files,
        }

    manifest = json_bytes(
        {
            "schema_version": 2,
            "gold_release_id": RELEASE,
            "r1_inventory_sha256": "a" * 64,
            "logical_window": {
                "start": "2023-01-01",
                "end_exclusive": "2023-04-01",
                "anchor": "PICKUP_DATETIME",
            },
            "gold_delta_versions": {name: 0 for name in TABLES},
            "tables": tables,
        }
    )

    objects[f"{prefix}/release_manifest.json"] = manifest

    manifest_sha = digest(manifest)

    plan = build_copy_plan(
        manifest,
        approved_sha256=manifest_sha,
        bucket=BUCKET,
        release_id=RELEASE,
    )

    plan_bytes = (
        json.dumps(
            plan,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")

    inputs = {
        "bucket": BUCKET,
        "release_id": RELEASE,
        "approved_manifest_sha256": manifest_sha,
        "approved_plan_sha256": digest(plan_bytes),
    }

    return FakeS3(objects), inputs


def parquet_key(s3):

    return next(key for key in s3.objects if key.endswith(".parquet"))


def mutate(raw):

    return bytes([raw[0] ^ 1]) + raw[1:]


def test_prepare_verified_release(environment):

    s3, inputs = environment

    prepared = prepare_release(
        s3,
        **inputs,
    )

    evidence = prepared["evidence"]

    assert evidence["status"] == "SOURCE_VERIFIED"

    assert evidence["tables"] == 6

    assert evidence["parquet_count"] == 7

    assert evidence["verified_objects"] == 14

    assert evidence["expected_rows"] == 18

    assert evidence["verified_bytes"] == sum(len(raw) for raw in s3.objects.values())

    assert evidence["publication_allowed"] is False

    assert evidence["verification_mode"] == "STREAMING_SHA256"

    assert evidence["reader_mode"] == "ON_DEMAND"

    assert "parquet_files" not in prepared

    assert callable(prepared["read_bytes"])

    assert len(s3.requests) == 14


def test_on_demand_reader(environment):

    s3, inputs = environment

    prepared = prepare_release(s3, **inputs)

    key = parquet_key(s3)

    url = f"s3://{BUCKET}/{key}"

    assert prepared["read_bytes"](url) == s3.objects[key]

    assert len(s3.requests) == 15

    assert s3.requests[-1] == key


def test_mutation_after_verification(environment):

    s3, inputs = environment

    prepared = prepare_release(s3, **inputs)

    key = parquet_key(s3)

    s3.objects[key] = mutate(s3.objects[key])

    with pytest.raises(
        ValueError,
        match="Parquet integrity mismatch",
    ):

        prepared["read_bytes"](f"s3://{BUCKET}/{key}")


def test_unverified_url_is_rejected(environment):

    s3, inputs = environment

    prepared = prepare_release(s3, **inputs)

    with pytest.raises(
        ValueError,
        match="Unverified Parquet URL",
    ):

        prepared["read_bytes"]("s3://other-bucket/unknown.parquet")

    assert len(s3.requests) == 14


def test_wrong_release_manifest_hash(environment):

    s3, inputs = environment

    inputs["approved_manifest_sha256"] = "b" * 64

    with pytest.raises(
        ValueError,
        match="Manifest SHA256 mismatch",
    ):

        prepare_release(s3, **inputs)

    assert len(s3.requests) == 1


def test_wrong_plan_hash(environment):

    s3, inputs = environment

    inputs["approved_plan_sha256"] = "c" * 64

    with pytest.raises(
        ValueError,
        match="Plan SHA256 mismatch",
    ):

        prepare_release(s3, **inputs)

    assert len(s3.requests) == 1


def test_changed_copy_manifest(environment):

    s3, inputs = environment

    key = next(key for key in s3.objects if "/copy_manifests/" in key)

    s3.objects[key] = b'{"entries":[]}'

    with pytest.raises(
        ValueError,
        match="COPY manifest mismatch",
    ):

        prepare_release(s3, **inputs)


def test_same_size_parquet_mutation(environment):

    s3, inputs = environment

    key = parquet_key(s3)

    s3.objects[key] = mutate(s3.objects[key])

    with pytest.raises(
        ValueError,
        match="Parquet integrity mismatch",
    ):

        prepare_release(s3, **inputs)


def test_release_download_limit(environment):

    s3, inputs = environment

    with pytest.raises(
        ValueError,
        match="Release exceeds approved download limit",
    ):

        prepare_release(
            s3,
            **inputs,
            max_release_bytes=1,
        )

    assert len(s3.requests) == 1


def test_single_file_limit(environment):

    s3, inputs = environment

    with pytest.raises(
        ValueError,
        match="Parquet exceeds single-file limit",
    ):

        prepare_release(
            s3,
            **inputs,
            max_file_bytes=1,
        )

    assert len(s3.requests) == 1


def test_streaming_reads_are_bounded(
    environment,
    monkeypatch,
):

    s3, inputs = environment

    monkeypatch.setattr(
        "scripts.redshift_cloud_runner.CHUNK_BYTES",
        8,
    )

    prepared = prepare_release(s3, **inputs)

    assert prepared["evidence"]["verified_objects"] == 14

    assert s3.read_sizes

    assert all(0 < size <= 8 for size in s3.read_sizes)


def test_truncated_object_is_rejected(environment):

    s3, inputs = environment

    key = parquet_key(s3)

    s3.content_lengths[key] = len(s3.objects[key])

    s3.objects[key] = s3.objects[key][:-1]

    with pytest.raises(
        ValueError,
        match="Incomplete S3 object",
    ):

        prepare_release(s3, **inputs)


def test_release_can_exceed_single_file_limit(environment):

    s3, inputs = environment

    sizes = [len(raw) for key, raw in s3.objects.items() if key.endswith(".parquet")]

    total = sum(sizes)

    largest = max(sizes)

    assert total > largest

    prepared = prepare_release(
        s3,
        **inputs,
        max_release_bytes=total,
        max_file_bytes=largest,
    )

    assert prepared["evidence"]["parquet_bytes"] == total

    assert prepared["evidence"]["verified_objects"] == 14
