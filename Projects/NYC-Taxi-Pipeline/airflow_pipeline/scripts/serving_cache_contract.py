"""R5.2A: validate certified release evidence before cache publication."""

import json
from pathlib import Path
from urllib.parse import urlsplit

from scripts.redshift_copy_plan import build_copy_plan
from scripts.redshift_publication_plan import build_publication_plan
from scripts.redshift_publication_coordinator import (
    active_identity,
    activation_request,
)
from scripts.redshift_sql_executor import fingerprint
from scripts.serving_snapshot_integrity import TABLES, scan_parts


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_certified_release(
    source_dir: Path,
    manifest_bytes: bytes,
    publication: dict,
    reconciliation: dict,
) -> dict:
    """Return a portable cache contract without private AWS metadata."""

    require(
        source_dir.is_dir() and not source_dir.is_symlink(),
        "Unsafe source directory",
    )

    require(
        type(publication.get("schema_version")) is int
        and publication["schema_version"] == 1
        and publication.get("status") == "PUBLISHED_VERIFIED",
        "Release publication is not verified",
    )

    release_id = publication["gold_release_id"]

    require(
        source_dir.name == release_id,
        "Source release identity mismatch",
    )

    manifest = json.loads(manifest_bytes)

    bucket = urlsplit(
        manifest["tables"][TABLES[0]]["copy_manifest"]
    ).netloc

    plan = build_copy_plan(
        manifest_bytes,
        approved_sha256=publication["manifest_sha256"],
        bucket=bucket,
        release_id=release_id,
    )

    plan_bytes = (
        json.dumps(plan, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")

    deployment = {
        key: publication[key]
        for key in (
            "namespace_arn",
            "workgroup_arn",
            "database",
        )
    }

    rebuilt = build_publication_plan(
        plan_bytes,
        manifest_bytes,
        approved_plan_sha256=publication["plan_sha256"],
        approved_manifest_sha256=publication["manifest_sha256"],
        bucket=bucket,
        release_id=release_id,
        reconciliation=reconciliation,
        deployment=deployment,
        expected_active=publication["previous_active"],
    )

    _, sqls = activation_request(
        rebuilt,
        publication["previous_active"],
    )

    require(
        publication.get("sql_sha256") == fingerprint(sqls),
        "Publication SQL fingerprint mismatch",
    )

    for key in (
        "activation_id",
        "audit_id",
        "reconciliation_sha256",
    ):
        require(
            publication[key] == rebuilt[key],
            f"Publication evidence mismatch: {key}",
        )

    require(
        publication["active_release"] == active_identity(rebuilt),
        "Active release identity mismatch",
    )

    tables = {}

    for table in plan["tables"]:
        name = table["table"]

        expected = sorted(
            [
                {
                    "name": item["url"].rsplit("/", 1)[-1],
                    "size_bytes": item["size_bytes"],
                    "sha256": item["sha256"],
                }
                for item in table["files"]
            ],
            key=lambda item: item["name"],
        )

        require(
            scan_parts(source_dir, name) == expected,
            f"Cache inventory mismatch: {name}",
        )

        tables[name] = {
            "row_count": table["expected_rows"],
            "columns": table["columns"],
            "files": expected,
        }

    return {
        "schema_version": 1,
        "gold_release_id": release_id,
        "activation_id": rebuilt["activation_id"],
        "audit_id": rebuilt["audit_id"],
        "manifest_sha256": rebuilt["manifest_sha256"],
        "plan_sha256": rebuilt["plan_sha256"],
        "logical_window": {
            key: rebuilt["logical_window"][key]
            for key in ("start", "end_exclusive", "anchor")
        },
        "tables": tables,
    }
