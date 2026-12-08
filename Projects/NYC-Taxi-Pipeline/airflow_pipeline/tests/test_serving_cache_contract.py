"""R5.2A: offline certified cache contract tests."""

import pytest

from test_redshift_reconciliation import environment
from test_redshift_publication_plan import publication_inputs

from scripts.redshift_publication_plan import build_publication_plan
from scripts.redshift_publication_coordinator import (
    active_identity,
    activation_request,
)
from scripts.redshift_sql_executor import fingerprint
from scripts.serving_cache_contract import validate_certified_release
from scripts.serving_snapshot_integrity import TABLES


@pytest.fixture
def cache_case(tmp_path, environment, publication_inputs):
    _, _, _, files = environment
    params, client = publication_inputs

    plan = build_publication_plan(**params)
    _, sqls = activation_request(plan, None)

    publication = {
        **plan,
        "status": "PUBLISHED_VERIFIED",
        "previous_active": None,
        "active_release": active_identity(plan),
        "sql_sha256": fingerprint(sqls),
    }

    source = tmp_path / params["release_id"]

    for url, payload in files.items():
        table, filename = url.rsplit("/", 2)[-2:]

        target = source / table / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)

    return {
        "source_dir": source,
        "manifest_bytes": params["manifest_bytes"],
        "publication": publication,
        "reconciliation": params["reconciliation"],
    }, client


def test_valid_cache_contract(cache_case):
    inputs, client = cache_case
    before = len(client.submissions)

    result = validate_certified_release(**inputs)

    assert result["schema_version"] == 1
    assert set(result["tables"]) == set(TABLES)

    assert result["gold_release_id"] == inputs["source_dir"].name

    assert sum(
        table["row_count"]
        for table in result["tables"].values()
    ) == 18

    assert set(result["logical_window"]) == {
        "start",
        "end_exclusive",
        "anchor",
    }

    assert len(client.submissions) == before


def test_deterministic_cache_contract(cache_case):
    inputs, _ = cache_case

    assert (
        validate_certified_release(**inputs)
        == validate_certified_release(**inputs)
    )


def test_private_metadata_excluded(cache_case):
    inputs, _ = cache_case
    result = validate_certified_release(**inputs)

    assert set(result) == {
        "schema_version",
        "gold_release_id",
        "activation_id",
        "audit_id",
        "manifest_sha256",
        "plan_sha256",
        "logical_window",
        "tables",
    }

    for table in result["tables"].values():
        for file in table["files"]:
            assert set(file) == {
                "name",
                "size_bytes",
                "sha256",
            }


@pytest.mark.parametrize(
    "field,value",
    [
        ("schema_version", True),
        ("schema_version", 2),
        ("status", "FAILED"),
        ("activation_id", "0" * 64),
        ("audit_id", "0" * 32),
        ("manifest_sha256", "0" * 64),
        ("plan_sha256", "0" * 64),
        ("reconciliation_sha256", "0" * 64),
        ("sql_sha256", "0" * 64),
        ("active_release", []),
    ],
)
def test_invalid_publication_rejected(
    cache_case,
    field,
    value,
):
    inputs, _ = cache_case

    inputs["publication"][field] = value

    with pytest.raises(ValueError):
        validate_certified_release(**inputs)


def test_invalid_reconciliation_rejected(cache_case):
    inputs, _ = cache_case

    inputs["reconciliation"]["status"] = "FAILED"

    with pytest.raises(ValueError):
        validate_certified_release(**inputs)


def test_modified_manifest_rejected(cache_case):
    inputs, _ = cache_case

    inputs["manifest_bytes"] += b"\n"

    with pytest.raises(ValueError):
        validate_certified_release(**inputs)


@pytest.mark.parametrize(
    "scenario",
    ["missing", "extra", "corrupted", "symlink"],
)
def test_invalid_parquet_rejected(cache_case, scenario):
    inputs, _ = cache_case

    directory = inputs["source_dir"] / TABLES[-1]
    part = sorted(directory.glob("*.parquet"))[0]

    if scenario == "missing":
        part.unlink()

    elif scenario == "extra":
        (directory / "part-extra.parquet").write_bytes(
            part.read_bytes()
        )

    elif scenario == "corrupted":
        payload = part.read_bytes()

        part.write_bytes(
            bytes([payload[0] ^ 1]) + payload[1:]
        )

    elif scenario == "symlink":
        original = part.with_suffix(".backup")
        part.rename(original)
        part.symlink_to(original)

    with pytest.raises(ValueError):
        validate_certified_release(**inputs)
