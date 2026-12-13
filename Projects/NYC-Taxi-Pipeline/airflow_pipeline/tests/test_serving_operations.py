"""R5.4C-1: operational evidence contract tests."""

import pytest

from fastapi.testclient import TestClient

from test_redshift_reconciliation import environment
from test_redshift_publication_plan import publication_inputs
from test_serving_cache_contract import cache_case
from test_serving_cache_activation import scenario, activate

from scripts.serving_cache_reader import pin_active_release
from scripts.serving_http import create_app
from scripts.serving_operations import get_operations_summary
from scripts.serving_mobility import ActivationChangedError
from scripts.serving_snapshot_integrity import TABLES


ENDPOINT = "/api/v1/operations/summary"


def test_operations_summary(scenario):

    root, first, _, _, _ = scenario

    pointer = activate(root, first)

    pinned = pin_active_release(root)

    result = get_operations_summary(root)

    assert result["gold_release_id"] == pointer["gold_release_id"]
    assert result["activation_id"] == pointer["activation_id"]
    assert result["logical_window"] == pointer["logical_window"]
    assert result["serving_mode"] == "CACHED"

    data = result["data"]

    assert data["evidence_source"] == "CERTIFIED_CACHE"
    assert data["cache_integrity"] == "VERIFIED"

    assert (
        data["publication_status"]
        == "VERIFIED_AT_CERTIFICATION"
    )

    assert (
        data["reconciliation_status"]
        == "VERIFIED_AT_CERTIFICATION"
    )

    assert data["table_count"] == len(TABLES)

    expected_rows = sum(
        pinned.table_metadata(name)["row_count"]
        for name in TABLES
    )

    expected_files = sum(
        len(pinned.parquet_files(name))
        for name in TABLES
    )

    assert data["total_row_count"] == expected_rows
    assert data["file_count"] == expected_files

    for table in data["tables"]:

        metadata = pinned.table_metadata(
            table["table_name"]
        )

        assert table["row_count"] == metadata["row_count"]

        assert table["file_count"] == len(
            metadata["files"]
        )


def test_does_not_invent_live_status(scenario):

    root, first, _, _, _ = scenario

    activate(root, first)

    data = get_operations_summary(root)["data"]

    assert data["pipeline_status"] == "UNKNOWN"

    assert data["quality_gate_status"] == "NOT_AVAILABLE"

    assert data["live_status_available"] is False


def test_operations_is_read_only(scenario):

    root, first, _, _, cloud = scenario

    activate(root, first)

    before = len(cloud.submissions)

    pointer_before = (
        root / "active.json"
    ).read_bytes()

    with TestClient(create_app(root)) as client:

        response = client.get(ENDPOINT)

        assert response.status_code == 200

        assert client.post(
            ENDPOINT
        ).status_code == 405

    assert len(cloud.submissions) == before

    assert (
        root / "active.json"
    ).read_bytes() == pointer_before


def test_operations_activation_conflict(scenario):

    root, first, second, _, _ = scenario

    a = activate(root, first)

    b = activate(
        root,
        second,
        a["activation_id"],
    )

    assert a["activation_id"] != b["activation_id"]

    with pytest.raises(ActivationChangedError):

        get_operations_summary(
            root,
            expected_activation_id=a["activation_id"],
        )

    with TestClient(create_app(root)) as client:

        conflict = client.get(
            ENDPOINT,
            params={
                "expected_activation_id": a["activation_id"],
            },
        )

        assert conflict.status_code == 409

        current = client.get(
            ENDPOINT,
            params={
                "expected_activation_id": b["activation_id"],
            },
        )

        assert current.status_code == 200

        assert (
            current.json()["activation_id"]
            == b["activation_id"]
        )


def test_operations_invalid_activation(scenario):

    root, first, _, _, _ = scenario

    activate(root, first)

    with TestClient(create_app(root)) as client:

        response = client.get(
            ENDPOINT,
            params={
                "expected_activation_id": "invalid",
            },
        )

        assert response.status_code == 422


@pytest.mark.parametrize(
    "failure",
    ["missing", "corrupt"],
)
def test_operations_unavailable(scenario, failure):

    root, first, _, _, _ = scenario

    if failure == "corrupt":

        pointer = activate(root, first)

        directory = (
            root
            / "releases"
            / pointer["gold_release_id"]
            / TABLES[0]
        )

        next(
            directory.glob("*.parquet")
        ).write_bytes(b"corrupt")

    else:

        root.mkdir()

    with TestClient(create_app(root)) as client:

        response = client.get(ENDPOINT)

        assert response.status_code == 503

        assert response.json() == {
            "detail": "Certified cache unavailable",
        }


def test_operations_public_response_is_sanitized(scenario):

    root, first, _, _, _ = scenario

    activate(root, first)

    with TestClient(create_app(root)) as client:

        response = client.get(ENDPOINT)

        assert response.status_code == 200

        payload = response.json()

    assert set(payload) == {
        "schema_version",
        "serving_mode",
        "gold_release_id",
        "activation_id",
        "logical_window",
        "data",
    }

    assert set(payload["data"]) == {
        "evidence_source",
        "cache_integrity",
        "publication_status",
        "reconciliation_status",
        "quality_gate_status",
        "pipeline_status",
        "live_status_available",
        "table_count",
        "file_count",
        "total_row_count",
        "tables",
    }

    for table in payload["data"]["tables"]:

        assert set(table) == {
            "table_name",
            "row_count",
            "file_count",
        }
