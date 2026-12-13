"""R5.4C-2: historical operations HTTP contract tests."""

import hashlib
import json

import pytest

from fastapi.testclient import TestClient

from test_redshift_reconciliation import environment
from test_redshift_publication_plan import publication_inputs
from test_serving_cache_contract import cache_case
from test_serving_cache_activation import scenario, activate

from scripts.serving_http import (
    create_app,
    OPERATIONS_HISTORY_PATH_ENV,
    OPERATIONS_HISTORY_SHA256_ENV,
)

from scripts.serving_operations_history import (
    MAX_RECORD_BYTES,
    OperationsHistory,
)


ENDPOINT = "/api/v1/operations/history"


@pytest.fixture
def snapshot_payload():

    events = []

    for kind, release, activation in (
        ("PUBLICATION", "release-a", "a" * 64),
        ("PUBLICATION", "release-b", "b" * 64),
        ("ROLLBACK", "release-a", "c" * 64),
    ):

        events.append(
            {
                "event_type": kind,
                "provenance": "HISTORICAL_ACCEPTANCE",
                "gold_release_id": release,
                "activation_id": activation,
                "publication_status": "PUBLISHED_VERIFIED",
                "reconciliation_status": "RECONCILED",
                "reconciled_table_count": 6,
            }
        )

    return {
        "schema_version": 1,
        "evidence_mode": "HISTORICAL_SNAPSHOT",
        "generated_at": "2026-12-13T10:00:00Z",
        "live_status_available": False,
        "runs": [
            {
                "run_ref": "d" * 64,
                "dag_id": "nyc_taxi_medallion_delta",
                "provenance": "OBSERVED_WORKFLOW_RUN",
                "status": "FAILED",
                "started_at": "2026-11-19T10:00:00Z",
                "finished_at": "2026-11-19T10:05:00Z",
                "failure_stage": "bronze_ingest_delta",
            }
        ],
        "publication_events": events,
        "documented_incidents": [],
    }


def write_snapshot(path, payload):

    raw = json.dumps(payload).encode("utf-8")

    path.write_bytes(raw)

    return hashlib.sha256(raw).hexdigest()


def test_history_http_success(
    tmp_path,
    snapshot_payload,
):

    path = tmp_path / "operations_history.json"

    digest = write_snapshot(
        path,
        snapshot_payload,
    )

    before = path.read_bytes()

    with TestClient(
        create_app(
            tmp_path,
            history_path=path,
            history_sha256=digest,
        )
    ) as client:

        response = client.get(ENDPOINT)

        assert response.status_code == 200

        actual = OperationsHistory.model_validate(
            response.json()
        )

        expected = OperationsHistory.model_validate(
            snapshot_payload
        )

        assert actual == expected

        assert (
            client.post(ENDPOINT).status_code
            == 405
        )

    assert path.read_bytes() == before


def test_history_missing_configuration(
    tmp_path,
    monkeypatch,
):

    monkeypatch.delenv(
        OPERATIONS_HISTORY_PATH_ENV,
        raising=False,
    )

    monkeypatch.delenv(
        OPERATIONS_HISTORY_SHA256_ENV,
        raising=False,
    )

    with TestClient(
        create_app(tmp_path)
    ) as client:

        response = client.get(ENDPOINT)

        assert response.status_code == 503

        assert (
            client.get("/health/live").status_code
            == 200
        )


@pytest.mark.parametrize(
    "failure",
    [
        "missing",
        "invalid_json",
        "digest_mismatch",
        "unexpected_field",
        "oversized",
        "symlink",
    ],
)
def test_history_unavailable(
    tmp_path,
    snapshot_payload,
    failure,
):

    path = tmp_path / "operations_history.json"

    digest = write_snapshot(
        path,
        snapshot_payload,
    )

    if failure == "missing":

        path.unlink()

    elif failure == "invalid_json":

        raw = b"invalid json"

        path.write_bytes(raw)

        digest = hashlib.sha256(raw).hexdigest()

    elif failure == "digest_mismatch":

        path.write_bytes(b"modified content")

    elif failure == "unexpected_field":

        snapshot_payload["namespace_arn"] = (
            "PRIVATE_INFORMATION"
        )

        digest = write_snapshot(
            path,
            snapshot_payload,
        )

    elif failure == "oversized":

        raw = b"x" * (MAX_RECORD_BYTES + 1)

        path.write_bytes(raw)

        digest = hashlib.sha256(raw).hexdigest()

    elif failure == "symlink":

        target = tmp_path / "other.json"

        path.rename(target)

        path.symlink_to(target)

    with TestClient(
        create_app(
            tmp_path,
            history_path=path,
            history_sha256=digest,
        )
    ) as client:

        response = client.get(ENDPOINT)

        assert response.status_code == 503

        assert response.json() == {
            "detail": (
                "Historical operations evidence unavailable"
            )
        }

        assert (
            "PRIVATE_INFORMATION"
            not in response.text
        )


def test_history_environment_configuration(
    tmp_path,
    monkeypatch,
    snapshot_payload,
):

    path = tmp_path / "operations_history.json"

    digest = write_snapshot(
        path,
        snapshot_payload,
    )

    monkeypatch.setenv(
        OPERATIONS_HISTORY_PATH_ENV,
        str(path),
    )

    monkeypatch.setenv(
        OPERATIONS_HISTORY_SHA256_ENV,
        digest,
    )

    with TestClient(
        create_app(tmp_path)
    ) as client:

        response = client.get(ENDPOINT)

        assert response.status_code == 200


def test_history_failure_does_not_break_business_api(
    scenario,
    tmp_path,
):

    root, first, _, _, _ = scenario

    activate(root, first)

    with TestClient(
        create_app(
            root,
            history_path=tmp_path / "missing.json",
            history_sha256="a" * 64,
        )
    ) as client:

        assert (
            client.get(ENDPOINT).status_code
            == 503
        )

        assert (
            client.get("/health/ready").status_code
            == 200
        )

        assert (
            client.get("/api/v1/overview").status_code
            == 200
        )
