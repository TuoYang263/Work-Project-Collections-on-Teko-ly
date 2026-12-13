"""R5.4A: serving business and HTTP contract tests."""

import json

from pathlib import Path

import pytest

from fastapi.testclient import TestClient

from test_redshift_reconciliation import environment
from test_redshift_publication_plan import publication_inputs
from test_serving_cache_contract import cache_case
from test_serving_cache_activation import scenario, activate

from scripts.serving_api import get_overview

from scripts.serving_http import (
    CACHE_ROOT_ENV,
    create_app,
)

from scripts.serving_snapshot_integrity import TABLES


def test_overview_response(scenario):

    root, first, _, _, client = scenario

    pointer = activate(root, first)

    before = len(client.submissions)

    pointer_before = (
        root / "active.json"
    ).read_bytes()

    result = get_overview(root)

    assert result == {
        "schema_version": 1,
        "serving_mode": "CACHED",
        "gold_release_id": pointer["gold_release_id"],
        "activation_id": pointer["activation_id"],
        "logical_window": pointer["logical_window"],
        "data": {
            "pickup_trip_count": 30,
            "dropoff_trip_count": 30,
        },
    }

    assert json.loads(
        json.dumps(result)
    ) == result

    assert (
        root / "active.json"
    ).read_bytes() == pointer_before

    assert len(client.submissions) == before


def test_overview_tracks_new_activation(scenario):

    root, first, second, _, _ = scenario

    a = activate(root, first)

    old = get_overview(root)

    b = activate(
        root,
        second,
        a["activation_id"],
    )

    new = get_overview(root)

    assert old["activation_id"] == a["activation_id"]

    assert new["activation_id"] == b["activation_id"]

    assert (
        old["activation_id"]
        != new["activation_id"]
    )

    assert (
        old["gold_release_id"]
        == new["gold_release_id"]
    )

    assert old["data"] == new["data"]


def test_overview_no_active_release(tmp_path):

    with pytest.raises(
        ValueError,
        match="No active certified release",
    ):

        get_overview(tmp_path)


def test_overview_rejects_corrupt_release(scenario):

    root, first, _, _, _ = scenario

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

    with pytest.raises(ValueError):

        get_overview(root)


def test_http_healthy_release(scenario):

    root, first, _, _, cloud = scenario

    activate(root, first)

    before = len(cloud.submissions)

    pointer_before = (
        root / "active.json"
    ).read_bytes()

    with TestClient(create_app(root)) as client:

        live = client.get("/health/live")

        ready = client.get("/health/ready")

        overview = client.get("/api/v1/overview")

        assert live.status_code == 200

        assert live.json() == {
            "status": "alive"
        }

        assert ready.status_code == 200

        assert ready.json() == {
            "status": "ready"
        }

        assert overview.status_code == 200

        assert overview.json() == get_overview(root)

        # Only the predefined read-only endpoint
        # is exposed.

        assert client.post(
            "/api/v1/overview"
        ).status_code == 405

    assert len(cloud.submissions) == before

    assert (
        root / "active.json"
    ).read_bytes() == pointer_before


@pytest.mark.parametrize(
    "cache_failure",
    ["missing", "corrupt"],
)
def test_http_cache_unavailable(
    scenario,
    cache_failure,
):

    root, first, _, _, _ = scenario

    if cache_failure == "corrupt":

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

        assert client.get(
            "/health/live"
        ).status_code == 200

        for endpoint in (
            "/health/ready",
            "/api/v1/overview",
        ):

            response = client.get(endpoint)

            assert response.status_code == 503

            assert response.json() == {
                "detail": "Certified cache unavailable",
            }


def test_http_tracks_new_activation(scenario):

    root, first, second, _, _ = scenario

    a = activate(root, first)

    with TestClient(create_app(root)) as client:

        old = client.get(
            "/api/v1/overview"
        ).json()

        b = activate(
            root,
            second,
            a["activation_id"],
        )

        new = client.get(
            "/api/v1/overview"
        ).json()

    assert old["activation_id"] == a["activation_id"]

    assert new["activation_id"] == b["activation_id"]

    assert (
        old["activation_id"]
        != new["activation_id"]
    )

    assert old["data"] == new["data"]


def test_http_openapi_contract(tmp_path):

    with TestClient(create_app(tmp_path)) as client:

        response = client.get("/openapi.json")

    assert response.status_code == 200

    paths = response.json()["paths"]

    assert set(paths) == {
        "/health/live",
        "/health/ready",
        "/api/v1/overview",
        "/api/v1/trends",
        "/api/v1/zones",
        "/api/v1/operations/summary",
        "/api/v1/operations/history",
    }

    assert set(
        paths["/api/v1/overview"]["get"]["responses"]
    ) >= {
        "200",
        "503",
    }

    for endpoint in (
        "/api/v1/trends",
        "/api/v1/zones",
    ):

        assert set(
            paths[endpoint]["get"]["responses"]
        ) >= {
            "200",
            "409",
            "422",
            "503",
        }


def test_app_factory_config(
    tmp_path,
    monkeypatch,
):

    monkeypatch.delenv(
        CACHE_ROOT_ENV,
        raising=False,
    )

    with pytest.raises(
        ValueError,
        match=CACHE_ROOT_ENV,
    ):

        create_app()

    with pytest.raises(
        ValueError,
        match="absolute path",
    ):

        create_app(Path("relative-cache"))

    monkeypatch.setenv(
        CACHE_ROOT_ENV,
        str(tmp_path),
    )

    with TestClient(create_app()) as client:

        assert client.get(
            "/health/live"
        ).status_code == 200