"""R5.5A-1: frontend serving client tests."""

import json

from io import BytesIO
from unittest.mock import patch
from urllib.error import HTTPError, URLError

import pytest

from serving_client import ServingClient, ServingError


def make_response(activation="a" * 64):

    return {
        "schema_version": 1,
        "serving_mode": "CACHED",
        "gold_release_id": "release-a",
        "activation_id": activation,
        "logical_window": {
            "start": "2023-01-01",
            "end_exclusive": "2023-04-01",
            "anchor": "PICKUP_DATETIME",
        },
        "data": {},
    }


def test_get_json():

    client = ServingClient(
        "http://api:8000"
    )

    body = BytesIO(
        json.dumps({"status": "ready"}).encode()
    )

    with patch(
        "serving_client.urlopen",
        return_value=body,
    ) as opener:

        result = client.get_json(
            "/health/ready"
        )

    assert result == {"status": "ready"}

    opener.assert_called_once_with(
        "http://api:8000/health/ready",
        timeout=15,
    )


@pytest.mark.parametrize(
    "status_code",
    [409, 422, 503],
)
def test_http_error(status_code):

    client = ServingClient(
        "http://api:8000"
    )

    error = HTTPError(
        "http://api:8000",
        status_code,
        "Internal details",
        None,
        None,
    )

    with patch(
        "serving_client.urlopen",
        side_effect=error,
    ):

        with pytest.raises(ServingError) as result:

            client.get_json("/api/v1/overview")

    assert result.value.status_code == status_code

    assert "Internal details" not in str(
        result.value
    )


def test_connection_error():

    client = ServingClient(
        "http://api:8000"
    )

    with patch(
        "serving_client.urlopen",
        side_effect=URLError("Connection refused"),
    ):

        with pytest.raises(ServingError):

            client.get_json("/health/live")


def test_invalid_response():

    client = ServingClient(
        "http://api:8000"
    )

    with patch(
        "serving_client.urlopen",
        return_value=BytesIO(b"[]"),
    ):

        with pytest.raises(ServingError):

            client.get_json("/api/v1/overview")


def test_pinned_request():

    client = ServingClient(
        "http://api:8000"
    )

    overview = make_response()

    with patch.object(
        client,
        "get_json",
        return_value=make_response(),
    ) as request:

        result = client.get_pinned(
            "/api/v1/trends",
            overview,
            granularity="daily",
        )

    assert result["activation_id"] == "a" * 64

    request.assert_called_once_with(
        "/api/v1/trends",
        granularity="daily",
        expected_activation_id="a" * 64,
        timeout=15.0,
    )


def test_activation_conflict():

    client = ServingClient(
        "http://api:8000"
    )

    with patch.object(
        client,
        "get_json",
        return_value=make_response("b" * 64),
    ):

        with pytest.raises(ServingError) as result:

            client.get_pinned(
                "/api/v1/trends",
                make_response(),
            )

    assert result.value.status_code == 409


def test_invalid_release_identity():

    with pytest.raises(ServingError):

        ServingClient.release_identity({})
