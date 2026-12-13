"""R5.4B: deterministic mobility SQL and HTTP contract tests."""

from contextlib import contextmanager
from types import SimpleNamespace

import duckdb
import pytest

from fastapi.testclient import TestClient

from scripts import serving_mobility as mobility
from scripts.serving_http import create_app


ACTIVATION_ID = "a" * 64


@pytest.fixture
def mobility_client(tmp_path, monkeypatch):

    identity = {
        "gold_release_id": "test-gold-release",
        "activation_id": ACTIVATION_ID,
        "logical_window": {
            "start": "2023-01-02",
            "end_exclusive": "2023-01-05",
            "anchor": "PICKUP_DATETIME",
        },
    }

    @contextmanager
    def fake_session(cache_root):

        connection = duckdb.connect(":memory:")

        try:

            connection.execute(
                """
                CREATE TABLE trip_summary_hourly (
                    pickup_hour TIMESTAMP,
                    trip_count BIGINT,
                    avg_fare DOUBLE,
                    avg_tip DOUBLE,
                    total_passengers BIGINT,
                    avg_distance DOUBLE
                )
                """
            )

            connection.execute(
                """
                INSERT INTO trip_summary_hourly VALUES
                ('2023-01-02 09:00:00', 100, 10, 2, 120, 2),
                ('2023-01-02 10:00:00', 300, 20, 4, 360, 4),
                ('2023-01-03 09:00:00', 50, 30, 6, 60, 6)
                """
            )

            for zone_type in ("pickup", "dropoff"):

                table_name = f"zone_summary_{zone_type}_daily"
                day_column = f"{zone_type}_day"

                connection.execute(
                    f"""
                    CREATE TABLE {table_name} (
                        {day_column} DATE,
                        zone_id INTEGER,
                        trip_count BIGINT,
                        avg_fare DOUBLE,
                        avg_tip DOUBLE,
                        total_passengers BIGINT,
                        avg_distance DOUBLE
                    )
                    """
                )

            connection.execute(
                """
                INSERT INTO zone_summary_pickup_daily VALUES
                ('2023-01-02', 1, 100, 10, 2, 120, 2),
                ('2023-01-02', 2, 300, 20, 4, 360, 4),
                ('2023-01-03', 1, 50, 30, 6, 60, 6)
                """
            )

            connection.execute(
                """
                INSERT INTO zone_summary_dropoff_daily VALUES
                ('2023-01-02', 1, 200, 15, 3, 240, 3),
                ('2023-01-03', 2, 240, 25, 5, 288, 5)
                """
            )

            yield (
                SimpleNamespace(identity=identity),
                connection,
            )

        finally:

            connection.close()

    monkeypatch.setattr(
        mobility,
        "open_serving_session",
        fake_session,
    )

    with TestClient(create_app(tmp_path)) as client:

        yield client


@pytest.mark.parametrize(
    "granularity,expected_rows",
    [
        ("hourly", 3),
        ("daily", 2),
        ("weekly", 1),
    ],
)
def test_trend_granularity(
    mobility_client,
    granularity,
    expected_rows,
):

    response = mobility_client.get(
        "/api/v1/trends",
        params={
            "granularity": granularity,
        },
    )

    assert response.status_code == 200

    result = response.json()
    data = result["data"]
    rows = data["rows"]

    assert result["activation_id"] == ACTIVATION_ID
    assert result["serving_mode"] == "CACHED"
    assert result["schema_version"] == 1

    assert data["granularity"] == granularity
    assert data["time_basis"] == "NYC_LOCAL"

    assert len(rows) == expected_rows

    assert sum(
        row["trip_count"]
        for row in rows
    ) == 450

    assert sum(
        row["total_passengers"]
        for row in rows
    ) == 540


def test_daily_weighted_average(mobility_client):

    response = mobility_client.get(
        "/api/v1/trends",
        params={
            "granularity": "daily",
            "start": "2023-01-02",
            "end_exclusive": "2023-01-03",
        },
    )

    assert response.status_code == 200

    data = response.json()["data"]
    rows = data["rows"]

    assert len(rows) == 1

    assert data["average_method"] == (
        "TRIP_COUNT_WEIGHTED_ESTIMATE"
    )

    first = rows[0]

    assert first["bucket_start"] == "2023-01-02T00:00:00"
    assert first["trip_count"] == 400
    assert first["total_passengers"] == 480

    assert first["estimated_avg_fare"] == pytest.approx(17.5)
    assert first["estimated_avg_tip"] == pytest.approx(3.5)
    assert first["estimated_avg_distance"] == pytest.approx(3.5)


@pytest.mark.parametrize(
    "zone_type,expected_total",
    [
        ("pickup", 450),
        ("dropoff", 440),
    ],
)
def test_zone_aggregation(
    mobility_client,
    zone_type,
    expected_total,
):

    response = mobility_client.get(
        "/api/v1/zones",
        params={
            "zone_type": zone_type,
        },
    )

    assert response.status_code == 200

    data = response.json()["data"]
    rows = data["rows"]

    assert data["zone_type"] == zone_type
    assert len(rows) == 2

    assert sum(
        row["trip_count"]
        for row in rows
    ) == expected_total

    assert [
        row["zone_id"]
        for row in rows
    ] == [1, 2]

    if zone_type == "pickup":

        first = rows[0]

        assert first["trip_count"] == 150
        assert first["total_passengers"] == 180

        assert first["estimated_avg_fare"] == pytest.approx(
            16.67
        )


def test_zone_date_filter(mobility_client):

    response = mobility_client.get(
        "/api/v1/zones",
        params={
            "zone_type": "dropoff",
            "start": "2023-01-02",
            "end_exclusive": "2023-01-03",
        },
    )

    assert response.status_code == 200

    rows = response.json()["data"]["rows"]

    assert len(rows) == 1
    assert rows[0]["zone_id"] == 1
    assert rows[0]["trip_count"] == 200


@pytest.mark.parametrize(
    "endpoint,parameters",
    [
        (
            "/api/v1/trends",
            {"granularity": "monthly"},
        ),
        (
            "/api/v1/zones",
            {"zone_type": "unknown"},
        ),
        (
            "/api/v1/trends",
            {
                "start": "2023-01-04",
                "end_exclusive": "2023-01-03",
            },
        ),
        (
            "/api/v1/zones",
            {
                "start": "2023-01-01",
            },
        ),
        (
            "/api/v1/trends",
            {
                "start": "invalid-date",
            },
        ),
        (
            "/api/v1/zones",
            {
                "expected_activation_id": "invalid",
            },
        ),
    ],
)
def test_invalid_query(
    mobility_client,
    endpoint,
    parameters,
):

    response = mobility_client.get(
        endpoint,
        params=parameters,
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    "endpoint",
    [
        "/api/v1/trends",
        "/api/v1/zones",
    ],
)
def test_activation_consistency(
    mobility_client,
    endpoint,
):

    matching = mobility_client.get(
        endpoint,
        params={
            "expected_activation_id": ACTIVATION_ID,
        },
    )

    assert matching.status_code == 200

    stale = mobility_client.get(
        endpoint,
        params={
            "expected_activation_id": "b" * 64,
        },
    )

    assert stale.status_code == 409

    assert stale.json() == {
        "detail": "Active release changed; reload overview"
    }


def test_empty_query_result(mobility_client):

    response = mobility_client.get(
        "/api/v1/trends",
        params={
            "start": "2023-01-04",
            "end_exclusive": "2023-01-05",
        },
    )

    assert response.status_code == 200
    assert response.json()["data"]["rows"] == []


@pytest.mark.parametrize(
    "endpoint",
    [
        "/api/v1/trends",
        "/api/v1/zones",
    ],
)
def test_mobility_cache_unavailable(
    tmp_path,
    endpoint,
):

    with TestClient(create_app(tmp_path)) as client:

        response = client.get(endpoint)

        assert response.status_code == 503

        assert response.json() == {
            "detail": "Certified cache unavailable",
        }
