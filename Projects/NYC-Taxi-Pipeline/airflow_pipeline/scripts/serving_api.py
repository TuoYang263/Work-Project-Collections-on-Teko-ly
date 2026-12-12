"""R5.4A: unified read-only serving business logic."""

from pathlib import Path

from scripts.serving_cache_duckdb import open_serving_session


SERVING_SCHEMA_VERSION = 1


def _build_response(pinned, data: dict) -> dict:

    identity = pinned.identity

    return {
        "schema_version": SERVING_SCHEMA_VERSION,
        "serving_mode": "CACHED",
        "gold_release_id": identity["gold_release_id"],
        "activation_id": identity["activation_id"],
        "logical_window": identity["logical_window"],
        "data": data,
    }


def get_overview(cache_root: Path) -> dict:
    """Return historical mobility metrics from one pinned activation."""

    with open_serving_session(cache_root) as (
        pinned,
        connection,
    ):

        row = connection.execute(
            """
            SELECT
                (
                    SELECT COALESCE(SUM(trip_count), 0)
                    FROM trip_summary_hourly
                ) AS pickup_trip_count,

                (
                    SELECT COALESCE(SUM(trip_count), 0)
                    FROM zone_summary_dropoff_daily
                ) AS dropoff_trip_count
            """
        ).fetchone()

        return _build_response(
            pinned,
            {
                "pickup_trip_count": int(row[0]),
                "dropoff_trip_count": int(row[1]),
            },
        )
