
"""R5.4B: historical mobility analytics over a pinned Gold release."""

from datetime import date
from pathlib import Path

from scripts.serving_api import _build_response
from scripts.serving_cache_duckdb import open_serving_session


MAX_QUERY_DAYS = 366

TREND_BUCKETS = {
    "hourly": "date_trunc('hour', pickup_hour)",
    "daily": "date_trunc('day', pickup_hour)",
    "weekly": "date_trunc('week', pickup_hour)",
}

ZONE_SOURCES = {
    "pickup": (
        "zone_summary_pickup_daily",
        "pickup_day",
    ),
    "dropoff": (
        "zone_summary_dropoff_daily",
        "dropoff_day",
    ),
}


class QueryWindowError(ValueError):
    """Invalid or unsupported query window."""


class ActivationChangedError(ValueError):
    """The active release no longer matches the client's expectation."""


def _resolve_window(
    pinned,
    start: date | None,
    end_exclusive: date | None,
) -> tuple[date, date]:

    window = pinned.identity["logical_window"]

    release_start = date.fromisoformat(window["start"])
    release_end = date.fromisoformat(window["end_exclusive"])

    query_start = start if start is not None else release_start

    query_end = (
        end_exclusive
        if end_exclusive is not None
        else release_end
    )

    if query_start >= query_end:
        raise QueryWindowError(
            "Start must precede end_exclusive"
        )

    if (
        query_start < release_start
        or query_end > release_end
    ):
        raise QueryWindowError(
            "Query window is outside the certified release"
        )

    if (query_end - query_start).days > MAX_QUERY_DAYS:
        raise QueryWindowError(
            f"Query window cannot exceed {MAX_QUERY_DAYS} days"
        )

    return query_start, query_end


def _validate_activation(
    pinned,
    expected_activation_id: str | None,
) -> None:

    if expected_activation_id is None:
        return

    if (
        pinned.identity["activation_id"]
        != expected_activation_id
    ):
        raise ActivationChangedError(
            "Active release changed; reload overview"
        )


def  _weighted_average(column: str) -> str:
    """Build an application-owned weighted-average expression."""

    return f"""
        ROUND(
            SUM(
                CAST({column} AS DOUBLE) * trip_count
            )
            /
            NULLIF(
                SUM(
                    CASE
                        WHEN {column} IS NOT NULL
                        THEN trip_count
                        ELSE 0
                    END
                ),
                0
            ),
            2
        )
    """


METRIC_SQL = f"""
    SUM(trip_count) AS trip_count,
    SUM(total_passengers) AS total_passengers,

    {_weighted_average("avg_fare")}
        AS estimated_avg_fare,

    {_weighted_average("avg_tip")}
        AS estimated_avg_tip,

    {_weighted_average("avg_distance")}
        AS estimated_avg_distance
"""


def _fetch_records(connection, sql: str, parameters: list) -> list[dict]:

    cursor = connection.execute(
        sql,
        parameters,
    )

    columns = [
        item[0]
        for item in cursor.description
    ]

    return [
        dict(zip(columns, row))
        for row in cursor.fetchall()
    ]


def _query_metadata(
    start: date,
    end_exclusive: date,
) -> dict:

    return {
        "start": start.isoformat(),
        "end_exclusive": end_exclusive.isoformat(),
        "average_method": "TRIP_COUNT_WEIGHTED_ESTIMATE",
    }


def get_trends(
    cache_root: Path,
    *,
    granularity: str = "daily",
    start: date | None = None,
    end_exclusive: date | None = None,
    expected_activation_id: str | None = None,
) -> dict:

    if granularity not in TREND_BUCKETS:
        raise QueryWindowError(
            "Unsupported trend granularity"
        )

    bucket_expression = TREND_BUCKETS[granularity]

    with open_serving_session(cache_root) as (
        pinned,
        connection,
    ):

        _validate_activation(
            pinned,
            expected_activation_id,
        )

        query_start, query_end = _resolve_window(
            pinned,
            start,
            end_exclusive,
        )

        sql = f"""
            SELECT
                {bucket_expression} AS bucket_start,
                {METRIC_SQL}
            FROM trip_summary_hourly
            WHERE pickup_hour >= ?
              AND pickup_hour < ?
            GROUP BY bucket_start
            ORDER BY bucket_start
        """

        records = _fetch_records(
            connection,
            sql,
            [query_start, query_end],
        )

        return _build_response(
            pinned,
            {
                **_query_metadata(
                    query_start,
                    query_end,
                ),
                "granularity": granularity,
                "time_basis": "NYC_LOCAL",
                "rows": records,
            },
        )


def get_zones(
    cache_root: Path,
    *,
    zone_type: str = "pickup",
    start: date | None = None,
    end_exclusive: date | None = None,
    expected_activation_id: str | None = None,
) -> dict:

    if zone_type not in ZONE_SOURCES:
        raise QueryWindowError(
            "Unsupported zone type"
        )

    table_name, day_column = ZONE_SOURCES[zone_type]

    with open_serving_session(cache_root) as (
        pinned,
        connection,
    ):

        _validate_activation(
            pinned,
            expected_activation_id,
        )

        query_start, query_end = _resolve_window(
            pinned,
            start,
            end_exclusive,
        )

        sql = f"""
            SELECT
                zone_id,
                {METRIC_SQL}
            FROM {table_name}
            WHERE {day_column} >= ?
              AND {day_column} < ?
            GROUP BY zone_id
            ORDER BY zone_id
        """

        records = _fetch_records(
            connection,
            sql,
            [query_start, query_end],
        )

        return _build_response(
            pinned,
            {
                **_query_metadata(
                    query_start,
                    query_end,
                ),
                "zone_type": zone_type,
                "rows": records,
            },
        )
