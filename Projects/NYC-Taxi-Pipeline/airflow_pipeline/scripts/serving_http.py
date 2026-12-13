"""R5.4A/B: HTTP adapter for the certified-cache serving API."""

import logging
import os

from datetime import date, datetime
from pathlib import Path
from typing import Literal

import duckdb

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, FiniteFloat, NonNegativeInt

from scripts.serving_api import get_overview
from scripts.serving_cache_duckdb import open_serving_session

from scripts.serving_mobility import (
    ActivationChangedError,
    QueryWindowError,
    get_trends,
    get_zones,
)

from scripts.serving_operations_history import (
    OperationsHistory,
    load_operations_history,
)

from scripts.serving_operations import (
    get_operations_summary,
)

CACHE_ROOT_ENV = "NYC_SERVING_CACHE_ROOT"

OPERATIONS_HISTORY_PATH_ENV = (
    "NYC_OPERATIONS_HISTORY_PATH"
)

OPERATIONS_HISTORY_SHA256_ENV = (
    "NYC_OPERATIONS_HISTORY_SHA256"
)

logger = logging.getLogger(__name__)


class LogicalWindow(BaseModel):

    start: date
    end_exclusive: date
    anchor: Literal["PICKUP_DATETIME"]


class ServingResponse(BaseModel):

    schema_version: Literal[1]
    serving_mode: Literal["CACHED"]

    gold_release_id: str
    activation_id: str

    logical_window: LogicalWindow


class OverviewMetrics(BaseModel):

    pickup_trip_count: NonNegativeInt
    dropoff_trip_count: NonNegativeInt


class OverviewResponse(ServingResponse):

    data: OverviewMetrics


class MobilityMetrics(BaseModel):

    trip_count: NonNegativeInt
    total_passengers: NonNegativeInt | None

    estimated_avg_fare: FiniteFloat | None
    estimated_avg_tip: FiniteFloat | None
    estimated_avg_distance: FiniteFloat | None


class TrendRow(MobilityMetrics):

    bucket_start: datetime


class ZoneRow(MobilityMetrics):

    zone_id: int


class QueryWindow(BaseModel):

    start: date
    end_exclusive: date

    average_method: Literal[
        "TRIP_COUNT_WEIGHTED_ESTIMATE"
    ]


class TrendData(QueryWindow):

    granularity: Literal["hourly", "daily", "weekly"]
    time_basis: Literal["NYC_LOCAL"]

    rows: list[TrendRow]


class ZoneData(QueryWindow):

    zone_type: Literal["pickup", "dropoff"]

    rows: list[ZoneRow]


class TrendResponse(ServingResponse):

    data: TrendData

class ZoneResponse(ServingResponse):

    data: ZoneData

class OperationsTable(BaseModel):

    table_name: str
    row_count: NonNegativeInt
    file_count: NonNegativeInt


class OperationsSummaryData(BaseModel):

    evidence_source: Literal["CERTIFIED_CACHE"]

    cache_integrity: Literal["VERIFIED"]

    publication_status: Literal[
        "VERIFIED_AT_CERTIFICATION"
    ]

    reconciliation_status: Literal[
        "VERIFIED_AT_CERTIFICATION"
    ]

    quality_gate_status: Literal["NOT_AVAILABLE"]

    pipeline_status: Literal["UNKNOWN"]

    live_status_available: Literal[False]

    table_count: NonNegativeInt

    file_count: NonNegativeInt

    total_row_count: NonNegativeInt

    tables: list[OperationsTable]


class OperationsSummaryResponse(ServingResponse):

    data: OperationsSummaryData

class HealthResponse(BaseModel):

    status: Literal["alive", "ready"]


class ErrorResponse(BaseModel):

    detail: str


def _cache_unavailable(error: Exception) -> HTTPException:

    logger.warning(
        "Certified cache unavailable: %s",
        type(error).__name__,
    )

    return HTTPException(
        status_code=503,
        detail="Certified cache unavailable",
    )


def _execute_mobility_query(
    query_function,
    root: Path,
    **parameters,
) -> dict:

    try:

        return query_function(
            root,
            **parameters,
        )

    except ActivationChangedError as error:

        raise HTTPException(
            status_code=409,
            detail=str(error),
        ) from error

    except QueryWindowError as error:

        raise HTTPException(
            status_code=422,
            detail=str(error),
        ) from error

    except (
        ValueError,
        OSError,
        duckdb.Error,
    ) as error:

        raise _cache_unavailable(error) from error


def create_app(
    cache_root: Path | None = None,
    *,
    history_path: Path | None = None,
    history_sha256: str | None = None,
) -> FastAPI:

    if cache_root is None:

        value = os.environ.get(CACHE_ROOT_ENV)

        if not value:
            raise ValueError(
                f"{CACHE_ROOT_ENV} is required"
            )

        cache_root = Path(value)

    root = Path(cache_root)

    if not root.is_absolute():
        raise ValueError(
            "Cache root must be an absolute path"
        )

    if history_path is None:

        history_value = os.environ.get(
            OPERATIONS_HISTORY_PATH_ENV
        )

        if history_value:

            history_path = Path(history_value)

    if history_sha256 is None:

        history_sha256 = os.environ.get(
            OPERATIONS_HISTORY_SHA256_ENV
        )

    app = FastAPI(
        title="NYC Mobility Serving API",
        version="1.0.0",
    )

    unavailable = {
        503: {
            "model": ErrorResponse,
            "description": "Certified cache unavailable",
        }
    }

    mobility_errors = {
        **unavailable,
        409: {
            "model": ErrorResponse,
            "description": "Active release changed",
        },
    }

    @app.get(
        "/health/live",
        response_model=HealthResponse,
    )
    def liveness():

        return {
            "status": "alive"
        }

    @app.get(
        "/health/ready",
        response_model=HealthResponse,
        responses=unavailable,
    )
    def readiness():

        try:

            with open_serving_session(root):

                return {
                    "status": "ready"
                }

        except (
            ValueError,
            OSError,
            duckdb.Error,
        ) as error:

            raise _cache_unavailable(error) from error

    @app.get(
        "/api/v1/overview",
        response_model=OverviewResponse,
        responses=unavailable,
    )
    def overview():

        try:

            return get_overview(root)

        except (
            ValueError,
            OSError,
            duckdb.Error,
        ) as error:

            raise _cache_unavailable(error) from error

    @app.get(
        "/api/v1/trends",
        response_model=TrendResponse,
        responses=mobility_errors,
    )
    def trends(
        granularity: Literal[
            "hourly",
            "daily",
            "weekly",
        ] = "daily",
        start: date | None = None,
        end_exclusive: date | None = None,
        expected_activation_id: str | None = Query(
            default=None,
            min_length=64,
            max_length=64,
            pattern=r"^[0-9a-f]{64}$",
        ),
    ):

        return _execute_mobility_query(
            get_trends,
            root,
            granularity=granularity,
            start=start,
            end_exclusive=end_exclusive,
            expected_activation_id=expected_activation_id,
        )

    @app.get(
        "/api/v1/zones",
        response_model=ZoneResponse,
        responses=mobility_errors,
    )
    def zones(
        zone_type: Literal[
            "pickup",
            "dropoff",
        ] = "pickup",
        start: date | None = None,
        end_exclusive: date | None = None,
        expected_activation_id: str | None = Query(
            default=None,
            min_length=64,
            max_length=64,
            pattern=r"^[0-9a-f]{64}$",
        ),
    ):

        return _execute_mobility_query(
            get_zones,
            root,
            zone_type=zone_type,
            start=start,
            end_exclusive=end_exclusive,
            expected_activation_id=expected_activation_id,
        )

    @app.get(
        "/api/v1/operations/summary",
        response_model=OperationsSummaryResponse,
        responses=mobility_errors,
    )
    def operations_summary(
        expected_activation_id: str | None = Query(
            default=None,
            min_length=64,
            max_length=64,
            pattern=r"^[0-9a-f]{64}$",
        ),
    ):

        return _execute_mobility_query(
            get_operations_summary,
            root,
            expected_activation_id=expected_activation_id,
        )

    @app.get(
        "/api/v1/operations/history",
        response_model=OperationsHistory,
        responses={
            503: {
                "model": ErrorResponse,
                "description": (
                    "Historical operations evidence unavailable"
                ),
            }
        },
    )
    def operations_history():

        try:

            if (
                history_path is None
                or history_sha256 is None
            ):

                raise ValueError(
                    "History evidence not configured"
                )

            return load_operations_history(
                history_path,
                expected_sha256=history_sha256,
            )

        except (
            ValueError,
            OSError,
        ) as error:

            logger.warning(
                "Operations history unavailable: %s",
                type(error).__name__,
            )

            raise HTTPException(
                status_code=503,
                detail=(
                    "Historical operations evidence unavailable"
                ),
            ) from error

    return app
