"""R5.4A: HTTP adapter for the certified-cache serving API."""

import logging
import os

from datetime import date
from pathlib import Path
from typing import Literal

import duckdb

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, NonNegativeInt

from scripts.serving_api import get_overview

from scripts.serving_cache_duckdb import (
    open_serving_session,
)


CACHE_ROOT_ENV = "NYC_SERVING_CACHE_ROOT"

logger = logging.getLogger(__name__)


class LogicalWindow(BaseModel):

    start: date
    end_exclusive: date
    anchor: Literal["PICKUP_DATETIME"]


class OverviewMetrics(BaseModel):

    pickup_trip_count: NonNegativeInt
    dropoff_trip_count: NonNegativeInt


class OverviewResponse(BaseModel):

    schema_version: Literal[1]
    serving_mode: Literal["CACHED"]

    gold_release_id: str
    activation_id: str

    logical_window: LogicalWindow
    data: OverviewMetrics


class HealthResponse(BaseModel):

    status: Literal["alive", "ready"]


class ErrorResponse(BaseModel):

    detail: str


def _cache_unavailable(
    error: Exception,
) -> HTTPException:

    # Do not expose paths, credentials or low-level
    # errors to clients.

    logger.warning(
        "Certified cache unavailable: %s",
        type(error).__name__,
    )

    return HTTPException(
        status_code=503,
        detail="Certified cache unavailable",
    )


def create_app(
    cache_root: Path | None = None,
) -> FastAPI:
    """Construct an independent application with explicit cache configuration."""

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

    return app
