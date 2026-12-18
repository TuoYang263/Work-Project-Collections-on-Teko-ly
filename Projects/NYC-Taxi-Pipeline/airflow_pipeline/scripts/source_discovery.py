
"""Discover and validate published NYC TLC Yellow Taxi source files."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

import requests


INDEX_URL = (
    "https://www.nyc.gov/site/tlc/about/"
    "tlc-trip-record-data.page"
)

SOURCE_BASE_URL = (
    "https://d37ci6vzurychx.cloudfront.net/trip-data/"
)

REQUEST_HEADERS = {
    "User-Agent": "Mozilla/5.0",
    "Accept": "text/html",
}

REQUEST_TIMEOUT = (10, 30)
WINDOW_MONTHS = 3

MONTH_PATTERN = re.compile(
    r"yellow_tripdata_(\d{4}-(?:0[1-9]|1[0-2]))\.parquet"
)


class SourceDiscoveryError(RuntimeError):
    """Source availability or identity cannot be established."""


@dataclass(frozen=True)
class SourceMetadata:
    data_month: str
    url: str
    etag: str
    last_modified: str
    size_bytes: int


@dataclass(frozen=True)
class DiscoveryResult:
    logical_months: tuple[str, ...]
    boundary_month: str
    sources: tuple[SourceMetadata, ...]


def parse_published_months(html: str) -> tuple[str, ...]:
    """Extract unique published months in chronological order."""

    months = tuple(sorted(set(MONTH_PATTERN.findall(html))))

    if not months:
        raise SourceDiscoveryError(
            "No published Yellow Taxi months discovered"
        )

    return months


def shift_month(month_id: str, offset: int) -> str:
    """Shift a YYYY-MM month across calendar-year boundaries."""

    month = date.fromisoformat(f"{month_id}-01")
    index = month.year * 12 + month.month - 1 + offset

    year, month_index = divmod(index, 12)

    return f"{year:04d}-{month_index + 1:02d}"


def select_window(
    published_months: tuple[str, ...],
) -> tuple[str, tuple[str, ...]]:
    """Select the latest three months and required boundary."""

    if not published_months:
        raise SourceDiscoveryError("Published months are empty")

    latest = max(published_months)

    logical_months = tuple(
        shift_month(latest, offset)
        for offset in range(-(WINDOW_MONTHS - 1), 1)
    )

    boundary = shift_month(logical_months[0], -1)

    required = (boundary, *logical_months)
    available = set(published_months)

    missing = [
        month for month in required
        if month not in available
    ]

    if missing:
        raise SourceDiscoveryError(
            f"Required published months missing: {missing}"
        )

    return boundary, logical_months


def fetch_published_months(
    session: requests.Session,
) -> tuple[str, ...]:
    """Read the official TLC publication index."""

    try:
        with session.get(
            INDEX_URL,
            headers=REQUEST_HEADERS,
            timeout=REQUEST_TIMEOUT,
        ) as response:
            response.raise_for_status()
            return parse_published_months(response.text)

    except requests.RequestException as exc:
        raise SourceDiscoveryError(
            "Official TLC publication index unavailable"
        ) from exc


def fetch_source_metadata(
    session: requests.Session,
    month_id: str,
) -> SourceMetadata:
    """Read metadata for a required published source file."""

    url = (
        f"{SOURCE_BASE_URL}"
        f"yellow_tripdata_{month_id}.parquet"
    )

    try:
        with session.head(
            url,
            timeout=REQUEST_TIMEOUT,
            allow_redirects=True,
        ) as response:
            response.raise_for_status()

            if response.status_code != 200:
                raise SourceDiscoveryError(
                    f"Unexpected HTTP status for {month_id}: "
                    f"{response.status_code}"
                )

            etag = response.headers.get("ETag", "").strip()
            last_modified = response.headers.get(
                "Last-Modified", ""
            ).strip()

            try:
                size_bytes = int(
                    response.headers.get("Content-Length", "")
                )
            except ValueError as exc:
                raise SourceDiscoveryError(
                    f"Invalid Content-Length for {month_id}"
                ) from exc

            if not etag or not last_modified or size_bytes <= 0:
                raise SourceDiscoveryError(
                    f"Incomplete source metadata for {month_id}"
                )

            return SourceMetadata(
                data_month=month_id,
                url=url,
                etag=etag,
                last_modified=last_modified,
                size_bytes=size_bytes,
            )

    except requests.RequestException as exc:
        raise SourceDiscoveryError(
            f"Required source unavailable: {month_id}"
        ) from exc


def discover_latest_window(
    session: requests.Session,
) -> DiscoveryResult:
    """Discover a complete candidate window without side effects."""

    published_months = fetch_published_months(session)

    boundary, logical_months = select_window(
        published_months
    )

    sources = tuple(
        fetch_source_metadata(session, month)
        for month in (boundary, *logical_months)
    )

    return DiscoveryResult(
        logical_months=logical_months,
        boundary_month=boundary,
        sources=sources,
    )
