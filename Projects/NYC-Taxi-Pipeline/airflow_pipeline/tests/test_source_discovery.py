
"""Unit tests for NYC TLC source discovery."""

from unittest.mock import MagicMock

import pytest
import requests

from scripts.source_discovery import (
    INDEX_URL,
    SourceDiscoveryError,
    discover_latest_window,
    fetch_published_months,
    fetch_source_metadata,
    parse_published_months,
    select_window,
    shift_month,
)


def make_response(
    *,
    status=200,
    text="",
    headers=None,
):
    response = MagicMock()
    response.status_code = status
    response.text = text
    response.headers = headers or {}

    if status >= 400:
        response.raise_for_status.side_effect = (
            requests.HTTPError(str(status))
        )

    response.__enter__.return_value = response

    return response


def make_headers():
    return {
        "ETag": '"abc123-4"',
        "Last-Modified": "Mon, 07 Dec 2026 16:22:08 GMT",
        "Content-Length": "75037842",
    }


def test_parse_published_months():
    html = """
    yellow_tripdata_2026-10.parquet
    yellow_tripdata_2026-08.parquet
    yellow_tripdata_2026-10.parquet
    green_tripdata_2026-11.parquet
    yellow_tripdata_2026-13.parquet
    """

    assert parse_published_months(html) == (
        "2026-08",
        "2026-10",
    )


def test_parse_empty_index():
    with pytest.raises(SourceDiscoveryError):
        parse_published_months("<html></html>")


@pytest.mark.parametrize(
    "month, offset, expected",
    [
        ("2026-01", -1, "2025-12"),
        ("2026-12", 1, "2027-01"),
        ("2026-02", -3, "2025-11"),
        ("2026-08", 0, "2026-08"),
    ],
)
def test_shift_month(month, offset, expected):
    assert shift_month(month, offset) == expected


def test_select_latest_window():
    published = (
        "2026-06",
        "2026-07",
        "2026-08",
        "2026-09",
        "2026-10",
    )

    boundary, logical = select_window(published)

    assert boundary == "2026-07"
    assert logical == (
        "2026-08",
        "2026-09",
        "2026-10",
    )


def test_select_cross_year_window():
    published = (
        "2025-11",
        "2025-12",
        "2026-01",
        "2026-02",
    )

    boundary, logical = select_window(published)

    assert boundary == "2025-11"
    assert logical == (
        "2025-12",
        "2026-01",
        "2026-02",
    )


@pytest.mark.parametrize(
    "published",
    [
        (),
        ("2026-07", "2026-09", "2026-10"),
        ("2026-08", "2026-09", "2026-10"),
    ],
)
def test_select_incomplete_window(published):
    with pytest.raises(SourceDiscoveryError):
        select_window(published)


@pytest.mark.parametrize("status", [403, 404, 500, 503])
def test_index_http_failure(status):
    session = MagicMock()
    session.get.return_value = make_response(
        status=status
    )

    with pytest.raises(SourceDiscoveryError):
        fetch_published_months(session)


def test_index_timeout():
    session = MagicMock()
    session.get.side_effect = requests.Timeout()

    with pytest.raises(SourceDiscoveryError):
        fetch_published_months(session)


def test_fetch_source_metadata():
    session = MagicMock()
    session.head.return_value = make_response(
        headers=make_headers()
    )

    result = fetch_source_metadata(
        session, "2026-10"
    )

    assert result.data_month == "2026-10"
    assert result.etag == '"abc123-4"'
    assert result.size_bytes == 75037842
    assert result.url.endswith(
        "yellow_tripdata_2026-10.parquet"
    )


@pytest.mark.parametrize(
    "header",
    ["ETag", "Last-Modified", "Content-Length"],
)
def test_missing_metadata(header):
    headers = make_headers()
    del headers[header]

    session = MagicMock()
    session.head.return_value = make_response(
        headers=headers
    )

    with pytest.raises(SourceDiscoveryError):
        fetch_source_metadata(session, "2026-10")


@pytest.mark.parametrize(
    "length",
    ["0", "-1", "invalid"],
)
def test_invalid_content_length(length):
    headers = make_headers()
    headers["Content-Length"] = length

    session = MagicMock()
    session.head.return_value = make_response(
        headers=headers
    )

    with pytest.raises(SourceDiscoveryError):
        fetch_source_metadata(session, "2026-10")


@pytest.mark.parametrize(
    "status", [206, 403, 404, 500, 503]
)
def test_source_http_failure(status):
    session = MagicMock()
    session.head.return_value = make_response(
        status=status,
        headers=make_headers(),
    )

    with pytest.raises(SourceDiscoveryError):
        fetch_source_metadata(session, "2026-10")


def test_source_timeout():
    session = MagicMock()
    session.head.side_effect = requests.Timeout()

    with pytest.raises(SourceDiscoveryError):
        fetch_source_metadata(session, "2026-10")


def test_discover_latest_window():
    session = MagicMock()

    session.get.return_value = make_response(
        text="""
        yellow_tripdata_2026-07.parquet
        yellow_tripdata_2026-08.parquet
        yellow_tripdata_2026-09.parquet
        yellow_tripdata_2026-10.parquet
        """
    )

    session.head.return_value = make_response(
        headers=make_headers()
    )

    result = discover_latest_window(session)

    assert result.boundary_month == "2026-07"
    assert result.logical_months == (
        "2026-08",
        "2026-09",
        "2026-10",
    )

    assert tuple(
        source.data_month for source in result.sources
    ) == (
        "2026-07",
        "2026-08",
        "2026-09",
        "2026-10",
    )

    assert session.get.call_count == 1
    assert session.get.call_args.args[0] == INDEX_URL
    assert session.head.call_count == 4


def test_discovery_fails_on_unavailable_boundary():
    session = MagicMock()

    session.get.return_value = make_response(
        text="""
        yellow_tripdata_2026-07.parquet
        yellow_tripdata_2026-08.parquet
        yellow_tripdata_2026-09.parquet
        yellow_tripdata_2026-10.parquet
        """
    )

    session.head.return_value = make_response(
        status=403
    )

    with pytest.raises(SourceDiscoveryError):
        discover_latest_window(session)

    assert session.head.call_count == 1


def test_discovery_stops_on_index_failure():
    session = MagicMock()
    session.get.side_effect = requests.Timeout()

    with pytest.raises(SourceDiscoveryError):
        discover_latest_window(session)

    session.head.assert_not_called()
