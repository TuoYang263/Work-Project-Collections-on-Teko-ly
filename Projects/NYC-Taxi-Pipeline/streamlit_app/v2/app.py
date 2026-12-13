"""R5.4D: V2 frontend and serving integration smoke test."""

import json
import os

from urllib.request import urlopen
from urllib.error import URLError

import streamlit as st


API_BASE_URL = os.environ.get(
    "NYC_SERVING_API_URL",
    "http://127.0.0.1:8000",
).rstrip("/")


def get_json(endpoint: str) -> dict:

    with urlopen(
        API_BASE_URL + endpoint,
        timeout=15,
    ) as response:

        return json.load(response)


st.set_page_config(
    page_title="NYC V2 Serving",
    layout="wide",
)

st.title("NYC Urban Mobility Intelligence Platform")

st.caption(
    "Container Integration Smoke Test"
)

try:

    ready = get_json("/health/ready")

    overview = get_json("/api/v1/overview")

    summary = get_json(
        "/api/v1/operations/summary"
    )

    if (
        overview["activation_id"]
        != summary["activation_id"]
    ):

        st.warning(
            "Active release changed. Reload the page."
        )

        st.stop()

except (
    URLError,
    OSError,
    ValueError,
    KeyError,
):

    st.error(
        "Serving API is currently unavailable."
    )

    st.stop()


st.success(
    f"Serving API: {ready['status'].upper()}"
)

st.caption(
    f"Serving mode: {overview['serving_mode']}"
)

st.write(
    "Release:",
    overview["gold_release_id"],
)

window = overview["logical_window"]

st.write(
    "Historical data window:",
    window["start"],
    "to",
    window["end_exclusive"],
    "(exclusive)",
)

col1, col2, col3 = st.columns(3)

col1.metric(
    "Pickup Trips",
    f"{overview['data']['pickup_trip_count']:,}",
)

col2.metric(
    "Dropoff Trips",
    f"{overview['data']['dropoff_trip_count']:,}",
)

col3.metric(
    "Certified Gold Tables",
    summary["data"]["table_count"],
)

st.subheader("Historical Operations Evidence")

try:

    history = get_json(
        "/api/v1/operations/history"
    )

    st.success(
        "Historical evidence available"
    )

    st.caption(
        "Historical snapshot — not live monitoring"
    )

    st.write(
        {
            "historical_runs": len(
                history["runs"]
            ),
            "publication_events": len(
                history["publication_events"]
            ),
            "documented_incidents": len(
                history["documented_incidents"]
            ),
        }
    )

except (
    URLError,
    OSError,
    ValueError,
    KeyError,
):

    st.warning(
        "Historical operations evidence is unavailable."
    )
