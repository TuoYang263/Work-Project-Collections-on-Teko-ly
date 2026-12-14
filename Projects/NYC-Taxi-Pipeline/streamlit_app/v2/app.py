"""R5.5A-1: NYC V2 Mobility Explorer."""

from datetime import date, timedelta

import pandas as pd
import plotly.express as px
import streamlit as st

from serving_client import ServingClient, ServingError


METRICS = {
    "trip_count": "Trips",
    "total_passengers": "Passengers",
    "estimated_avg_fare": "Estimated average fare (USD)",
    "estimated_avg_tip": "Estimated average tip (USD)",
    "estimated_avg_distance": "Estimated average distance (miles)",
}


client = ServingClient()


def render_release(response: dict) -> None:

    window = response["logical_window"]

    st.caption(
        f"Serving mode: {response['serving_mode']} | "
        f"Certified window: {window['start']} "
        f"to {window['end_exclusive']} (exclusive)"
    )

    with st.expander("Release identity"):

        st.write(
            "Gold release:",
            response["gold_release_id"],
        )

        st.code(
            response["activation_id"],
            language=None,
        )


def render_mobility() -> None:

    st.header("Public Mobility Explorer")

    st.caption(
        "Historical NYC Yellow Taxi demand and mobility analytics. "
        "Not live taxi availability."
    )

    try:

        overview = client.get_json(
            "/api/v1/overview"
        )

        client.release_identity(overview)

        window = overview["logical_window"]

        first_day = date.fromisoformat(
            window["start"]
        )

        last_day = (
            date.fromisoformat(
                window["end_exclusive"]
            )
            - timedelta(days=1)
        )

        activation = overview["activation_id"]

        selected_dates = st.date_input(
            "Analysis date range",
            value=(first_day, last_day),
            min_value=first_day,
            max_value=last_day,
            key=f"window_{activation}",
        )

        if len(selected_dates) != 2:

            st.info("Select a start and end date.")

            return

        start, end = selected_dates

        end_exclusive = (
            end + timedelta(days=1)
        )

        granularity = st.selectbox(
            "Time granularity",
            ["hourly", "daily", "weekly"],
            index=1,
            format_func=str.title,
        )

        metric = st.selectbox(
            "Metric",
            list(METRICS),
            format_func=METRICS.get,
        )

        zone_type = st.radio(
            "Zone type",
            ["pickup", "dropoff"],
            horizontal=True,
            format_func=str.title,
        )

        parameters = {
            "start": start.isoformat(),
            "end_exclusive": end_exclusive.isoformat(),
        }

        trends = client.get_pinned(
            "/api/v1/trends",
            overview,
            granularity=granularity,
            **parameters,
        )

        zones = client.get_pinned(
            "/api/v1/zones",
            overview,
            zone_type=zone_type,
            **parameters,
        )

        for response in (trends, zones):

            data = response["data"]

            if (
                data["start"] != parameters["start"]
                or data["end_exclusive"]
                != parameters["end_exclusive"]
            ):

                raise ServingError(
                    "Inconsistent query window."
                )

        trend_df = pd.DataFrame(
            trends["data"]["rows"]
        )

        zone_df = pd.DataFrame(
            zones["data"]["rows"]
        )

    except ServingError as error:

        st.error(str(error))

        return

    except (KeyError, TypeError, ValueError):

        st.error("Invalid mobility response.")

        return

    render_release(overview)

    st.subheader("Certified release overview")

    col1, col2 = st.columns(2)

    col1.metric(
        "Pickup trips — full release",
        f"{overview['data']['pickup_trip_count']:,}",
    )

    col2.metric(
        "Dropoff trips — full release",
        f"{overview['data']['dropoff_trip_count']:,}",
    )

    st.divider()

    st.subheader("Mobility demand trends")

    if trend_df.empty:

        st.info(
            "No trend records for the selected period."
        )

    else:

        trend_df["bucket_start"] = pd.to_datetime(
            trend_df["bucket_start"]
        )

        st.metric(
            "Pickup trips — selected period",
            f"{int(trend_df['trip_count'].sum()):,}",
        )

        figure = px.line(
            trend_df,
            x="bucket_start",
            y=metric,
            labels={
                "bucket_start": "NYC local time",
                metric: METRICS[metric],
            },
            markers=granularity != "hourly",
        )

        figure.update_layout(
            height=390,
            margin=dict(l=20, r=20, t=20, b=20),
        )

        st.plotly_chart(
            figure,
            use_container_width=True,
        )

        if granularity == "weekly":

            st.caption(
                "Weekly buckets begin on Monday. "
                "Boundary weeks may be partial."
            )

    st.subheader(
        f"{zone_type.title()} zone ranking"
    )

    if zone_df.empty:

        st.info(
            "No zone records for the selected period."
        )

    else:

        ranked = (
            zone_df.dropna(subset=[metric])
            .nlargest(15, metric)
            .sort_values(metric)
            .copy()
        )

        if ranked.empty:

            st.info(
                "The selected metric is unavailable."
            )

        else:

            ranked["zone_label"] = (
                "Zone "
                + ranked["zone_id"].astype(str)
            )

            figure = px.bar(
                ranked,
                x=metric,
                y="zone_label",
                orientation="h",
                labels={
                    "zone_label": "Taxi zone",
                    metric: METRICS[metric],
                },
            )

            figure.update_layout(
                height=500,
                margin=dict(
                    l=20, r=20, t=20, b=20
                ),
            )

            st.plotly_chart(
                figure,
                use_container_width=True,
            )

        with st.expander("Zone data"):

            st.dataframe(
                zone_df,
                use_container_width=True,
                hide_index=True,
            )

    if metric.startswith("estimated_"):

        st.caption(
            "Averages are trip-count-weighted estimates "
            "from certified Gold aggregates, "
            "not exact raw-trip averages."
        )


def render_operations() -> None:

    st.header("Platform Operations Center")

    st.caption(
        "Read-only operational evidence. "
        "Live pipeline monitoring is unavailable."
    )

    st.subheader("Certified cache status")

    try:

        summary = client.get_json(
            "/api/v1/operations/summary"
        )

        client.release_identity(summary)

        render_release(summary)

        st.metric(
            "Certified Gold tables",
            summary["data"]["table_count"],
        )

        st.success(
            "Certified cache evidence available."
        )

    except (
        ServingError,
        KeyError,
        TypeError,
    ):

        st.warning(
            "Certified cache evidence is unavailable."
        )

    st.subheader("Historical operations evidence")

    try:

        history = client.get_json(
            "/api/v1/operations/history"
        )

        st.caption(
            "Historical snapshot generated at "
            + history["generated_at"]
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Historical runs",
            len(history["runs"]),
        )

        col2.metric(
            "Publication events",
            len(history["publication_events"]),
        )

        col3.metric(
            "Documented incidents",
            len(history["documented_incidents"]),
        )

    except (
        ServingError,
        KeyError,
        TypeError,
    ):

        st.warning(
            "Historical operations evidence is unavailable."
        )


st.set_page_config(
    page_title="NYC Mobility Intelligence",
    layout="wide",
)

st.title("NYC Urban Mobility Intelligence Platform")

page = st.sidebar.radio(
    "Navigation",
    [
        "Public Mobility Explorer",
        "Platform Operations Center",
    ],
)

st.sidebar.button("Refresh data")

if page == "Public Mobility Explorer":

    render_mobility()

else:

    render_operations()
