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


def evidence_table(
    records: list,
    fields: dict,
) -> pd.DataFrame:
    """Project only approved public evidence fields."""

    if not isinstance(records, list):

        raise ValueError("Invalid evidence records")

    return pd.DataFrame(
        [
            {
                label: record[key]
                for key, label in fields.items()
            }
            for record in records
        ],
        columns=list(fields.values()),
    )


def render_certified_cache() -> None:

    st.subheader("Certified Cache & Release")

    try:

        summary = client.get_json(
            "/api/v1/operations/summary"
        )

        client.release_identity(summary)

        data = summary["data"]

        if (
            data["evidence_source"] != "CERTIFIED_CACHE"
            or data["live_status_available"] is not False
        ):

            raise ServingError(
                "Unsupported operations evidence."
            )

        checks = pd.DataFrame(
            [
                {
                    "Check": "Cache integrity",
                    "Status": data["cache_integrity"],
                },
                {
                    "Check": "Publication",
                    "Status": data["publication_status"],
                },
                {
                    "Check": "Reconciliation",
                    "Status": data["reconciliation_status"],
                },
                {
                    "Check": "Quality gate",
                    "Status": data["quality_gate_status"],
                },
                {
                    "Check": "Live pipeline status",
                    "Status": data["pipeline_status"],
                },
            ]
        )

        tables = evidence_table(
            data["tables"],
            {
                "table_name": "Gold table",
                "row_count": "Aggregate rows",
                "file_count": "Parquet files",
            },
        )

        table_count = f"{data['table_count']:,}"
        file_count = f"{data['file_count']:,}"
        row_count = f"{data['total_row_count']:,}"

    except (
        ServingError,
        KeyError,
        TypeError,
        ValueError,
    ):

        st.warning(
            "Certified cache evidence is unavailable."
        )

        return

    render_release(summary)

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Certified Gold tables",
        table_count,
    )

    col2.metric(
        "Parquet files",
        file_count,
    )

    col3.metric(
        "Aggregate rows",
        row_count,
    )

    if data["cache_integrity"] == "VERIFIED":

        st.success(
            "Certified cache integrity verified."
        )

    else:

        st.warning(
            "Cache integrity is not verified."
        )

    st.caption(
        "Certification evidence does not establish "
        "current Airflow or Redshift availability."
    )

    st.dataframe(
        checks,
        use_container_width=True,
        hide_index=True,
    )

    with st.expander("Certified Gold table inventory"):

        st.dataframe(
            tables,
            use_container_width=True,
            hide_index=True,
        )


def render_historical_evidence() -> None:

    st.subheader("Historical Operations Evidence")

    try:

        history = client.get_json(
            "/api/v1/operations/history"
        )

        if (
            history["schema_version"] != 1
            or history["evidence_mode"] != "HISTORICAL_SNAPSHOT"
            or history["live_status_available"] is not False
        ):

            raise ServingError(
                "Unsupported historical evidence."
            )

        runs = evidence_table(
            history["runs"],
            {
                "dag_id": "DAG",
                "provenance": "Evidence source",
                "status": "Status",
                "started_at": "Started at",
                "finished_at": "Finished at",
                "failure_stage": "Failure stage",
                "run_ref": "Run reference",
            },
        )

        publications = evidence_table(
            history["publication_events"],
            {
                "event_type": "Event",
                "gold_release_id": "Gold release",
                "publication_status": "Publication",
                "reconciliation_status": "Reconciliation",
                "reconciled_table_count": "Reconciled tables",
                "provenance": "Evidence source",
                "activation_id": "Activation ID",
            },
        )

        publications.insert(
            0,
            "Sequence",
            range(1, len(publications) + 1),
        )

        incidents = evidence_table(
            history["documented_incidents"],
            {
                "incident_code": "Incident",
                "recovery_status": "Recovery status",
                "provenance": "Evidence source",
                "source_document": "Source document",
            },
        )

        generated_at = history["generated_at"]

    except (
        ServingError,
        KeyError,
        TypeError,
        ValueError,
    ):

        st.warning(
            "Historical operations evidence is unavailable."
        )

        return

    st.caption(
        f"Historical snapshot generated at {generated_at}"
    )

    st.caption(
        "Historical records only — not live monitoring."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Historical runs",
        len(runs),
    )

    col2.metric(
        "Publication events",
        len(publications),
    )

    col3.metric(
        "Documented incidents",
        len(incidents),
    )

    st.subheader("Execution history")

    st.caption(
        "Observed terminal workflow and test runs. "
        "Not a complete inventory of pipeline activity."
    )

    run_filter = st.selectbox(
        "Run status",
        ["All", "SUCCEEDED", "FAILED"],
    )

    if run_filter == "All":

        visible_runs = runs

    else:

        visible_runs = runs[
            runs["Status"] == run_filter
        ]

    if visible_runs.empty:

        st.info(
            "No matching historical runs."
        )

    else:

        st.dataframe(
            visible_runs,
            use_container_width=True,
            hide_index=True,
        )

    st.subheader(
        "Publication & Rollback History"
    )

    st.caption(
        "Recorded historical acceptance sequence. "
        "Not the current active release pointer."
    )

    st.dataframe(
        publications,
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Documented Incidents")

    st.caption(
        "Historical acceptance findings and their "
        "recorded recovery outcomes."
    )

    if incidents.empty:

        st.info(
            "No documented incidents in this snapshot."
        )

    else:

        st.dataframe(
            incidents,
            use_container_width=True,
            hide_index=True,
        )


def render_operations() -> None:

    st.header("Platform Operations Center")

    st.caption(
        "Read-only operational evidence. "
        "Live pipeline monitoring is unavailable."
    )

    render_certified_cache()

    st.divider()

    render_historical_evidence()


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
