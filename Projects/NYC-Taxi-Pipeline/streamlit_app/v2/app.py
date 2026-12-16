"""R5.5A-3: NYC V2 Mobility Explorer and Operations Center."""

from datetime import date, timedelta

import pandas as pd
import plotly.express as px
import streamlit as st

from serving_client import ServingClient, ServingError
from zone_view import (
    render_zone_view,
    render_period_ranking,
)
from playback_ui import (
    clear_playback,
    get_mobility_overview,
    invalidate_playback,
    playback_identity,
    refresh_mobility,
    render_playback,
)


METRICS = {
    "trip_count": "Trips",
    "total_passengers": "Passengers",
    "estimated_avg_fare": "Estimated average fare (USD)",
    "estimated_avg_tip": "Estimated average tip (USD)",
    "estimated_avg_distance": "Estimated average distance (miles)",
}


client = ServingClient()



STATUS_LABELS = {
    "VERIFIED": "Verified",
    "VERIFIED_AT_CERTIFICATION": "Verified at certification",
    "NOT_AVAILABLE": "Not available",
    "UNKNOWN": "Unknown",
    "SUCCEEDED": "Succeeded",
    "FAILED": "Failed",
    "PUBLISHED_VERIFIED": "Published & verified",
    "RECONCILED": "Reconciled",
    "RECOVERED": "Recovered",
    "PUBLICATION": "Publication",
    "ROLLBACK": "Rollback",
    "OBSERVED_WORKFLOW_RUN": "Workflow execution",
    "OBSERVED_TEST_RUN": "Test execution",
    "HISTORICAL_ACCEPTANCE": "Historical acceptance",
    "DOCUMENTED_HISTORICAL_ACCEPTANCE": "Documented acceptance",
    "COPY_PERMISSION_FAILURE": "COPY permission failure",
    "INTERRUPTED_ROLLBACK": "Interrupted rollback",
}


def friendly_label(value):
    """Translate presentation labels without changing API values."""

    return STATUS_LABELS.get(value, value)


def status_color(value):

    if value in {
        "VERIFIED",
        "VERIFIED_AT_CERTIFICATION",
        "SUCCEEDED",
        "PUBLISHED_VERIFIED",
        "RECONCILED",
        "RECOVERED",
    }:
        return "color: #69C5A3"

    if value == "FAILED":
        return "color: #F28B82"

    if value in {"UNKNOWN", "NOT_AVAILABLE"}:
        return "color: #A0AEC0"

    return "color: #F0BD72"


def format_duration(seconds):

    if pd.isna(seconds) or seconds < 0:
        return "Unavailable"

    seconds = int(seconds)

    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)

    if hours:
        return f"{hours}h {minutes:02d}m {seconds:02d}s"

    if minutes:
        return f"{minutes}m {seconds:02d}s"

    return f"{seconds}s"


def format_utc(value):

    timestamp = pd.to_datetime(
        value,
        utc=True,
        errors="coerce",
    )

    if pd.isna(timestamp):
        return "Unavailable"

    return timestamp.strftime(
        "%b %d, %Y %H:%M:%S UTC"
    )


def short_reference(value):

    if not isinstance(value, str) or not value:
        return "Unavailable"

    if len(value) <= 16:
        return value

    return value[:12] + "…"


def save_widget_value(widget_key, state_key):

    st.session_state[state_key] = (
        st.session_state[widget_key]
    )


def restore_widget_value(
    widget_key,
    state_key,
    default,
):

    if widget_key not in st.session_state:

        st.session_state[widget_key] = (
            st.session_state.get(
                state_key,
                default,
            )
        )


def select_page(page):

    st.session_state["platform_navigation"] = page


def render_release(response: dict) -> None:

    window = response["logical_window"]

    start = date.fromisoformat(window["start"])
    end = (
        date.fromisoformat(window["end_exclusive"])
        - timedelta(days=1)
    )

    st.caption(
        f"Serving mode: {response['serving_mode']} · "
        f"Certified window: {start:%b %d, %Y} – "
        f"{end:%b %d, %Y} (inclusive)"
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


def render_mobility(view: str) -> None:

    page_titles = {
        "Overview": "Mobility overview",
        "Demand trends": "Demand over time",
        "Geography": "Geographic demand",
    }

    st.title(page_titles[view])

    st.caption(
        "Historical NYC Yellow Taxi data "
        "· Not live taxi availability"
    )

    try:
        overview = get_mobility_overview(client)
        client.release_identity(overview)

        window = overview["logical_window"]

        first_day = date.fromisoformat(window["start"])
        last_day = (
            date.fromisoformat(window["end_exclusive"])
            - timedelta(days=1)
        )

        if view == "Overview":
            render_mobility_overview(overview)
            return

        activation = overview["activation_id"]

        date_col, context_col = st.columns([1, 1])

        date_widget_key = f"window_{activation}"
        date_state_key = "mobility_saved_window"

        saved = st.session_state.get(date_state_key)

        if (
            saved is None
            or saved[0] != activation
        ):
            st.session_state[date_state_key] = (
                activation,
                (first_day, last_day),
            )

        def save_dates():

            st.session_state[date_state_key] = (
                activation,
                st.session_state[date_widget_key],
            )

        selected_dates = date_col.date_input(
            "Analysis date range",
            value=st.session_state[date_state_key][1],
            min_value=first_day,
            max_value=last_day,
            key=date_widget_key,
            on_change=save_dates,
            format="YYYY/MM/DD",
        )

        if len(selected_dates) != 2:
            clear_playback()
            st.info("Select a start and end date.")
            return

        start, end = selected_dates
        end_exclusive = end + timedelta(days=1)

        # Keep the direction independently of widget lifecycle.
        if "mobility_zone_direction" not in st.session_state:
            st.session_state["mobility_zone_direction"] = "pickup"

        zone_type = st.session_state["mobility_zone_direction"]

        invalidate_playback(
            playback_identity(
                overview,
                start,
                end_exclusive,
                zone_type,
            )
        )

        parameters = {
            "start": start.isoformat(),
            "end_exclusive": end_exclusive.isoformat(),
        }

        with context_col:
            st.caption("Data context")
            st.markdown(
                f"**Certified historical data** · "
                f"{(end_exclusive - start).days} selected days"
            )

        if view == "Demand trends":
            render_mobility_trends(
                overview,
                parameters,
            )
            return

        render_mobility_geography(
            overview,
            parameters,
            start,
            end,
            end_exclusive,
        )

    except ServingError as error:
        if error.status_code == 409:
            clear_playback()

        st.error(str(error))

    except (KeyError, TypeError, ValueError):
        clear_playback()
        st.error("Invalid mobility response.")


def render_mobility_overview(overview: dict) -> None:

    window = overview["logical_window"]

    start = date.fromisoformat(window["start"])

    end_exclusive = date.fromisoformat(
        window["end_exclusive"]
    )

    end = end_exclusive - timedelta(days=1)
    days = (end_exclusive - start).days

    st.caption(
        f"Certified historical data · "
        f"{start:%b %d, %Y} – {end:%b %d, %Y} "
        f"· {days} days"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total pickup trips",
        f"{overview['data']['pickup_trip_count']:,}",
    )

    col2.metric(
        "Total dropoff trips",
        f"{overview['data']['dropoff_trip_count']:,}",
    )

    col3.metric(
        "Average daily pickup trips",
        f"{overview['data']['pickup_trip_count'] / days:,.0f}",
    )

    st.divider()

    st.subheader("Explore historical mobility")

    left, right = st.columns(2)

    with left:
        with st.container(border=True):

            st.markdown(
                "#### :material/show_chart: Demand trends"
            )

            st.write(
                "Understand how taxi demand changes "
                "over hours, days and weeks."
            )

            st.button(
                "Explore demand trends",
                key="overview_trends",
                on_click=select_page,
                args=("Demand trends",),
                use_container_width=True,
            )

    with right:
        with st.container(border=True):

            st.markdown(
                "#### :material/map: Geography"
            )

            st.write(
                "Discover demand hotspots and replay "
                "historical mobility patterns."
            )

            st.button(
                "Explore geography",
                key="overview_geography",
                on_click=select_page,
                args=("Geography",),
                use_container_width=True,
            )


def validate_mobility_window(
    response: dict,
    parameters: dict,
) -> None:

    data = response["data"]

    if (
        data["start"] != parameters["start"]
        or data["end_exclusive"]
        != parameters["end_exclusive"]
    ):
        raise ServingError("Inconsistent query window.")


def render_mobility_trends(
    overview: dict,
    parameters: dict,
) -> None:

    col1, col2 = st.columns(2)

    restore_widget_value(
        "mobility_trend_granularity",
        "saved_trend_granularity",
        "daily",
    )

    restore_widget_value(
        "mobility_trend_metric",
        "saved_trend_metric",
        "trip_count",
    )

    granularity = col1.selectbox(
        "Time granularity",
        ["hourly", "daily", "weekly"],
        format_func=str.title,
        key="mobility_trend_granularity",
        on_change=save_widget_value,
        args=(
            "mobility_trend_granularity",
            "saved_trend_granularity",
        ),
    )

    metric = col2.selectbox(
        "Metric",
        list(METRICS),
        format_func=METRICS.get,
        key="mobility_trend_metric",
        on_change=save_widget_value,
        args=(
            "mobility_trend_metric",
            "saved_trend_metric",
        ),
    )

    trends = client.get_pinned(
        "/api/v1/trends",
        overview,
        granularity=granularity,
        **parameters,
    )

    validate_mobility_window(trends, parameters)

    if trends["data"]["granularity"] != granularity:
        raise ServingError("Inconsistent query selection.")

    trend_df = pd.DataFrame(trends["data"]["rows"])

    if trend_df.empty:
        st.info("No trend records for the selected period.")
        return

    trend_df["bucket_start"] = pd.to_datetime(
        trend_df["bucket_start"]
    )

    total_trips = int(trend_df["trip_count"].sum())

    selected_days = (
        date.fromisoformat(parameters["end_exclusive"])
        - date.fromisoformat(parameters["start"])
    ).days

    peak = trend_df.loc[
        trend_df["trip_count"].idxmax()
    ]

    peak_label = {
        "hourly": "Busiest hour",
        "daily": "Busiest day",
        "weekly": "Busiest weekly bucket",
    }[granularity]

    kpi1, kpi2, kpi3 = st.columns(3)

    kpi1.metric(
        "Total pickup trips",
        f"{total_trips:,}",
    )

    kpi2.metric(
        "Average daily pickup trips",
        f"{total_trips / selected_days:,.0f}",
    )

    kpi3.metric(
        peak_label,
        f"{int(peak['trip_count']):,}",
    )

    peak_start = peak["bucket_start"]

    peak_time = (
        peak_start.strftime("%b %d, %Y %H:%M")
        if granularity == "hourly"
        else peak_start.strftime("%b %d, %Y")
    )

    st.caption(
        f"Highest pickup demand among displayed "
        f"{granularity} buckets: {peak_time}."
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
        render_mode="svg",
    )

    figure.update_layout(
        height=390,
        margin=dict(l=20, r=20, t=20, b=20),
    )

    st.plotly_chart(
        figure,
        use_container_width=True,
        config={"displaylogo": False},
    )

    if granularity == "weekly":
        st.caption(
            "Weekly buckets begin on Monday. "
            "Boundary weeks may be partial."
        )

    render_metric_note(metric)


def render_mobility_geography(
    overview: dict,
    parameters: dict,
    start: date,
    end: date,
    end_exclusive: date,
) -> None:

    col1, col2, col3 = st.columns([1, 1.3, 1.4])

    directions = ["pickup", "dropoff"]

    restore_widget_value(
        "mobility_direction_widget",
        "mobility_zone_direction",
        "pickup",
    )

    zone_type = col1.segmented_control(
        "Trip direction",
        directions,
        format_func=str.title,
        key="mobility_direction_widget",
        selection_mode="single",
        on_change=save_widget_value,
        args=(
            "mobility_direction_widget",
            "saved_direction_selection",
        ),
    )

    if zone_type is None:
        clear_playback()
        st.info("Select Pickup or Dropoff.")
        return

    st.session_state["mobility_zone_direction"] = zone_type

    invalidate_playback(
        playback_identity(
            overview,
            start,
            end_exclusive,
            zone_type,
        )
    )

    restore_widget_value(
        "mobility_geo_mode",
        "saved_geo_mode",
        "Period summary",
    )

    mode = col2.segmented_control(
        "Analysis mode",
        ["Period summary", "Historical replay"],
        selection_mode="single",
        key="mobility_geo_mode",
        on_change=save_widget_value,
        args=(
            "mobility_geo_mode",
            "saved_geo_mode",
        ),
    )

    if mode is None:
        clear_playback()
        st.info("Select an analysis mode.")
        return

    if mode == "Period summary":
        restore_widget_value(
            "mobility_geo_metric",
            "saved_geo_metric",
            "trip_count",
        )

        metric = col3.selectbox(
            "Map metric",
            list(METRICS),
            format_func=METRICS.get,
            key="mobility_geo_metric",
            on_change=save_widget_value,
            args=(
                "mobility_geo_metric",
                "saved_geo_metric",
            ),
        )
    else:
        metric = "trip_count"
        col3.caption("Replay metric")
        col3.markdown("**Trips per day**")
        col3.caption(
            "Daily average within each replay period."
        )

    zones = client.get_pinned(
        "/api/v1/zones",
        overview,
        zone_type=zone_type,
        **parameters,
    )

    validate_mobility_window(zones, parameters)

    if zones["data"]["zone_type"] != zone_type:
        raise ServingError("Inconsistent query selection.")

    if mode == "Historical replay":

        identity = playback_identity(
            overview,
            start,
            end_exclusive,
            zone_type,
        )

        request_key = (mode, identity)

        auto_prepare = (
            st.session_state.get("mobility_replay_request")
            != request_key
        )

        st.session_state["mobility_replay_request"] = request_key

        displayed = render_playback(
            client,
            overview,
            zones,
            start,
            end_exclusive,
            zone_type,
            auto_prepare=auto_prepare,
        )

        if displayed:
            with st.expander(
                "Selected-period zone rankings"
            ):
                render_period_ranking(
                    zones["data"]["rows"],
                    metric,
                    METRICS[metric],
                )
            return

        st.caption(
            "Showing the selected-period summary "
            "while replay is unavailable."
        )

    else:
        st.session_state.pop(
            "mobility_replay_request", None
        )

    render_zone_view(
        rows=zones["data"]["rows"],
        metric=metric,
        metric_label=METRICS[metric],
        zone_type=zone_type,
        start=start,
        end=end,
    )

    render_metric_note(metric)


def render_metric_note(metric: str) -> None:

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
        checks.style.map(
            status_color,
            subset=["Status"],
        ).format(
            {"Status": friendly_label}
        ),
        use_container_width=True,
        hide_index=True,
    )

    render_release(summary)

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

        started = pd.to_datetime(
            runs["Started at"],
            utc=True,
            errors="coerce",
            format="mixed",
        )

        finished = pd.to_datetime(
            runs["Finished at"],
            utc=True,
            errors="coerce",
            format="mixed",
        )

        duration = (
            finished - started
        ).dt.total_seconds()

        runs["Duration (s)"] = duration.where(
            duration >= 0
        )

        runs["Started at"] = started.dt.strftime(
            "%b %d, %Y %H:%M:%S UTC"
        ).fillna("Unavailable")

        runs["Finished at"] = finished.dt.strftime(
            "%b %d, %Y %H:%M:%S UTC"
        ).fillna("Unavailable")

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
        f"Historical snapshot · {format_utc(generated_at)}"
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
        format_func=friendly_label,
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
            visible_runs.style.map(
                status_color,
                subset=["Status"],
            ).format({
                "Status": friendly_label,
                "Evidence source": friendly_label,
                "Duration (s)": format_duration,
                "Run reference": short_reference,
            }),
            column_order=[
                "DAG",
                "Status",
                "Duration (s)",
                "Failure stage",
                "Started at",
                "Evidence source",
                "Run reference",
            ],
            column_config={
                "Duration (s)": "Duration",
            },
            use_container_width=True,
            hide_index=True,
        )

        with st.expander("Full execution evidence"):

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
        publications.style.map(
            status_color,
            subset=[
                "Publication",
                "Reconciliation",
            ],
        ).format({
            "Event": friendly_label,
            "Publication": friendly_label,
            "Reconciliation": friendly_label,
            "Evidence source": friendly_label,
            "Gold release": short_reference,
            "Activation ID": short_reference,
        }),
        use_container_width=True,
        hide_index=True,
    )

    with st.expander("Full publication evidence"):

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
            incidents.style.map(
                status_color,
                subset=["Recovery status"],
            ).format({
                "Incident": friendly_label,
                "Recovery status": friendly_label,
                "Evidence source": friendly_label,
            }),
            use_container_width=True,
            hide_index=True,
        )


def render_operations() -> None:

    st.title("Platform Operations Center")

    st.caption(
        "Read-only operational evidence. "
        "Live pipeline monitoring is unavailable."
    )

    render_certified_cache()

    st.divider()

    render_historical_evidence()


st.set_page_config(
    page_title="NYC Mobility Intelligence",
    page_icon=":material/map:",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAVIGATION = {
    "Overview": (
        "Overview",
        ":material/dashboard:",
    ),
    "Demand trends": (
        "Demand trends",
        ":material/show_chart:",
    ),
    "Geography": (
        "Geography",
        ":material/map:",
    ),
    "Platform Operations Center": (
        "Operations Center",
        ":material/monitor_heart:",
    ),
}

if (
    st.session_state.get("platform_navigation")
    not in NAVIGATION
):
    st.session_state["platform_navigation"] = "Overview"

page = st.session_state["platform_navigation"]


def navigation_button(target):

    label, icon = NAVIGATION[target]

    st.button(
        label,
        icon=icon,
        key=f"nav_{target}",
        type=(
            "primary"
            if page == target
            else "tertiary"
        ),
        use_container_width=True,
        on_click=select_page,
        args=(target,),
    )


with st.sidebar:

    st.markdown("### NYC Mobility Intelligence")
    st.caption("Urban Analytics Platform")

    st.divider()

    st.caption("EXPLORE")

    navigation_button("Overview")
    navigation_button("Demand trends")
    navigation_button("Geography")

    st.caption("PLATFORM")

    navigation_button("Platform Operations Center")

    st.divider()

    st.button(
        "Refresh data",
        icon=":material/refresh:",
        on_click=refresh_mobility,
        use_container_width=True,
    )

    st.caption("Historical data · Read-only access")


if page == "Platform Operations Center":
    render_operations()
else:
    render_mobility(page)
