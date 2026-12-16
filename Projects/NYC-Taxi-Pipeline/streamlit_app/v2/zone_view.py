"""Historical taxi zone maps and spatial analytics."""

import math
from urllib.parse import quote

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from geo_data import (
    GeoAssets,
    GeoDataError,
    load_geo_assets,
    enrich_zone_rows,
    summarize_coverage,
)


from map_context import add_map_context


MAP_COLORS = [
    [0.00, "#263B4A"],
    [0.25, "#285D65"],
    [0.50, "#228C87"],
    [0.75, "#41BDAA"],
    [1.00, "#94F0DB"],
]


# Plotly's SVG geo renderer requests a base TopoJSON even for custom
# GeoJSON traces in the pinned JS version. All base layers are disabled.
# Supply an empty topology locally rather than contacting a public CDN.
# Plotly appends the topology filename after the fragment delimiter.
OFFLINE_TOPOJSON_URL = (
    "data:application/json,"
    + quote('{"type":"Topology","objects":{},"arcs":[]}', safe="")
    + "#"
)


@st.cache_data(
    show_spinner=False,
    max_entries=1,
)
def load_cached_geo_assets() -> GeoAssets:

    return load_geo_assets()


def eligible_metric_rows(
    rows: list,
    metric: str,
) -> list:

    eligible = []

    for row in rows:

        if metric not in row:
            raise GeoDataError(
                "Missing spatial metric"
            )

        value = row[metric]

        if (
            row["has_geometry"]
            and type(value) in (int, float)
            and math.isfinite(value)
        ):

            eligible.append(row)

    return eligible


def build_zone_map(
    rows: list,
    assets: GeoAssets,
    metric: str,
    metric_label: str,
) -> go.Figure:

    if not rows:

        raise GeoDataError(
            "No mapped metric values"
        )

    values = [
        row[metric]
        for row in rows
    ]

    zmin = min(0, min(values))
    zmax = max(0, max(values))

    if zmin == zmax:
        zmax = zmin + 1

    number_format = (
        ",.2f"
        if metric.startswith("estimated_")
        else ",.0f"
    )

    figure = go.Figure(
        go.Choropleth(
            geojson=assets.geojson,
            featureidkey="id",

            locations=[
                row["zone_id"]
                for row in rows
            ],

            z=values,
            zmin=zmin,
            zmax=zmax,

            customdata=[
                [
                    row["zone_name"],
                    row["borough"],
                    row["trip_count"],
                ]
                for row in rows
            ],

            colorscale=MAP_COLORS,

            marker={
                "opacity": 1.0,
                "line": {
                    "color": "#64788A",
                    "width": 0.5,
                },
            },

            colorbar={
                "title": {
                    "text": metric_label,
                },
                "thickness": 14,
                "len": 0.7,
            },

            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "Borough: %{customdata[1]}<br>"
                "Zone ID: %{location}<br>"
                "Trips: %{customdata[2]:,}"
                + (
                    "<br>" + metric_label + ": %{z:" + number_format + "}"
                    if metric != "trip_count"
                    else ""
                )
                + "<extra></extra>"
            ),
        )
    )

    figure.update_layout(
        geo={
            "projection": {"type": "mercator"},
            "fitbounds": "geojson",
            "visible": False,
            "showland": False,
            "showocean": False,
            "showlakes": False,
            "showrivers": False,
            "showcoastlines": False,
            "showcountries": False,
            "showsubunits": False,
            "showframe": False,
            "bgcolor": "#111827",
        },

        paper_bgcolor="#111827",

        font={
            "color": "#D7E4EA",
        },

        height=540,
        autosize=True,
        hovermode="closest",
        dragmode="pan",

        margin={
            "l": 12,
            "r": 12,
            "t": 12,
            "b": 12,
        },
    )

    add_map_context(figure, assets)

    return figure


def rank_zone_rows(
    rows: list,
    metric: str,
    limit: int = 15,
) -> list:

    return sorted(
        rows,
        key=lambda row: (
            -row[metric],
            row["zone_id"],
        ),
    )[:limit]


def render_zone_ranking(
    rows: list,
    metric: str,
    metric_label: str,
) -> None:

    ranked = pd.DataFrame(
        rank_zone_rows(rows, metric)
    )

    if ranked.empty:
        st.info("No ranked zones available.")
        return

    ranked = ranked.iloc[::-1].copy()

    ranked["zone_label"] = ranked["zone_name"]

    duplicate_names = ranked["zone_name"].duplicated(
        keep=False
    )

    ranked.loc[duplicate_names, "zone_label"] = (
        ranked.loc[duplicate_names, "zone_name"]
        + " ("
        + ranked.loc[
            duplicate_names, "zone_id"
        ].astype(str)
        + ")"
    )

    figure = px.bar(
        ranked,

        x=metric,
        y="zone_label",

        orientation="h",

        hover_data=[
            "borough",
            "zone_id",
            "trip_count",
        ],

        labels={
            "zone_label": "Taxi zone",
            metric: metric_label,
            "borough": "Borough",
            "trip_count": "Trips",
        },
    )

    figure.update_traces(
        marker_color="#148779",
    )

    figure.update_layout(
        height=500,
        margin={
            "l": 20,
            "r": 20,
            "t": 20,
            "b": 20,
        },
    )

    figure.update_yaxes(
        automargin=True
    )

    st.plotly_chart(
        figure,
        use_container_width=True,
        config={"displaylogo": False},
    )


def render_zone_view(
    rows: list,
    metric: str,
    metric_label: str,
    zone_type: str,
    start,
    end,
) -> None:

    st.subheader(
        f"{zone_type.title()} zone summary"
    )

    st.caption(
        f"{start} to {end} inclusive | "
        f"Historical {zone_type} data | "
        f"{metric_label}"
    )

    if not rows:

        st.info(
            "No zone records for the selected period."
        )

        return

    try:

        assets = load_cached_geo_assets()

        enriched = enrich_zone_rows(
            rows,
            assets,
        )

        coverage = summarize_coverage(
            enriched
        )

        eligible = eligible_metric_rows(
            enriched,
            metric,
        )

    except GeoDataError:

        st.warning(
            "Zone map data is unavailable. "
            "Original aggregate data remains available."
        )

        st.dataframe(
            pd.DataFrame(rows),
            use_container_width=True,
            hide_index=True,
        )

        return

    col1, col2, col3 = st.columns(3)

    col1.metric(
        f"Total {zone_type} trips",
        f"{coverage['total_trips']:,}",
    )

    percentage = coverage["mapped_percentage"]

    col2.metric(
        "Mapped trips (%)",
        (
            f"{percentage:.2f}%"
            if percentage is not None
            else "N/A"
        ),
    )

    col3.metric(
        "Unmapped trips",
        f"{coverage['unmapped_trips']:,}",
    )

    st.caption(
        "Geographic coverage measures trips with "
        "a matching zone boundary, not the availability "
        "of every selected metric."
    )

    if eligible:

        map_column, ranking_column = st.columns([3, 2])

        try:

            figure = build_zone_map(
                eligible,
                assets,
                metric,
                metric_label,
            )

            with map_column:
                st.plotly_chart(
                    figure,
                    use_container_width=True,
                    theme=None,
                    config={
                        "displaylogo": False,
                        "responsive": True,
                        "scrollZoom": True,
                        "topojsonURL": OFFLINE_TOPOJSON_URL,
                    },
                )

        except Exception:

            st.warning(
                "The map could not be displayed. "
                "Ranking and aggregate data remain available."
            )

        st.caption(
            "Uncolored areas have no displayed metric. "
            "They must not be interpreted as measured zero."
        )

        st.caption(
            "Borough outlines are approximate "
            "and derived from taxi zones. "
            f"Zone boundaries: {assets.source} | "
            f"Asset version: {assets.version}"
        )

        with ranking_column:

            st.subheader("Top 15 mapped taxi zones")

            render_zone_ranking(
                eligible,
                metric,
                metric_label,
            )

    else:

        st.info(
            "No mapped values are available "
            "for the selected metric."
        )

    unmapped = [
        row
        for row in enriched
        if not row["has_geometry"]
    ]

    if unmapped:

        with st.expander(
            f"Unmapped zones ({len(unmapped)})"
        ):

            st.caption(
                "These records are included in totals "
                "but have no matching map boundary."
            )

            st.dataframe(
                pd.DataFrame(unmapped),
                use_container_width=True,
                hide_index=True,
            )

    with st.expander(
        "Detailed zone data"
    ):

        st.dataframe(
            pd.DataFrame(enriched),
            use_container_width=True,
            hide_index=True,
        )



def render_period_ranking(
    rows: list,
    metric: str,
    metric_label: str,
) -> None:
    """Render a ranking for the entire selected period."""

    try:
        assets = load_cached_geo_assets()
        enriched = enrich_zone_rows(rows, assets)
        eligible = eligible_metric_rows(enriched, metric)

        render_zone_ranking(
            eligible,
            metric,
            metric_label,
        )

    except GeoDataError:
        st.warning(
            "Selected-period ranking is unavailable."
        )
