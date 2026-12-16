"""Browser-side historical mobility playback figures."""

import plotly.graph_objects as go

from geo_data import GeoAssets, GeoDataError
from playback_data import PlaybackDataset, PlaybackFrame
from zone_view import MAP_COLORS
from map_context import add_map_context


FRAME_DURATION_MS = 900
MAX_FIGURE_BYTES = 5 * 1024**2
NO_RECORD_COLOR = "#18212E"
BOUNDARY_COLOR = "#64788A"


def build_frame_values(
    frame: PlaybackFrame,
    zone_ids: tuple[int, ...],
    assets: GeoAssets,
) -> tuple[list, list]:
    """Align frame values with stable mapped zone IDs."""

    counts = {
        zone.zone_id: zone.trip_count
        for zone in frame.zones
    }

    values = []
    customdata = []

    for zone_id in zone_ids:

        metadata = assets.zones[zone_id]
        trip_count = counts.get(zone_id)

        trips_per_day = (
            trip_count / frame.interval.days
            if trip_count is not None
            else None
        )

        values.append(trips_per_day)

        customdata.append([
            metadata["zone_name"],
            metadata["borough"],
            frame.interval.label,
            trip_count,
            frame.interval.days,
        ])

    return values, customdata


def build_frame_title(
    frame: PlaybackFrame,
    zone_type: str,
    zone_ids: tuple[int, ...],
) -> str:
    """Describe the current frame and geographic coverage."""

    mapped_ids = set(zone_ids)

    unmapped_trips = sum(
        zone.trip_count
        for zone in frame.zones
        if zone.zone_id not in mapped_ids
    )

    coverage = (
        100.0 * (frame.total_trips - unmapped_trips)
        / frame.total_trips
        if frame.total_trips
        else None
    )

    coverage_label = (
        f"{coverage:.2f}%"
        if coverage is not None
        else "N/A"
    )

    return (
        f"{zone_type.title()} demand | "
        f"{frame.interval.label}"
        "<br><sup>"
        f"{frame.total_trips:,} trips | "
        f"{frame.total_trips / frame.interval.days:,.0f} "
        "trips/day | "
        f"{frame.interval.days} days | "
        f"{unmapped_trips:,} unmapped trips | "
        f"Mapped: {coverage_label}"
        "</sup>"
    )


def compact_render_geometry(value, precision=6):
    """Round display coordinates to six decimals (about 0.11 m)."""
    if isinstance(value, float):
        return round(value, precision)
    if isinstance(value, list):
        return [compact_render_geometry(item, precision) for item in value]
    if isinstance(value, dict):
        return {key: compact_render_geometry(item, precision) for key, item in value.items()}
    return value


def build_boundary_layer(assets: GeoAssets, geometry: dict) -> go.Choropleth:
    """Keep every mapped taxi zone visible, independent of demand."""
    mapped_ids = sorted(
        zone_id for zone_id, metadata in assets.zones.items()
        if metadata["has_geometry"]
    )
    if not mapped_ids:
        raise GeoDataError("No valid geographic boundaries.")

    return go.Choropleth(
        name="Taxi zone boundaries",
        geojson=geometry,
        featureidkey="id",
        locations=mapped_ids,
        z=[0] * len(mapped_ids),
        zmin=0,
        zmax=1,
        zauto=False,
        colorscale=[[0, NO_RECORD_COLOR], [1, NO_RECORD_COLOR]],
        showscale=False,
        showlegend=False,
        marker={"opacity": 1.0, "line": {"color": BOUNDARY_COLOR, "width": 0.5}},
        customdata=[
            [assets.zones[zone_id]["zone_name"], assets.zones[zone_id]["borough"]]
            for zone_id in mapped_ids
        ],
        hovertemplate=(
            "<b>%{customdata[0]}</b><br>"
            "Borough: %{customdata[1]}<br>"
            "Zone ID: %{location}<br>"
            "No displayed demand record<extra></extra>"
        ),
    )


def build_playback_figure(
    dataset: PlaybackDataset,
    assets: GeoAssets,
) -> go.Figure:
    """Build a bounded animation over a permanent geographic layer."""

    if not dataset.frames:
        raise GeoDataError("No playback frames available.")

    zone_ids = tuple(
        zone_id
        for zone_id in dataset.zone_ids
        if zone_id in assets.zones
        and assets.zones[zone_id]["has_geometry"]
    )

    if not zone_ids:
        raise GeoDataError("No mapped playback zones.")

    frame_payloads = [
        build_frame_values(
            frame,
            zone_ids,
            assets,
        )
        for frame in dataset.frames
    ]

    zmax = max(
        (
            value
            for values, _ in frame_payloads
            for value in values
            if value is not None
        ),
        default=0.0,
    )

    # Avoid a degenerate color domain for all-zero data.
    zmax = max(1.0, zmax)

    first_values, first_customdata = frame_payloads[0]

    geometry = compact_render_geometry(assets.geojson)
    # Zone 252 loses polygon validity at six decimals in the current asset.
    # Preserve its original coordinates; never mutate the certified asset.
    for index, feature in enumerate(assets.geojson["features"]):
        if feature["id"] == 252:
            geometry["features"][index] = feature

    figure = go.Figure(
        data=[
            build_boundary_layer(assets, geometry),
            go.Choropleth(
                name="Historical demand",
                geojson=geometry,
                featureidkey="id",
                locations=list(zone_ids),

                z=first_values,
                customdata=first_customdata,

                zmin=0,
                zmax=zmax,
                zauto=False,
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
                        "text": "Trips/day",
                    },
                    "thickness": 14,
                    "len": 0.68,
                    "x": 0.82,
                    "xanchor": "left",
                    "y": 0.5,
                    "yanchor": "middle",
                },

                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    "Borough: %{customdata[1]}<br>"
                    "Zone ID: %{location}<br>"
                    "Period: %{customdata[2]}<br>"
                    "Trips: %{customdata[3]:,}<br>"
                    "Days: %{customdata[4]}<br>"
                    "Trips/day: %{z:,.1f}"
                    "<extra></extra>"
                ),
            )
        ]
    )

    add_map_context(figure, assets)

    frames = []
    slider_steps = []

    for index, frame in enumerate(dataset.frames):

        values, customdata = frame_payloads[index]

        frame_name = f"frame-{index:02d}"

        frames.append(
            go.Frame(
                name=frame_name,

                # Keep the boundary layer unchanged.
                traces=[1],

                data=[
                    go.Choropleth(
                        z=values,
                        customdata=customdata,
                    )
                ],

                layout=go.Layout(
                    title={
                        "text": build_frame_title(
                            frame,
                            dataset.zone_type,
                            zone_ids,
                        ),
                    },
                ),
            )
        )

        slider_steps.append({
            "label": frame.interval.start.strftime("%m/%d"),
            "method": "animate",
            "args": [
                [frame_name],
                {
                    "mode": "immediate",
                    "frame": {
                        "duration": 0,
                        "redraw": True,
                    },
                    "transition": {
                        "duration": 0,
                    },
                },
            ],
        })

    figure.frames = frames

    figure.update_layout(
        title={
            "text": build_frame_title(
                dataset.frames[0],
                dataset.zone_type,
                zone_ids,
            ),
            "x": 0.02,
            "font": {"size": 17},
        },

        geo={
            "projection": {"type": "mercator"},
            "domain": {"x": [0.0, 0.94], "y": [0.0, 1.0]},
            "fitbounds": False,
            "center": {
                "lat": 40.705,
                "lon": -73.975,
            },
            "lataxis": {
                "range": [40.48, 40.94],
            },
            "lonaxis": {
                "range": [-74.27, -73.68],
            },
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
        font={"color": "#D7E4EA"},

        height=650,
        autosize=True,
        hovermode="closest",
        dragmode="pan",

        margin={
            "l": 12,
            "r": 24,
            "t": 65,
            "b": 85,
        },

        updatemenus=[
            {
                "type": "buttons",
                "direction": "left",
                "showactive": False,

                "x": 0.02,
                "y": -0.065,
                "xanchor": "left",
                "yanchor": "top",

                "bgcolor": "#263B4A",
                "font": {"color": "#D7E4EA"},

                "buttons": [
                    {
                        "label": "Play",
                        "method": "animate",
                        "args": [
                            None,
                            {
                                "mode": "immediate",
                                "fromcurrent": True,
                                "frame": {
                                    "duration": FRAME_DURATION_MS,
                                    "redraw": True,
                                },
                                "transition": {
                                    "duration": 0,
                                },
                            },
                        ],
                    },
                    {
                        "label": "Pause",
                        "method": "animate",
                        "args": [
                            [None],
                            {
                                "mode": "immediate",
                                "frame": {
                                    "duration": 0,
                                    "redraw": False,
                                },
                                "transition": {
                                    "duration": 0,
                                },
                            },
                        ],
                    },
                ],
            }
        ],

        sliders=[
            {
                "active": 0,
                "steps": slider_steps,

                "x": 0.17,
                "y": -0.035,
                "len": 0.79,

                "currentvalue": {
                    "prefix": "Interval starting: ",
                    "visible": True,
                },

                "font": {"color": "#D7E4EA"},
                "bgcolor": "#263B4A",
                "activebgcolor": "#41BDAA",
                "bordercolor": "#64788A",
                "tickcolor": "#94A3B8",
            }
        ],
    )

    return figure


def playback_figure_size(
    figure: go.Figure,
) -> int:
    """Measure serialized figure size in UTF-8 bytes."""

    return len(
        figure.to_json().encode("utf-8")
    )
