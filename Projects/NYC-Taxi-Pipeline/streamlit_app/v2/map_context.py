"""Static geographic context for NYC mobility maps."""

import hashlib
import json
import math

from functools import lru_cache

import plotly.graph_objects as go

from geo_data import ASSET_DIR, GeoAssets, GeoDataError


MAX_OUTLINE_BYTES = 128 * 1024

# Approximate cartographic label positions.
# Coordinates are longitude, latitude.
BOROUGH_LABELS = {
    "Manhattan": (-73.973, 40.782),
    "Brooklyn": (-73.950, 40.650),
    "Queens": (-73.810, 40.735),
    "Bronx": (-73.865, 40.855),
    "Staten Island": (-74.150, 40.580),
}

AIRPORT_LABELS = {
    132: ("JFK", -73.7781, 40.6413),
    138: ("LaGuardia", -73.8740, 40.7769),
    1: ("Newark", -74.1745, 40.6895),
}


@lru_cache(maxsize=1)
def load_borough_lines(
    asset_version: str,
) -> tuple:
    """Load bounded, version-matched display outlines."""

    try:
        raw = (
            ASSET_DIR / "borough_outlines.json"
        ).read_bytes()

        if len(raw) > MAX_OUTLINE_BYTES:
            raise GeoDataError(
                "Borough outline asset exceeds budget"
            )

        data = json.loads(raw)

        source_hash = hashlib.sha256(
            (ASSET_DIR / "taxi_zones.geojson")
            .read_bytes()
        ).hexdigest()

        if (
            data["schema_version"] != 1
            or data["source_asset_version"]
            != asset_version
            or data["source_geometry_sha256"]
            != source_hash
        ):
            raise GeoDataError(
                "Borough outline source mismatch"
            )

        seen = set()
        longitudes = []
        latitudes = []

        for record in data["boroughs"]:

            borough = record["borough"]

            if (
                borough not in BOROUGH_LABELS
                or borough in seen
            ):
                raise GeoDataError(
                    "Invalid borough outline"
                )

            seen.add(borough)

            if not record["lines"]:
                raise GeoDataError(
                    "Missing borough outline lines"
                )

            for line in record["lines"]:

                if (
                    len(line) < 4
                    or line[0] != line[-1]
                ):
                    raise GeoDataError(
                        "Invalid outline ring"
                    )

                for lon, lat in line:

                    if (
                        not math.isfinite(lon)
                        or not math.isfinite(lat)
                        or not -75 <= lon <= -73
                        or not 40 <= lat <= 42
                    ):
                        raise GeoDataError(
                            "Invalid outline coordinate"
                        )

                    longitudes.append(lon)
                    latitudes.append(lat)

                # Separate independent outline rings.
                longitudes.append(None)
                latitudes.append(None)

        if seen != set(BOROUGH_LABELS):
            raise GeoDataError(
                "Incomplete borough coverage"
            )

        return tuple(longitudes), tuple(latitudes)

    except GeoDataError:
        raise

    except (
        OSError, ValueError, TypeError, KeyError
    ) as error:

        raise GeoDataError(
            "Unable to load borough outlines"
        ) from error


def add_map_context(
    figure: go.Figure,
    assets: GeoAssets,
) -> None:
    """Append static context without changing demand indices."""

    lon, lat = load_borough_lines(
        assets.version
    )

    figure.add_trace(
        go.Scattergeo(
            name="Taxi-zone-derived borough outlines",
            lon=lon,
            lat=lat,
            mode="lines",
            line={
                "color": "#A9C6CC",
                "width": 1.3,
            },
            hoverinfo="skip",
            showlegend=False,
            connectgaps=False,
        )
    )

    figure.add_trace(
        go.Scattergeo(
            name="Borough labels",
            lon=[
                point[0]
                for point in BOROUGH_LABELS.values()
            ],
            lat=[
                point[1]
                for point in BOROUGH_LABELS.values()
            ],
            text=list(BOROUGH_LABELS),
            mode="text",
            textfont={
                "size": 12,
                "color": "#F1F5F9",
            },
            hoverinfo="skip",
            showlegend=False,
        )
    )

    airports = [
        label
        for zone_id, label in AIRPORT_LABELS.items()
        if assets.zones.get(
            zone_id, {}
        ).get("has_geometry")
    ]

    figure.add_trace(
        go.Scattergeo(
            name="Airports",
            lon=[item[1] for item in airports],
            lat=[item[2] for item in airports],
            text=[item[0] for item in airports],
            mode="markers+text",
            textposition=[
                "middle right"
                if item[0] == "JFK"
                else "bottom center"
                for item in airports
            ],
            textfont={
                "size": 13,
                "color": "#FFB547",
                "weight": 700,
            },
            marker={
                "size": 10,
                "symbol": "diamond",
                "color": "#FFB547",
                "line": {
                    "color": "#101720",
                    "width": 2,
                },
            },
            hoverinfo="skip",
            showlegend=False,
        )
    )
