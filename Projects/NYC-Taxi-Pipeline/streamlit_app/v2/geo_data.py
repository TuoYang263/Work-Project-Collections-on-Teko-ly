"""Read-only validation and enrichment of NYC taxi zone assets."""

import hashlib
import json

from dataclasses import dataclass
from pathlib import Path


ASSET_DIR = Path(__file__).resolve().parent / "assets"
MAX_GEOMETRY_BYTES = 5 * 1024**2


class GeoDataError(ValueError):
    """Invalid or inconsistent spatial data."""


@dataclass(frozen=True)
class GeoAssets:

    geojson: dict
    zones: dict[int, dict]
    version: str
    source: str


def validate_zone_id(value) -> int:

    if type(value) is not int or value <= 0:
        raise GeoDataError("Invalid zone ID")

    return value


def load_geo_assets(
    asset_dir: Path = ASSET_DIR,
) -> GeoAssets:

    try:

        raw = (
            asset_dir / "taxi_zones.geojson"
        ).read_bytes()

        meta = json.loads(
            (asset_dir / "taxi_zones_metadata.json")
            .read_bytes()
        )

        if (
            meta["schema_version"] != 1
            or len(raw) > MAX_GEOMETRY_BYTES
            or len(raw) != meta["geometry_size_bytes"]
            or hashlib.sha256(raw).hexdigest()
            != meta["geometry_sha256"]
        ):
            raise GeoDataError(
                "Geometry integrity check failed"
            )

        geojson = json.loads(raw)

        if geojson["type"] != "FeatureCollection":
            raise GeoDataError(
                "Invalid geometry collection"
            )

        if not isinstance(meta["zones"], list):
            raise GeoDataError("Invalid zone metadata")

        zones = {}

        for record in meta["zones"]:

            zone_id = validate_zone_id(
                record["zone_id"]
            )

            if zone_id in zones:
                raise GeoDataError(
                    "Duplicate metadata zone"
                )

            if (
                not isinstance(record["zone_name"], str)
                or not record["zone_name"].strip()
                or not isinstance(record["borough"], str)
                or not record["borough"].strip()
                or type(record["has_geometry"]) is not bool
            ):
                raise GeoDataError(
                    "Invalid zone metadata"
                )

            zones[zone_id] = record

        mapped = set()

        if not isinstance(geojson["features"], list):
            raise GeoDataError(
                "Invalid geometry features"
            )

        for feature in geojson["features"]:

            zone_id = validate_zone_id(feature["id"])

            if zone_id in mapped or zone_id not in zones:
                raise GeoDataError(
                    "Duplicate or unknown geometry zone"
                )

            props = feature["properties"]
            record = zones[zone_id]

            if (
                feature["type"] != "Feature"
                or validate_zone_id(props["zone_id"])
                != zone_id
                or props["zone_name"]
                != record["zone_name"]
                or props["borough"]
                != record["borough"]
                or feature["geometry"]["type"]
                not in {"Polygon", "MultiPolygon"}
                or not feature["geometry"]["coordinates"]
            ):
                raise GeoDataError(
                    "Geometry metadata mismatch"
                )

            mapped.add(zone_id)

        declared = {
            zone_id
            for zone_id, record in zones.items()
            if record["has_geometry"]
        }

        audit = meta["audit"]

        if (
            mapped != declared
            or len(mapped) != audit["normalized_features"]
            or len(zones) != audit["lookup_zones"]
            or sorted(set(zones) - mapped)
            != audit["unmapped_zone_ids"]
        ):
            raise GeoDataError(
                "Geometry coverage mismatch"
            )

        return GeoAssets(
            geojson=geojson,
            zones=zones,
            version=meta["asset_version"],
            source=meta["source"],
        )

    except GeoDataError:
        raise

    except (
        OSError, KeyError, TypeError, ValueError
    ) as error:

        raise GeoDataError(
            "Unable to load valid geo assets"
        ) from error


def enrich_zone_rows(
    rows: list,
    assets: GeoAssets,
) -> list:

    if not isinstance(rows, list):
        raise GeoDataError("Invalid zone rows")

    enriched = []
    seen = set()

    for row in rows:

        try:
            zone_id = validate_zone_id(
                row["zone_id"]
            )

            trips = row["trip_count"]

        except (KeyError, TypeError) as error:

            raise GeoDataError(
                "Invalid zone row"
            ) from error

        if (
            zone_id in seen
            or type(trips) is not int
            or trips < 0
        ):
            raise GeoDataError(
                "Duplicate zone or invalid trip count"
            )

        seen.add(zone_id)

        metadata = assets.zones.get(zone_id)

        enriched.append({
            **row,

            "zone_name": (
                metadata["zone_name"]
                if metadata
                else "Unrecognized zone"
            ),

            "borough": (
                metadata["borough"]
                if metadata
                else "Unknown"
            ),

            "has_geometry": (
                metadata["has_geometry"]
                if metadata
                else False
            ),
        })

    return enriched


def summarize_coverage(rows: list) -> dict:

    total = sum(
        row["trip_count"]
        for row in rows
    )

    mapped = sum(
        row["trip_count"]
        for row in rows
        if row["has_geometry"]
    )

    return {
        "total_trips": total,
        "mapped_trips": mapped,
        "unmapped_trips": total - mapped,
        "mapped_percentage": (
            100 * mapped / total
            if total
            else None
        ),
    }