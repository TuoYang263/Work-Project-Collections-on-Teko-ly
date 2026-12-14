"""Build validated, offline NYC taxi zone visualization assets."""

import csv
import hashlib
import json
import math
import sys

from collections import defaultdict, Counter
from pathlib import Path

import shapely

from shapely import union_all
from shapely.geometry import shape, mapping
from shapely.validation import explain_validity


SOURCE_URL = (
    "https://data.cityofnewyork.us/api/v3/views/"
    "8meu-9t5y/query.geojson?accessType=DOWNLOAD"
)

EXPECTED_SOURCE_SHA256 = (
    "93718f4a542f3dbd990e9b56fa431ccb8"
    "e3534632abe400a6eec59a6e382f1d6"
)

EXPECTED_DUPLICATES = {
    56: 2,
    103: 3,
}

EXPECTED_MISSING_IDS = {
    57, 104, 105, 264, 265
}

MAX_ASSET_BYTES = 5 * 1024**2


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def encode_json(payload: dict) -> bytes:
    return json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def load_lookup(path: Path) -> dict:

    lookup = {}

    with path.open(
        encoding="utf-8-sig",
        newline="",
    ) as file:

        for row in csv.DictReader(file):

            zone_id = int(row["LocationID"])

            if zone_id in lookup:
                raise ValueError(
                    f"Duplicate lookup ID: {zone_id}"
                )

            lookup[zone_id] = {
                "zone_id": zone_id,
                "zone_name": row["Zone"].strip(),
                "borough": row["Borough"].strip(),
            }

    if set(lookup) != set(range(1, 266)):
        raise ValueError("Unexpected lookup ID coverage")

    return lookup


def validate_geometry(geometry, zone_id: int) -> None:

    if geometry.is_empty:
        raise ValueError(f"Empty geometry: {zone_id}")

    if geometry.geom_type not in {
        "Polygon", "MultiPolygon"
    }:
        raise ValueError(
            f"Unsupported geometry type: {zone_id}"
        )

    if not geometry.is_valid:
        raise ValueError(
            f"Invalid geometry {zone_id}: "
            f"{explain_validity(geometry)}"
        )

    min_x, min_y, max_x, max_y = geometry.bounds

    if not all(math.isfinite(v) for v in geometry.bounds):
        raise ValueError(
            f"Non-finite coordinate: {zone_id}"
        )

    if not (
        -75 <= min_x <= max_x <= -73
        and 40 <= min_y <= max_y <= 42
    ):
        raise ValueError(
            f"Unexpected geographic bounds: {zone_id}"
        )


def normalize_features(
    source: dict,
    lookup: dict,
) -> tuple[list, dict]:

    if source.get("type") != "FeatureCollection":
        raise ValueError("Invalid GeoJSON collection")

    grouped = defaultdict(list)

    for feature in source["features"]:

        properties = feature["properties"]
        zone_id = int(properties["locationid"])

        if zone_id not in lookup:
            raise ValueError(
                f"Unknown geometry ID: {zone_id}"
            )

        metadata = lookup[zone_id]

        if (
            properties["zone"].strip()
            != metadata["zone_name"]
            or properties["borough"].strip()
            != metadata["borough"]
        ):
            raise ValueError(
                f"Metadata mismatch: {zone_id}"
            )

        geometry = shape(feature["geometry"])

        validate_geometry(geometry, zone_id)

        grouped[zone_id].append(geometry)

    duplicates = {
        zone_id: len(geometries)
        for zone_id, geometries in grouped.items()
        if len(geometries) > 1
    }

    missing_ids = set(lookup) - set(grouped)

    if duplicates != EXPECTED_DUPLICATES:
        raise ValueError(
            f"Unexpected duplicate pattern: {duplicates}"
        )

    if missing_ids != EXPECTED_MISSING_IDS:
        raise ValueError(
            f"Unexpected missing IDs: {missing_ids}"
        )

    normalized = []

    for zone_id in sorted(grouped):

        geometries = grouped[zone_id]

        if len(geometries) == 1:
            geometry = geometries[0]

        else:
            geometry = union_all(geometries)

            original_area = sum(
                part.area for part in geometries
            )

            if not math.isclose(
                geometry.area,
                original_area,
                rel_tol=1e-8,
                abs_tol=1e-14,
            ):
                raise ValueError(
                    f"Unexpected area difference: {zone_id}"
                )

        validate_geometry(geometry, zone_id)

        normalized.append({
            "type": "Feature",
            "id": zone_id,
            "properties": lookup[zone_id],
            "geometry": mapping(geometry),
        })

    report = {
        "source_features": len(source["features"]),
        "normalized_features": len(normalized),
        "lookup_zones": len(lookup),
        "merged_duplicate_ids": duplicates,
        "unmapped_zone_ids": sorted(missing_ids),
    }

    return normalized, report


def build_assets(
    source_path: Path,
    lookup_path: Path,
    output_dir: Path,
) -> None:

    source_bytes = source_path.read_bytes()
    source_digest = sha256(source_bytes)

    if source_digest != EXPECTED_SOURCE_SHA256:
        raise ValueError("Unexpected source SHA256")

    source = json.loads(source_bytes)
    lookup = load_lookup(lookup_path)

    features, report = normalize_features(
        source,
        lookup,
    )

    geojson = {
        "type": "FeatureCollection",
        "features": features,
    }

    geojson_bytes = encode_json(geojson)

    if len(geojson_bytes) > MAX_ASSET_BYTES:
        raise ValueError(
            "Geometry exceeds visualization asset budget"
        )

    mapped_ids = {
        feature["id"] for feature in features
    }

    metadata = {
        "schema_version": 1,
        "asset_version": "2026-12-14-v1",
        "source": "NYC Open Data / TLC",
        "source_url": SOURCE_URL,
        "source_sha256": source_digest,
        "lookup_sha256": sha256(
            lookup_path.read_bytes()
        ),
        "geometry_sha256": sha256(geojson_bytes),
        "geometry_size_bytes": len(geojson_bytes),
        "shapely_version": shapely.__version__,
        "audit": report,
        "zones": [
            {
                **lookup[zone_id],
                "has_geometry": zone_id in mapped_ids,
            }
            for zone_id in sorted(lookup)
        ],
    }

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    (
        output_dir / "taxi_zones.geojson"
    ).write_bytes(geojson_bytes)

    (
        output_dir / "taxi_zones_metadata.json"
    ).write_bytes(encode_json(metadata))

    print(json.dumps(report, indent=2))

    print("Geometry SHA256:", sha256(geojson_bytes))

    print(
        "Geometry size (MiB):",
        round(len(geojson_bytes) / 1024**2, 2),
    )

    print("Geometry types:", Counter(
        f["geometry"]["type"]
        for f in features
    ))

    print("Geo asset build: PASSED")


if __name__ == "__main__":

    build_assets(
        source_path=Path(sys.argv[1]),
        lookup_path=Path(sys.argv[2]),
        output_dir=Path(sys.argv[3]),
    )
