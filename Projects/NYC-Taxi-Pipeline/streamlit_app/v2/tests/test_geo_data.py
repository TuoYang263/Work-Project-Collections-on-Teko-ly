import copy
import hashlib
import json
import tempfile
import unittest

from pathlib import Path

from geo_data import (
    GeoDataError,
    enrich_zone_rows,
    load_geo_assets,
    summarize_coverage,
)


class GeoDataTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.assets = load_geo_assets()

        cls.asset_dir = (
            Path(__file__).resolve().parent.parent
            / "assets"
        )

    def test_real_asset_contract(self):

        self.assertEqual(
            len(self.assets.zones), 265
        )

        self.assertEqual(
            len(self.assets.geojson["features"]), 260
        )

        self.assertEqual(
            {
                z for z, m in self.assets.zones.items()
                if not m["has_geometry"]
            },
            {57, 104, 105, 264, 265},
        )

    def test_enrichment_preserves_metrics(self):

        rows = [{
            "zone_id": 56,
            "trip_count": 603,
            "estimated_avg_fare": 12.5,
        }]

        original = copy.deepcopy(rows)

        result = enrich_zone_rows(
            rows, self.assets
        )

        self.assertEqual(rows, original)

        self.assertEqual(
            result[0]["zone_name"], "Corona"
        )

        self.assertTrue(
            result[0]["has_geometry"]
        )

        self.assertEqual(
            result[0]["estimated_avg_fare"], 12.5
        )

    def test_unmapped_and_unknown_ids_preserved(self):

        rows = [
            {"zone_id": 56, "trip_count": 603},
            {"zone_id": 57, "trip_count": 15},
            {"zone_id": 264, "trip_count": 97227},
            {"zone_id": 999, "trip_count": 2},
        ]

        result = enrich_zone_rows(
            rows, self.assets
        )

        self.assertEqual(len(result), 4)

        coverage = summarize_coverage(result)

        self.assertEqual(
            coverage["total_trips"], 97847
        )

        self.assertEqual(
            coverage["mapped_trips"], 603
        )

        self.assertEqual(
            coverage["unmapped_trips"], 97244
        )

    def test_duplicate_rows_rejected(self):

        row = {
            "zone_id": 56,
            "trip_count": 1,
        }

        with self.assertRaises(GeoDataError):

            enrich_zone_rows(
                [row, row], self.assets
            )

    def test_invalid_key_or_trip_count(self):

        for row in [
            {"zone_id": "56", "trip_count": 1},
            {"zone_id": True, "trip_count": 1},
            {"zone_id": 0, "trip_count": 1},
            {"zone_id": 56, "trip_count": -1},
            {"zone_id": 56},
        ]:

            with (
                self.subTest(row=row),
                self.assertRaises(GeoDataError),
            ):

                enrich_zone_rows(
                    [row], self.assets
                )

    def test_empty_rows(self):

        rows = enrich_zone_rows(
            [], self.assets
        )

        self.assertEqual(rows, [])

        self.assertIsNone(
            summarize_coverage(rows)["mapped_percentage"]
        )

    def test_corrupted_geometry_rejected(self):

        with tempfile.TemporaryDirectory() as tmp:

            directory = Path(tmp)

            (
                directory / "taxi_zones.geojson"
            ).write_bytes(
                (
                    self.asset_dir / "taxi_zones.geojson"
                ).read_bytes() + b" "
            )

            (
                directory / "taxi_zones_metadata.json"
            ).write_bytes(
                (
                    self.asset_dir
                    / "taxi_zones_metadata.json"
                ).read_bytes()
            )

            with self.assertRaises(GeoDataError):

                load_geo_assets(directory)

    def test_duplicate_geometry_rejected_even_with_matching_hash(self):

        with tempfile.TemporaryDirectory() as tmp:

            directory = Path(tmp)

            geo = copy.deepcopy(
                self.assets.geojson
            )

            geo["features"].append(
                geo["features"][0]
            )

            raw = json.dumps(
                geo,
                separators=(",", ":"),
            ).encode()

            meta = json.loads(
                (
                    self.asset_dir
                    / "taxi_zones_metadata.json"
                ).read_bytes()
            )

            meta["geometry_sha256"] = (
                hashlib.sha256(raw).hexdigest()
            )

            meta["geometry_size_bytes"] = len(raw)

            (
                directory / "taxi_zones.geojson"
            ).write_bytes(raw)

            (
                directory / "taxi_zones_metadata.json"
            ).write_text(json.dumps(meta))

            with self.assertRaises(GeoDataError):

                load_geo_assets(directory)


if __name__ == "__main__":
    unittest.main()
