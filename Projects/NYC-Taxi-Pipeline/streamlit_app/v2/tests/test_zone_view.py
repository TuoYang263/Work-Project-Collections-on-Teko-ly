import json
import unittest

from urllib.parse import unquote

from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from geo_data import (
    GeoDataError,
    load_geo_assets,
    enrich_zone_rows,
)

from zone_view import (
    OFFLINE_TOPOJSON_URL,
    eligible_metric_rows,
    build_zone_map,
    rank_zone_rows,
)


class ZoneViewTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.assets = load_geo_assets()

    def test_map_metric_selection(self):

        rows = enrich_zone_rows(
            [
                {
                    "zone_id": 56,
                    "trip_count": 603,
                    "estimated_avg_fare": 12.5,
                },
                {
                    "zone_id": 57,
                    "trip_count": 15,
                    "estimated_avg_fare": 18.0,
                },
                {
                    "zone_id": 132,
                    "trip_count": 100,
                    "estimated_avg_fare": None,
                },
            ],
            self.assets,
        )

        selected = eligible_metric_rows(
            rows,
            "estimated_avg_fare",
        )

        self.assertEqual(len(selected), 1)

        self.assertEqual(
            selected[0]["zone_id"], 56
        )

    def test_zero_metric_remains_valid(self):

        rows = enrich_zone_rows(
            [
                {"zone_id": 56, "trip_count": 0}
            ],
            self.assets,
        )

        selected = eligible_metric_rows(
            rows, "trip_count"
        )

        self.assertEqual(len(selected), 1)

    def test_choropleth_contract(self):

        rows = enrich_zone_rows(
            [
                {"zone_id": 56, "trip_count": 603}
            ],
            self.assets,
        )

        figure = build_zone_map(
            rows,
            self.assets,
            "trip_count",
            "Trips",
        )

        trace = figure.data[0]

        self.assertEqual(
            trace.type, "choropleth"
        )

        self.assertEqual(
            list(trace.locations), [56]
        )

        self.assertEqual(
            list(trace.z), [603]
        )

        self.assertEqual(trace.featureidkey, "id")
        self.assertEqual(
            list(trace.customdata[0]),
            [rows[0]["zone_name"], rows[0]["borough"], 603],
        )

        geo = figure.layout.geo
        self.assertEqual(geo.projection.type, "mercator")
        self.assertEqual(geo.fitbounds, "geojson")
        self.assertFalse(geo.visible)
        self.assertEqual(geo.bgcolor, "#111827")
        self.assertEqual(figure.layout.paper_bgcolor, "#111827")
        self.assertEqual(figure.layout.hovermode, "closest")
        self.assertEqual(figure.layout.dragmode, "pan")

        for layer in (
            "showland", "showocean", "showlakes", "showrivers",
            "showcoastlines", "showcountries", "showsubunits", "showframe",
        ):
            with self.subTest(layer=layer):
                self.assertIs(getattr(geo, layer), False)

        self.assertIn("%{customdata[0]}", trace.hovertemplate)
        self.assertIn("%{customdata[1]}", trace.hovertemplate)
        self.assertIn("%{location}", trace.hovertemplate)
        self.assertEqual(trace.hovertemplate.count("Trips:"), 1)

        self.assertEqual(
            len(trace.geojson["features"]),
            260,
        )

        payload_size = len(
            figure.to_json().encode("utf-8")
        )

        self.assertLessEqual(
            payload_size,
            5 * 1024**2,
        )

        print(
            "Map payload (MiB):",
            round(payload_size / 1024**2, 2),
        )

    def test_estimated_metric_hover(self):

        rows = enrich_zone_rows(
            [{"zone_id": 56, "trip_count": 603, "estimated_avg_fare": 12.5}],
            self.assets,
        )

        figure = build_zone_map(
            rows, self.assets, "estimated_avg_fare", "Estimated fare"
        )

        trace = figure.data[0]
        self.assertEqual(list(trace.z), [12.5])
        self.assertEqual(trace.hovertemplate.count("Trips:"), 1)
        self.assertIn("Estimated fare: %{z:,.2f}", trace.hovertemplate)

    def test_svg_renderer_uses_offline_topology(self):

        # The pinned Plotly.js geo renderer appends a topology filename.
        # The data URL's fragment keeps that filename out of the JSON payload.
        self.assertTrue(OFFLINE_TOPOJSON_URL.startswith("data:application/json,"))
        complete_url = OFFLINE_TOPOJSON_URL + "world_110m.json"
        payload, fragment = complete_url.split("#", 1)
        self.assertEqual(fragment, "world_110m.json")
        topology = json.loads(unquote(payload.split(",", 1)[1]))
        self.assertEqual(
            topology, {"type": "Topology", "objects": {}, "arcs": []}
        )

        script = """
from zone_view import render_zone_view

render_zone_view(
    rows=[{"zone_id": 56, "trip_count": 603}],
    metric="trip_count",
    metric_label="Trips",
    zone_type="pickup",
    start="2023-01-01",
    end="2023-03-31",
)
"""

        # Verify the config is passed to the actual Streamlit chart call,
        # not just defined as an otherwise-unused module constant.
        with patch("zone_view.st.plotly_chart") as chart:
            app = AppTest.from_string(script).run(timeout=15)

        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.warning), 0)
        self.assertEqual(chart.call_count, 2)
        map_call, ranking_call = chart.call_args_list
        self.assertEqual(map_call.args[0].data[0].type, "choropleth")
        self.assertEqual(
            map_call.kwargs["config"]["topojsonURL"],
            OFFLINE_TOPOJSON_URL,
        )
        self.assertTrue(map_call.kwargs["config"]["scrollZoom"])
        self.assertEqual(ranking_call.args[0].data[0].type, "bar")

    def test_map_failure_preserves_ranking_and_details(self):

        script = """
from zone_view import render_zone_view

render_zone_view(
    rows=[{"zone_id": 56, "trip_count": 603}],
    metric="trip_count",
    metric_label="Trips",
    zone_type="pickup",
    start="2023-01-01",
    end="2023-03-31",
)
"""

        with patch(
            "zone_view.build_zone_map",
            side_effect=GeoDataError("Map unavailable"),
        ), patch("zone_view.st.plotly_chart") as chart:
            app = AppTest.from_string(script).run(timeout=15)

        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.warning), 1)
        self.assertEqual(len(app.dataframe), 1)
        chart.assert_called_once()
        self.assertEqual(chart.call_args.args[0].data[0].type, "bar")

    def test_ranking_tie_break(self):

        rows = [
            {"zone_id": 103, "trip_count": 10},
            {"zone_id": 56, "trip_count": 10},
            {"zone_id": 132, "trip_count": 20},
        ]

        ranked = rank_zone_rows(
            rows,
            "trip_count",
        )

        self.assertEqual(
            [row["zone_id"] for row in ranked],
            [132, 56, 103],
        )

    def test_geo_failure_preserves_aggregate_table(self):

        script = """
from zone_view import render_zone_view

render_zone_view(
    rows=[{"zone_id": 56, "trip_count": 603}],
    metric="trip_count",
    metric_label="Trips",
    zone_type="pickup",
    start="2023-01-01",
    end="2023-03-31",
)
"""

        with patch(
            "zone_view.load_cached_geo_assets",
            side_effect=GeoDataError(
                "Asset unavailable"
            ),
        ):

            app = AppTest.from_string(
                script
            ).run()

        self.assertEqual(
            len(app.exception), 0
        )

        self.assertEqual(
            len(app.warning), 1
        )

        self.assertEqual(
            len(app.dataframe), 1
        )


if __name__ == "__main__":

    unittest.main()
