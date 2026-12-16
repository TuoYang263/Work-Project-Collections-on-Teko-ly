"""Tests for static geographic context."""

import unittest

import plotly.graph_objects as go

from geo_data import load_geo_assets
from map_context import (
    BOROUGH_LABELS,
    add_map_context,
    load_borough_lines,
)


class MapContextTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.assets = load_geo_assets()

    def test_outline_coordinates(self):

        lon, lat = load_borough_lines(
            self.assets.version
        )

        self.assertGreater(len(lon), 0)
        self.assertEqual(len(lon), len(lat))

        self.assertIn(None, lon)
        self.assertIn(None, lat)

        for x, y in zip(lon, lat):

            self.assertEqual(
                x is None,
                y is None,
            )

    def test_context_preserves_existing_traces(self):

        figure = go.Figure([
            go.Choropleth(name="Boundary"),
            go.Choropleth(name="Demand"),
        ])

        add_map_context(
            figure,
            self.assets,
        )

        self.assertEqual(len(figure.data), 5)

        self.assertEqual(
            figure.data[0].name,
            "Boundary",
        )

        self.assertEqual(
            figure.data[1].name,
            "Demand",
        )

        for trace in figure.data[2:]:
            self.assertEqual(
                trace.type,
                "scattergeo",
            )

            self.assertEqual(
                trace.hoverinfo,
                "skip",
            )

    def test_all_borough_labels(self):

        figure = go.Figure()

        add_map_context(
            figure,
            self.assets,
        )

        self.assertEqual(
            set(figure.data[1].text),
            set(BOROUGH_LABELS),
        )

        self.assertEqual(
            len(figure.data[1].text),
            5,
        )

    def test_airport_labels(self):

        figure = go.Figure()

        add_map_context(
            figure,
            self.assets,
        )

        self.assertIn(
            "JFK",
            figure.data[2].text,
        )

        self.assertIn(
            "LaGuardia",
            figure.data[2].text,
        )


if __name__ == "__main__":
    unittest.main()
