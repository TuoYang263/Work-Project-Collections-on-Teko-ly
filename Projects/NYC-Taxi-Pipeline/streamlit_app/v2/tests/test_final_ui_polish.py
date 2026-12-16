"""Regression tests for final UI presentation helpers."""

import ast
import unittest

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

from geo_data import load_geo_assets
from map_context import add_map_context


APP_PATH = (
    Path(__file__).resolve().parents[1]
    / "app.py"
)


def load_presentation_helpers():

    tree = ast.parse(
        APP_PATH.read_text(encoding="utf-8")
    )

    helper_names = {
        "friendly_label",
        "status_color",
        "format_duration",
        "format_utc",
        "short_reference",
    }

    nodes = []

    for node in tree.body:

        if isinstance(node, ast.Assign):

            if any(
                isinstance(target, ast.Name)
                and target.id == "STATUS_LABELS"
                for target in node.targets
            ):
                nodes.append(node)

        elif (
            isinstance(node, ast.FunctionDef)
            and node.name in helper_names
        ):
            nodes.append(node)

    module = ast.Module(
        body=nodes,
        type_ignores=[],
    )

    namespace = {"pd": pd}

    exec(
        compile(
            module,
            str(APP_PATH),
            "exec",
        ),
        namespace,
    )

    return namespace


class FinalUIPolishTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.helpers = load_presentation_helpers()
        cls.assets = load_geo_assets()

    def test_friendly_status_preserves_meaning(self):

        label = self.helpers["friendly_label"]

        self.assertEqual(
            label("VERIFIED_AT_CERTIFICATION"),
            "Verified at certification",
        )

        self.assertEqual(
            label("UNKNOWN"),
            "Unknown",
        )

        self.assertEqual(
            label("UNRECOGNIZED_STATUS"),
            "UNRECOGNIZED_STATUS",
        )

    def test_duration_formatting(self):

        format_duration = self.helpers[
            "format_duration"
        ]

        cases = [
            (0, "0s"),
            (44, "44s"),
            (528, "8m 48s"),
            (3661, "1h 01m 01s"),
            (-1, "Unavailable"),
            (float("nan"), "Unavailable"),
        ]

        for value, expected in cases:

            with self.subTest(value=value):

                self.assertEqual(
                    format_duration(value),
                    expected,
                )

    def test_utc_timestamp(self):

        format_utc = self.helpers["format_utc"]

        self.assertEqual(
            format_utc(
                "2026-12-13T18:23:20+02:00"
            ),
            "Dec 13, 2026 16:23:20 UTC",
        )

        self.assertEqual(
            format_utc("invalid"),
            "Unavailable",
        )

    def test_reference_formatting(self):

        short = self.helpers["short_reference"]

        self.assertEqual(
            short("abc123"),
            "abc123",
        )

        reference = "a" * 64

        self.assertEqual(
            short(reference),
            "a" * 12 + "…",
        )

        self.assertEqual(
            len(reference),
            64,
        )

    def test_airport_visibility_configuration(self):

        figure = go.Figure()

        add_map_context(
            figure,
            self.assets,
        )

        airports = figure.data[2]

        jfk_index = list(
            airports.text
        ).index("JFK")

        self.assertEqual(
            airports.textposition[jfk_index],
            "middle right",
        )

        self.assertEqual(
            airports.textfont.color,
            "#FFB547",
        )

        self.assertEqual(
            airports.textfont.weight,
            700,
        )

        self.assertEqual(
            airports.marker.line.width,
            2,
        )

        self.assertEqual(
            airports.hoverinfo,
            "skip",
        )


if __name__ == "__main__":
    unittest.main()
