"""Tests for historical playback figure construction."""

import unittest

from datetime import date

from geo_data import GeoDataError, load_geo_assets

from playback_data import (
    PlaybackDataset,
    PlaybackFrame,
    PlaybackInterval,
    ZoneDemand,
)

from playback_view import (
    MAX_FIGURE_BYTES,
    NO_RECORD_COLOR,
    build_playback_figure,
    playback_figure_size,
)


def make_dataset():

    first = PlaybackFrame(
        interval=PlaybackInterval(
            start=date(2023, 1, 1),
            end_exclusive=date(2023, 1, 8),
        ),
        zones=(
            ZoneDemand(132, 700),
            ZoneDemand(138, 0),
            ZoneDemand(265, 70000),
        ),
    )

    second = PlaybackFrame(
        interval=PlaybackInterval(
            start=date(2023, 1, 8),
            end_exclusive=date(2023, 1, 11),
        ),
        zones=(
            ZoneDemand(132, 600),
            ZoneDemand(265, 30000),
        ),
    )

    return PlaybackDataset(
        interval=PlaybackInterval(
            start=date(2023, 1, 1),
            end_exclusive=date(2023, 1, 11),
        ),
        zone_type="pickup",
        gold_release_id="test-release",
        activation_id="a" * 64,
        frames=(first, second),
    )


class PlaybackViewTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.assets = load_geo_assets()
        cls.dataset = make_dataset()

        cls.figure = build_playback_figure(
            cls.dataset,
            cls.assets,
        )

    def test_frame_count(self):

        self.assertEqual(
            len(self.figure.frames),
            2,
        )

    def test_stable_mapped_zone_ids(self):

        self.assertEqual(
            tuple(self.figure.data[1].locations),
            (132, 138),
        )

        for frame in self.figure.frames:

            self.assertEqual(
                tuple(frame.traces),
                (1,),
            )

            self.assertEqual(
                len(frame.data[0].z),
                2,
            )

    def test_daily_normalization(self):

        first, second = self.figure.frames

        self.assertEqual(
            first.data[0].z[0],
            100.0,
        )

        self.assertEqual(
            second.data[0].z[0],
            200.0,
        )

    def test_missing_is_not_zero(self):

        first, second = self.figure.frames

        self.assertEqual(
            first.data[0].z[1],
            0.0,
        )

        self.assertIsNone(
            second.data[0].z[1],
        )

        self.assertIsNone(
            second.data[0].customdata[1][3],
        )

    def test_fixed_mapped_color_domain(self):

        trace = self.figure.data[1]

        self.assertEqual(trace.zmin, 0)
        self.assertEqual(trace.zmax, 200.0)
        self.assertFalse(trace.zauto)

        for frame in self.figure.frames:

            self.assertIsNone(frame.data[0].zmin)
            self.assertIsNone(frame.data[0].zmax)
            self.assertIsNone(frame.data[0].colorscale)

    def test_geometry_is_not_repeated(self):

        self.assertIsNotNone(
            self.figure.data[1].geojson,
        )

        for frame in self.figure.frames:

            self.assertIsNone(
                frame.data[0].geojson,
            )

            self.assertIsNone(
                frame.data[0].locations,
            )

    def test_hover_data(self):

        second = self.figure.frames[1]

        row = second.data[0].customdata[0]

        self.assertEqual(
            row[2],
            "2023-01-08 - 2023-01-10",
        )

        self.assertEqual(row[3], 600)
        self.assertEqual(row[4], 3)

    def test_frame_title_includes_unmapped_trips(self):

        first, second = self.figure.frames

        self.assertIn(
            "70,000 unmapped trips",
            first.layout.title.text,
        )

        self.assertIn(
            "30,000 unmapped trips",
            second.layout.title.text,
        )

        self.assertIn(
            "30,600 trips",
            second.layout.title.text,
        )

    def test_initial_frame(self):

        self.assertEqual(
            tuple(self.figure.data[1].z),
            tuple(self.figure.frames[0].data[0].z),
        )

        self.assertEqual(
            self.figure.layout.title.text,
            self.figure.frames[0].layout.title.text,
        )

        self.assertEqual(
            self.figure.layout.sliders[0].active,
            0,
        )

    def test_animation_controls(self):

        buttons = (
            self.figure.layout.updatemenus[0].buttons
        )

        self.assertEqual(
            [button.label for button in buttons],
            ["Play", "Pause"],
        )

        self.assertTrue(
            buttons[0].args[1]["frame"]["redraw"],
        )

        self.assertEqual(
            list(buttons[1].args[0]),
            [None],
        )

        steps = self.figure.layout.sliders[0].steps

        self.assertEqual(len(steps), 2)

        for step, frame in zip(
            steps,
            self.figure.frames,
        ):

            self.assertEqual(
                list(step.args[0]),
                [frame.name],
            )

    def test_figure_payload_budget(self):

        size = playback_figure_size(
            self.figure,
        )

        self.assertGreater(size, 0)

        self.assertLessEqual(
            size,
            MAX_FIGURE_BYTES,
        )

    def test_all_zero_color_domain(self):

        frame = PlaybackFrame(
            interval=self.dataset.interval,
            zones=(ZoneDemand(132, 0),),
        )

        dataset = PlaybackDataset(
            interval=self.dataset.interval,
            zone_type="pickup",
            gold_release_id="test-release",
            activation_id="a" * 64,
            frames=(frame,),
        )

        figure = build_playback_figure(
            dataset,
            self.assets,
        )

        self.assertEqual(figure.data[1].zmin, 0)
        self.assertEqual(figure.data[1].zmax, 1.0)

    def test_no_mapped_zones(self):

        frame = PlaybackFrame(
            interval=self.dataset.interval,
            zones=(ZoneDemand(265, 100),),
        )

        dataset = PlaybackDataset(
            interval=self.dataset.interval,
            zone_type="pickup",
            gold_release_id="test-release",
            activation_id="a" * 64,
            frames=(frame,),
        )

        with self.assertRaises(GeoDataError):

            build_playback_figure(
                dataset,
                self.assets,
            )

    def test_empty_dataset(self):

        dataset = PlaybackDataset(
            interval=self.dataset.interval,
            zone_type="pickup",
            gold_release_id="test-release",
            activation_id="a" * 64,
            frames=(),
        )

        with self.assertRaises(GeoDataError):

            build_playback_figure(
                dataset,
                self.assets,
            )


    def test_static_boundary_covers_all_mapped_zones(self):
        boundary = self.figure.data[0]
        expected = tuple(sorted(
            zone_id for zone_id, metadata in self.assets.zones.items()
            if metadata["has_geometry"]
        ))
        self.assertEqual(len(self.figure.data), 5)
        self.assertEqual(tuple(boundary.locations), expected)
        self.assertIsNotNone(boundary.geojson)
        self.assertFalse(boundary.showscale)

    def test_static_boundary_is_not_animated(self):
        for frame in self.figure.frames:
            self.assertEqual(tuple(frame.traces), (1,))
            self.assertEqual(len(frame.data), 1)
            self.assertIsNone(frame.data[0].geojson)

    def test_missing_zone_keeps_boundary(self):
        boundary, demand = self.figure.data[:2]
        index = tuple(demand.locations).index(138)
        self.assertIn(138, boundary.locations)
        self.assertEqual(self.figure.frames[0].data[0].z[index], 0.0)
        self.assertIsNone(self.figure.frames[1].data[0].z[index])

    def test_no_record_color_differs_from_zero(self):
        boundary, demand = self.figure.data[:2]
        self.assertEqual(boundary.colorscale[0][1], NO_RECORD_COLOR)
        self.assertNotEqual(boundary.colorscale[0][1], demand.colorscale[0][1])

    def test_boundary_includes_zones_without_any_records(self):
        boundary, demand = self.figure.data[:2]
        self.assertTrue(set(demand.locations) < set(boundary.locations))
        self.assertNotIn(265, boundary.locations)


if __name__ == "__main__":

    unittest.main(verbosity=2)
