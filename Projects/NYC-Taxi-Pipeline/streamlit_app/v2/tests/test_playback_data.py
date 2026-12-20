"""Tests for historical playback data validation."""

from datetime import date, timedelta
import unittest

from playback_data import (
    PlaybackDataError,
    PlaybackInterval,
    build_playback_intervals,
    reconcile_playback_frames,
    validate_zone_response,
)

START = date(2023, 1, 1)
END = date(2023, 1, 11)


def make_response(
    interval,
    rows,
    zone_type="pickup",
):
    return {
        "data": {
            "start": interval.start.isoformat(),
            "end_exclusive": (interval.end_exclusive.isoformat()),
            "zone_type": zone_type,
            "rows": rows,
        }
    }


def zone(zone_id, trip_count):
    return {
        "zone_id": zone_id,
        "trip_count": trip_count,
    }


def make_frame(interval, rows):
    return validate_zone_response(
        make_response(interval, rows),
        interval,
        "pickup",
    )


class TestPlaybackIntervals(unittest.TestCase):

    def test_full_ninety_day_window(self):
        intervals = build_playback_intervals(
            START,
            date(2023, 4, 1),
        )

        self.assertEqual(len(intervals), 13)
        self.assertEqual(
            sum(interval.days for interval in intervals),
            90,
        )
        self.assertEqual(intervals[-1].days, 6)
        self.assertEqual(intervals[0].start, START)

        self.assertEqual(
            intervals[-1].end_exclusive,
            date(2023, 4, 1),
        )

        for previous, current in zip(intervals, intervals[1:]):
            self.assertEqual(
                previous.end_exclusive,
                current.start,
            )

    def test_calendar_month_boundaries(self):
        for days, frames, final_days in (
            (89, 13, 5),
            (90, 13, 6),
            (91, 13, 7),
            (92, 14, 1),
        ):
            with self.subTest(days=days):
                end = START + timedelta(days=days)
                intervals = build_playback_intervals(START, end)
                self.assertEqual(len(intervals), frames)
                self.assertEqual(sum(i.days for i in intervals), days)
                self.assertEqual(intervals[-1].days, final_days)
                self.assertEqual(intervals[0].start, START)
                self.assertEqual(intervals[-1].end_exclusive, end)
                for previous, current in zip(intervals, intervals[1:]):
                    self.assertEqual(previous.end_exclusive, current.start)

    def test_partial_interval(self):
        intervals = build_playback_intervals(START, END)

        self.assertEqual(
            [interval.days for interval in intervals],
            [7, 3],
        )

        self.assertEqual(
            intervals[-1].label,
            "2023-01-08 - 2023-01-10",
        )

    def test_single_day(self):
        intervals = build_playback_intervals(
            START,
            date(2023, 1, 2),
        )

        self.assertEqual(len(intervals), 1)
        self.assertEqual(intervals[0].days, 1)

    def test_exact_week_boundary(self):
        intervals = build_playback_intervals(
            START,
            date(2023, 1, 15),
        )

        self.assertEqual(
            [interval.days for interval in intervals],
            [7, 7],
        )

    def test_invalid_window(self):
        for end in (START, date(2022, 12, 31)):
            with self.subTest(end=end):
                with self.assertRaises(PlaybackDataError):
                    build_playback_intervals(START, end)

    def test_invalid_configuration(self):
        for kwargs in (
            {"interval_days": 0},
            {"interval_days": -1},
            {"interval_days": 1.5},
            {"interval_days": True},
            {"max_frames": 0},
            {"max_frames": -1},
            {"max_frames": True},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(PlaybackDataError):
                    build_playback_intervals(START, END, **kwargs)

    def test_default_frame_limit(self):
        with self.assertRaises(PlaybackDataError):
            build_playback_intervals(
                START,
                date(2024, 1, 1),
            )

    def test_parameterized_annual_window(self):
        intervals = build_playback_intervals(
            START,
            date(2024, 1, 1),
            max_frames=53,
        )

        self.assertEqual(len(intervals), 53)

        self.assertEqual(
            sum(interval.days for interval in intervals),
            365,
        )


class TestZoneResponse(unittest.TestCase):

    def setUp(self):
        self.interval = PlaybackInterval(START, END)

    def test_valid_response(self):
        frame = make_frame(
            self.interval,
            [zone(132, 1000), zone(219, 500)],
        )

        self.assertEqual(frame.total_trips, 1500)

        self.assertEqual(
            frame.trips_per_day,
            {132: 100.0, 219: 50.0},
        )

    def test_empty_response(self):
        frame = make_frame(self.interval, [])

        self.assertEqual(frame.total_trips, 0)
        self.assertEqual(frame.zones, ())
        self.assertEqual(frame.trips_per_day, {})

    def test_inconsistent_window(self):
        response = make_response(self.interval, [])

        response["data"]["end_exclusive"] = "2023-01-12"

        with self.assertRaises(PlaybackDataError):
            validate_zone_response(response, self.interval, "pickup")

    def test_inconsistent_direction(self):
        response = make_response(self.interval, [], "dropoff")

        with self.assertRaises(PlaybackDataError):
            validate_zone_response(response, self.interval, "pickup")

    def test_duplicate_zone(self):
        with self.assertRaises(PlaybackDataError):
            make_frame(
                self.interval,
                [zone(132, 100), zone(132, 200)],
            )

    def test_invalid_zone_id(self):
        for value in (None, "132", 132.5, True):
            with self.subTest(value=value):
                with self.assertRaises(PlaybackDataError):
                    make_frame(
                        self.interval,
                        [zone(value, 100)],
                    )

    def test_invalid_trip_count(self):
        for value in (None, -1, 1.5, "100", True):
            with self.subTest(value=value):
                with self.assertRaises(PlaybackDataError):
                    make_frame(
                        self.interval,
                        [zone(132, value)],
                    )

    def test_malformed_response(self):
        for response in (
            None,
            {},
            {"data": None},
            make_response(self.interval, None),
            make_response(self.interval, [None]),
        ):
            with self.subTest(response=response):
                with self.assertRaises(PlaybackDataError):
                    validate_zone_response(response, self.interval, "pickup")

    def test_missing_zone_distinct_from_zero(self):
        frame = make_frame(
            self.interval,
            [zone(132, 0)],
        )

        self.assertEqual(frame.trips_per_day[132], 0.0)

        self.assertNotIn(219, frame.trips_per_day)


class TestPlaybackReconciliation(unittest.TestCase):

    def setUp(self):
        self.intervals = build_playback_intervals(START, END)

        self.full_interval = PlaybackInterval(START, END)

        self.frames = (
            make_frame(
                self.intervals[0],
                [zone(132, 700), zone(219, 350)],
            ),
            make_frame(
                self.intervals[1],
                [zone(132, 300), zone(219, 150)],
            ),
        )

        self.full_window = make_frame(
            self.full_interval,
            [zone(132, 1000), zone(219, 500)],
        )

    def test_exact_reconciliation(self):
        reconcile_playback_frames(
            self.frames,
            self.full_window,
        )

    def test_partial_frame_normalization(self):
        self.assertEqual(
            self.frames[0].trips_per_day,
            self.frames[1].trips_per_day,
        )

    def test_equal_total_but_zone_mismatch(self):
        wrong_window = make_frame(
            self.full_interval,
            [zone(132, 900), zone(219, 600)],
        )

        self.assertEqual(
            wrong_window.total_trips,
            self.full_window.total_trips,
        )

        with self.assertRaises(PlaybackDataError):
            reconcile_playback_frames(self.frames, wrong_window)

    def test_missing_frame(self):
        with self.assertRaises(PlaybackDataError):
            reconcile_playback_frames(
                self.frames[:1],
                self.full_window,
            )

    def test_overlapping_frames(self):
        frames = (
            self.frames[0],
            self.frames[0],
        )

        with self.assertRaises(PlaybackDataError):
            reconcile_playback_frames(frames, self.full_window)

    def test_no_frames(self):
        with self.assertRaises(PlaybackDataError):
            reconcile_playback_frames((), self.full_window)

    def test_unmapped_zone_participates(self):
        frames = (
            make_frame(
                self.intervals[0],
                [zone(132, 700), zone(265, 50)],
            ),
            make_frame(
                self.intervals[1],
                [zone(132, 300)],
            ),
        )

        full_window = make_frame(
            self.full_interval,
            [zone(132, 1000), zone(265, 50)],
        )

        reconcile_playback_frames(frames, full_window)

        wrong_window = make_frame(
            self.full_interval,
            [zone(132, 1000)],
        )

        with self.assertRaises(PlaybackDataError):
            reconcile_playback_frames(frames, wrong_window)

    def test_empty_window_reconciliation(self):
        frames = tuple(make_frame(interval, []) for interval in self.intervals)

        full_window = make_frame(self.full_interval, [])

        reconcile_playback_frames(frames, full_window)


if __name__ == "__main__":
    unittest.main()
