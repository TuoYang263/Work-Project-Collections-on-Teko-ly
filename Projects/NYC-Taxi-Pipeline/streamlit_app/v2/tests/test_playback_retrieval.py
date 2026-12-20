"""Tests for pinned historical playback retrieval."""

from datetime import date, timedelta
import unittest
from unittest.mock import Mock, patch

from playback_data import (
    PlaybackDataError,
    PlaybackTimeoutError,
    build_playback_intervals,
    prepare_playback,
)
from serving_client import ServingClient, ServingError

START = date(2023, 1, 1)
END = date(2023, 1, 11)


def make_response(
    start,
    end,
    rows,
    *,
    activation_id="a" * 64,
    zone_type="pickup",
):
    return {
        "schema_version": 1,
        "serving_mode": "CACHED",
        "gold_release_id": "release-001",
        "activation_id": activation_id,
        "logical_window": {
            "start": "2023-01-01",
            "end_exclusive": "2023-04-01",
            "anchor": "PICKUP_DATETIME",
        },
        "data": {
            "start": start,
            "end_exclusive": end,
            "zone_type": zone_type,
            "rows": rows,
        },
    }


def zone(zone_id, count):
    return {
        "zone_id": zone_id,
        "trip_count": count,
    }


class TestPlaybackRetrieval(unittest.TestCase):

    def setUp(self):
        self.client = ServingClient("http://localhost:8000")

        self.full_response = make_response(
            "2023-01-01",
            "2023-01-11",
            [zone(132, 1000), zone(265, 50)],
        )

        self.overview = self.full_response.copy()

        self.responses = [
            make_response(
                "2023-01-01",
                "2023-01-08",
                [zone(132, 700), zone(265, 50)],
            ),
            make_response(
                "2023-01-08",
                "2023-01-11",
                [zone(132, 300)],
            ),
        ]

        self.client.get_json = Mock(side_effect=self.responses)

    def prepare(self, **kwargs):
        return prepare_playback(
            self.client,
            self.overview,
            self.full_response,
            START,
            END,
            "pickup",
            **kwargs,
        )

    def test_complete_dataset(self):
        dataset = self.prepare()

        self.assertEqual(len(dataset.frames), 2)
        self.assertEqual(dataset.total_trips, 1050)
        self.assertEqual(dataset.zone_ids, (132, 265))
        self.assertEqual(dataset.max_trips_per_day, 100.0)

        self.assertEqual(dataset.activation_id, "a" * 64)

        self.assertEqual(self.client.get_json.call_count, 2)

    def prepare_window(self, start, end, release_end):
        window = {
            "start": start.isoformat(),
            "end_exclusive": release_end.isoformat(),
            "anchor": "PICKUP_DATETIME",
        }
        full = make_response(
            start.isoformat(),
            end.isoformat(),
            [zone(132, (end - start).days)],
        )
        full["logical_window"] = window

        def response(endpoint, **kwargs):
            frame_start = date.fromisoformat(kwargs["start"])
            frame_end = date.fromisoformat(kwargs["end_exclusive"])
            result = make_response(
                kwargs["start"],
                kwargs["end_exclusive"],
                [zone(132, (frame_end - frame_start).days)],
            )
            result["logical_window"] = window
            return result

        self.client.get_json = Mock(side_effect=response)
        return prepare_playback(self.client, full, full, start, end, "pickup")

    def test_full_92_day_certified_window(self):
        start = date(2026, 8, 1)
        end = date(2026, 11, 1)
        dataset = self.prepare_window(start, end, end)
        self.assertEqual(len(dataset.frames), 14)
        self.assertEqual(dataset.frames[-1].interval.days, 1)
        self.assertEqual(dataset.total_trips, 92)
        self.assertEqual(self.client.get_json.call_count, 14)

    @patch("playback_data.build_playback_intervals", wraps=build_playback_intervals)
    def test_certified_window_limits_budget(self, build):
        end = START + timedelta(days=10)
        self.prepare_window(START, end, end)
        self.assertEqual(build.call_args.kwargs["max_frames"], 2)

    def test_large_certified_window_does_not_expand_request_budget(self):
        end = START + timedelta(days=365)
        with self.assertRaisesRegex(PlaybackDataError, "maximum allowed is 14"):
            self.prepare_window(START, end, end)
        self.client.get_json.assert_not_called()

    def test_small_selection_in_annual_release(self):
        dataset = self.prepare_window(
            START, START + timedelta(days=10), date(2024, 1, 1)
        )
        self.assertEqual(len(dataset.frames), 2)
        self.assertEqual(dataset.total_trips, 10)
        self.assertEqual(self.client.get_json.call_count, 2)

    @patch("playback_data.RESOURCE_FRAME_LIMIT", 53)
    def test_annual_windows_with_larger_resource_budget(self):
        for start, days in ((START, 365), (date(2024, 1, 1), 366)):
            with self.subTest(days=days):
                end = start + timedelta(days=days)
                dataset = self.prepare_window(start, end, end)
                self.assertEqual(len(dataset.frames), 53)
                self.assertEqual(dataset.total_trips, days)
                self.assertEqual(self.client.get_json.call_count, 53)

    @patch("playback_data.RESOURCE_FRAME_LIMIT", 1)
    def test_budget_rejected_before_requests(self):
        with self.assertRaises(PlaybackDataError):
            self.prepare()
        self.client.get_json.assert_not_called()

    def test_requests_are_pinned(self):
        self.prepare()

        calls = self.client.get_json.call_args_list

        for call in calls:
            self.assertEqual(call.args[0], "/api/v1/zones")

            self.assertEqual(
                call.kwargs["expected_activation_id"],
                "a" * 64,
            )

            self.assertEqual(call.kwargs["zone_type"], "pickup")

            self.assertGreater(call.kwargs["timeout"], 0)

            self.assertLessEqual(call.kwargs["timeout"], 5.0)

        self.assertEqual(
            calls[0].kwargs["end_exclusive"],
            calls[1].kwargs["start"],
        )

    def test_changed_activation(self):
        self.responses[1]["activation_id"] = "b" * 64

        with self.assertRaises(ServingError) as ctx:
            self.prepare()

        self.assertEqual(ctx.exception.status_code, 409)

    def test_full_response_identity_mismatch(self):
        self.overview["activation_id"] = "b" * 64

        with self.assertRaises(ServingError):
            self.prepare()

        self.client.get_json.assert_not_called()

    def test_failed_frame(self):
        self.client.get_json.side_effect = [
            self.responses[0],
            ServingError(
                "Serving unavailable.",
                status_code=503,
            ),
        ]

        with self.assertRaises(ServingError):
            self.prepare()

    def test_reconciliation_failure(self):
        self.responses[1]["data"]["rows"] = [zone(132, 299)]

        with self.assertRaises(PlaybackDataError):
            self.prepare()

    def test_wrong_frame_direction(self):
        self.responses[0]["data"]["zone_type"] = "dropoff"

        with self.assertRaises(PlaybackDataError):
            self.prepare()

        self.assertEqual(self.client.get_json.call_count, 1)

    def test_outside_release_window(self):
        self.overview["logical_window"] = {
            "start": "2023-01-02",
            "end_exclusive": "2023-04-01",
            "anchor": "PICKUP_DATETIME",
        }

        self.full_response["logical_window"] = self.overview["logical_window"]

        with self.assertRaises(PlaybackDataError):
            self.prepare()

        self.client.get_json.assert_not_called()

    def test_invalid_timeouts(self):
        for value in (0, -1, True, float("inf"), float("nan")):
            with self.subTest(value=value):
                with self.assertRaises(PlaybackDataError):
                    self.prepare(preparation_timeout=value)

                with self.assertRaises(PlaybackDataError):
                    self.prepare(request_timeout=value)

        self.client.get_json.assert_not_called()

    @patch("playback_data.monotonic")
    def test_budget_exhausted_before_request(self, clock):
        clock.side_effect = [100.0, 131.0]

        with self.assertRaises(PlaybackTimeoutError):
            self.prepare()

        self.client.get_json.assert_not_called()

    @patch("playback_data.monotonic")
    def test_budget_exhausted_after_request(self, clock):
        clock.side_effect = [
            100.0,
            101.0,
            131.0,
        ]

        with self.assertRaises(PlaybackTimeoutError):
            self.prepare()

        self.assertEqual(self.client.get_json.call_count, 1)

    @patch("playback_data.monotonic")
    def test_request_timeout_uses_remaining_budget(self, clock):
        clock.side_effect = [
            100.0,
            128.0,
            131.0,
        ]

        with self.assertRaises(PlaybackTimeoutError):
            self.prepare()

        self.assertEqual(
            self.client.get_json.call_args.kwargs["timeout"],
            2.0,
        )


if __name__ == "__main__":
    unittest.main()
