"""Tests for bounded playback execution."""

from datetime import date
from threading import Event, Thread
from time import monotonic
import unittest
from unittest.mock import Mock, patch

from playback_data import (
    PlaybackDataError,
    PlaybackTimeoutError,
)
from playback_runner import (
    PlaybackBusyError,
    PlaybackRunner,
)
from serving_client import (
    ServingClient,
    ServingError,
)


START = date(2023, 1, 1)
END = date(2023, 1, 11)


def make_response(
    start,
    end,
    rows,
):
    return {
        "schema_version": 1,
        "serving_mode": "CACHED",
        "gold_release_id": "release-001",
        "activation_id": "a" * 64,
        "logical_window": {
            "start": "2023-01-01",
            "end_exclusive": "2023-04-01",
            "anchor": "PICKUP_DATETIME",
        },
        "data": {
            "start": start,
            "end_exclusive": end,
            "zone_type": "pickup",
            "rows": rows,
        },
    }


def zone(zone_id, count):
    return {
        "zone_id": zone_id,
        "trip_count": count,
    }


class TestPlaybackRunner(unittest.TestCase):

    def setUp(self):
        self.runner = PlaybackRunner()

        self.addCleanup(
            self.runner.close
        )

        self.client = ServingClient(
            "http://localhost:8000"
        )

        self.full_response = make_response(
            "2023-01-01",
            "2023-01-11",
            [zone(132, 1000)],
        )

        self.overview = (
            self.full_response.copy()
        )

        self.responses = [
            make_response(
                "2023-01-01",
                "2023-01-08",
                [zone(132, 700)],
            ),
            make_response(
                "2023-01-08",
                "2023-01-11",
                [zone(132, 300)],
            ),
        ]

        self.client.get_json = Mock(
            side_effect=self.responses
        )

    def prepare(self, **kwargs):
        return self.runner.prepare(
            self.client,
            self.overview,
            self.full_response,
            START,
            END,
            "pickup",
            **kwargs,
        )

    def test_successful_preparation(self):
        dataset = self.prepare()

        self.assertEqual(
            dataset.total_trips,
            1000,
        )

        self.assertEqual(
            len(dataset.frames),
            2,
        )

    def test_serving_error_propagates(self):
        self.client.get_json.side_effect = (
            ServingError(
                "Serving unavailable.",
                status_code=503,
            )
        )

        with self.assertRaises(
            ServingError
        ) as ctx:
            self.prepare()

        self.assertEqual(
            ctx.exception.status_code,
            503,
        )

    def test_data_error_propagates(self):
        self.responses[1]["data"]["rows"] = [
            zone(132, 299)
        ]

        with self.assertRaises(
            PlaybackDataError
        ):
            self.prepare()

    def test_invalid_timeouts(self):
        for value in (
            0,
            -1,
            True,
            float("inf"),
            float("nan"),
        ):
            with self.subTest(value=value):
                with self.assertRaises(
                    PlaybackDataError
                ):
                    self.prepare(
                        preparation_timeout=value
                    )

                with self.assertRaises(
                    PlaybackDataError
                ):
                    self.prepare(
                        request_timeout=value
                    )

        self.client.get_json.assert_not_called()

    def test_runner_reusable_after_success(self):
        self.prepare()

        self.client.get_json.side_effect = (
            self.responses
        )

        dataset = self.prepare()

        self.assertEqual(
            dataset.total_trips,
            1000,
        )

        self.assertEqual(
            self.client.get_json.call_count,
            4,
        )

    def test_runner_reusable_after_failure(self):
        self.client.get_json.side_effect = (
            ServingError("Request failed.")
        )

        with self.assertRaises(ServingError):
            self.prepare()

        self.client.get_json.side_effect = (
            self.responses
        )

        dataset = self.prepare()

        self.assertEqual(
            dataset.total_trips,
            1000,
        )

    def test_timeout_does_not_wait_for_worker(self):
        entered = Event()
        release = Event()

        self.addCleanup(release.set)

        def blocking_request(*args, **kwargs):
            entered.set()
            release.wait(timeout=5.0)
            return self.responses[0]

        self.client.get_json.side_effect = (
            blocking_request
        )

        started = monotonic()

        try:
            with self.assertRaises(
                PlaybackTimeoutError
            ):
                self.prepare(
                    preparation_timeout=0.2
                )

            elapsed = monotonic() - started

            self.assertTrue(
                entered.is_set()
            )

            self.assertLess(
                elapsed,
                1.0,
            )

            self.assertFalse(
                release.is_set()
            )

            self.assertFalse(
                self.runner._active.done()
            )

        finally:
            release.set()

    def test_timed_out_worker_retains_slot(self):
        entered = Event()
        release = Event()

        self.addCleanup(release.set)

        def blocking_request(*args, **kwargs):
            entered.set()
            release.wait(timeout=5.0)
            return self.responses[0]

        self.client.get_json.side_effect = (
            blocking_request
        )

        try:
            with self.assertRaises(
                PlaybackTimeoutError
            ):
                self.prepare(
                    preparation_timeout=0.2
                )

            self.assertTrue(
                entered.is_set()
            )

            for _ in range(3):
                with self.assertRaises(
                    PlaybackBusyError
                ):
                    self.prepare()

            self.assertEqual(
                self.client.get_json.call_count,
                1,
            )

        finally:
            release.set()

    def test_cancelled_worker_stops_retrieval(self):
        release = Event()

        self.addCleanup(release.set)

        def blocking_request(*args, **kwargs):
            release.wait(timeout=5.0)
            return self.responses[0]

        self.client.get_json.side_effect = (
            blocking_request
        )

        try:
            with self.assertRaises(
                PlaybackTimeoutError
            ):
                self.prepare(
                    preparation_timeout=0.2
                )

            future = self.runner._active

        finally:
            release.set()

        with self.assertRaises(
            PlaybackTimeoutError
        ):
            future.result(timeout=2.0)

        self.assertEqual(
            self.client.get_json.call_count,
            1,
        )

        self.client.get_json.side_effect = (
            self.responses
        )

        dataset = self.prepare()

        self.assertEqual(
            dataset.total_trips,
            1000,
        )

    def test_concurrent_submission_is_rejected(self):
        entered = Event()
        release = Event()
        results = []
        errors = []

        def blocking_request(*args, **kwargs):
            entered.set()
            release.wait(timeout=5.0)
            return self.responses[0]

        self.client.get_json.side_effect = [
            self.responses[0],
            self.responses[1],
        ]

        original = self.client.get_json

        def controlled_request(*args, **kwargs):
            if (
                kwargs["start"]
                == "2023-01-01"
            ):
                blocking_request(
                    *args, **kwargs
                )

            return original(
                *args, **kwargs
            )

        self.client.get_json = Mock(
            side_effect=controlled_request
        )

        def caller():
            try:
                results.append(
                    self.prepare(
                        preparation_timeout=5.0
                    )
                )
            except Exception as error:
                errors.append(error)

        thread = Thread(
            target=caller,
            daemon=True,
        )

        thread.start()

        try:
            self.assertTrue(
                entered.wait(timeout=2.0)
            )

            with self.assertRaises(
                PlaybackBusyError
            ):
                self.prepare()

        finally:
            release.set()
            thread.join(timeout=6.0)

        self.assertFalse(
            thread.is_alive()
        )

        self.assertEqual(errors, [])
        self.assertEqual(len(results), 1)

        self.assertEqual(
            results[0].total_trips,
            1000,
        )

    @patch("playback_runner.prepare_playback")
    def test_late_success_is_not_returned(
        self, worker
    ):
        release = Event()
        entered = Event()
        observed_events = []

        self.addCleanup(release.set)

        late_dataset = object()

        def ignore_cancellation(
            *args, **kwargs
        ):
            observed_events.append(
                kwargs["cancel_event"]
            )

            entered.set()
            release.wait(timeout=5.0)

            return late_dataset

        worker.side_effect = (
            ignore_cancellation
        )

        try:
            with self.assertRaises(
                PlaybackTimeoutError
            ):
                self.prepare(
                    preparation_timeout=0.2
                )

            self.assertTrue(
                entered.is_set()
            )

            self.assertTrue(
                observed_events[0].is_set()
            )

            future = self.runner._active

        finally:
            release.set()

        self.assertIs(
            future.result(timeout=2.0),
            late_dataset,
        )

        new_dataset = object()

        worker.side_effect = None
        worker.return_value = new_dataset

        self.assertIs(
            self.prepare(),
            new_dataset,
        )


if __name__ == "__main__":
    unittest.main()
