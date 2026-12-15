"""Bounded execution of historical playback preparation."""

import math

from concurrent.futures import (
    Future,
    ThreadPoolExecutor,
)
from datetime import date
from threading import Event, Lock
from time import monotonic

from playback_data import (
    DEFAULT_PREPARATION_TIMEOUT,
    DEFAULT_REQUEST_TIMEOUT,
    PlaybackDataError,
    PlaybackDataset,
    PlaybackTimeoutError,
    prepare_playback,
)
from serving_client import ServingClient


class PlaybackBusyError(PlaybackDataError):
    """Another playback preparation is still running."""


class PlaybackRunner:
    """Run playback preparation with bounded caller waiting.

    At most one preparation may be outstanding per runner.
    Timed-out work retains its slot until it actually finishes.
    """

    def __init__(self) -> None:
        self._executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="nyc-playback",
        )

        self._lock = Lock()

        self._active: Future | None = None

    def prepare(
        self,
        client: ServingClient,
        overview: dict,
        full_zone_response: dict,
        start: date,
        end_exclusive: date,
        zone_type: str,
        *,
        preparation_timeout: float = (
            DEFAULT_PREPARATION_TIMEOUT
        ),
        request_timeout: float = (
            DEFAULT_REQUEST_TIMEOUT
        ),
    ) -> PlaybackDataset:

        for name, value in (
            (
                "Preparation timeout",
                preparation_timeout,
            ),
            (
                "Request timeout",
                request_timeout,
            ),
        ):
            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or value <= 0
            ):
                raise PlaybackDataError(
                    f"{name} must be finite and positive."
                )

        deadline = (
            monotonic() + preparation_timeout
        )

        cancel_event = Event()

        def run_preparation() -> PlaybackDataset:
            remaining = deadline - monotonic()

            if (
                remaining <= 0
                or cancel_event.is_set()
            ):
                raise PlaybackTimeoutError(
                    "Playback preparation timed out."
                )

            return prepare_playback(
                client,
                overview,
                full_zone_response,
                start,
                end_exclusive,
                zone_type,
                preparation_timeout=remaining,
                request_timeout=request_timeout,
                cancel_event=cancel_event,
            )

        with self._lock:
            if (
                self._active is not None
                and not self._active.done()
            ):
                raise PlaybackBusyError(
                    "Another playback preparation "
                    "is still running. Try again shortly."
                )

            if monotonic() >= deadline:
                raise PlaybackTimeoutError(
                    "Playback preparation timed out."
                )

            future = self._executor.submit(
                run_preparation
            )

            self._active = future

        try:
            remaining = deadline - monotonic()

            if remaining <= 0:
                raise PlaybackTimeoutError(
                    "Playback preparation timed out."
                )

            dataset = future.result(
                timeout=remaining
            )

            if monotonic() >= deadline:
                raise PlaybackTimeoutError(
                    "Playback preparation timed out."
                )

            return dataset

        except TimeoutError as error:
            raise PlaybackTimeoutError(
                "Playback preparation timed out."
            ) from error

        finally:
            cancel_event.set()

            if not future.done():
                future.cancel()

    def close(self) -> None:
        """Release executor resources after outstanding work."""

        self._executor.shutdown(
            wait=True,
            cancel_futures=True,
        )


# Shared process-level runner.
# Reused across dashboard sessions and reruns.
PLAYBACK_RUNNER = PlaybackRunner()
