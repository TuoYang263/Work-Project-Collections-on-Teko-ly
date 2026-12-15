"""Historical mobility playback data validation."""
import math
from time import monotonic

from threading import Event

from collections import Counter
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Mapping, Sequence

from serving_client import ServingClient, ServingError


DEFAULT_INTERVAL_DAYS = 7
DEFAULT_MAX_FRAMES = 13


class PlaybackDataError(ValueError):
    """Invalid or inconsistent historical playback data."""


@dataclass(frozen=True)
class PlaybackInterval:
    """A non-overlapping historical playback interval."""

    start: date
    end_exclusive: date

    @property
    def days(self) -> int:
        return (self.end_exclusive - self.start).days

    @property
    def end_inclusive(self) -> date:
        return self.end_exclusive - timedelta(days=1)

    @property
    def label(self) -> str:
        return (
            f"{self.start.isoformat()} - "
            f"{self.end_inclusive.isoformat()}"
        )


@dataclass(frozen=True)
class ZoneDemand:
    """Validated trip count for one taxi zone."""

    zone_id: int
    trip_count: int


@dataclass(frozen=True)
class PlaybackFrame:
    """Validated demand data for one playback interval."""

    interval: PlaybackInterval
    zones: tuple[ZoneDemand, ...]

    @property
    def total_trips(self) -> int:
        return sum(zone.trip_count for zone in self.zones)

    @property
    def trips_per_day(self) -> dict[int, float]:
        return {
            zone.zone_id: zone.trip_count / self.interval.days
            for zone in self.zones
        }


def build_playback_intervals(
    start: date,
    end_exclusive: date,
    *,
    interval_days: int = DEFAULT_INTERVAL_DAYS,
    max_frames: int = DEFAULT_MAX_FRAMES,
) -> tuple[PlaybackInterval, ...]:
    """Split a selected window into bounded intervals."""

    if end_exclusive <= start:
        raise PlaybackDataError("Invalid playback window.")

    if type(interval_days) is not int or interval_days <= 0:
        raise PlaybackDataError(
            "Interval days must be a positive integer."
        )

    if type(max_frames) is not int or max_frames <= 0:
        raise PlaybackDataError(
            "Maximum frames must be a positive integer."
        )

    total_days = (end_exclusive - start).days

    frame_count = (
        total_days + interval_days - 1
    ) // interval_days

    if frame_count > max_frames:
        raise PlaybackDataError(
            f"Playback requires {frame_count} frames; "
            f"maximum allowed is {max_frames}."
        )

    intervals = []
    cursor = start

    while cursor < end_exclusive:
        remaining_days = (end_exclusive - cursor).days

        next_boundary = cursor + timedelta(
            days=min(interval_days, remaining_days)
        )

        intervals.append(
            PlaybackInterval(
                start=cursor,
                end_exclusive=next_boundary,
            )
        )

        cursor = next_boundary

    return tuple(intervals)


def validate_zone_response(
    response: Mapping,
    interval: PlaybackInterval,
    zone_type: str,
) -> PlaybackFrame:
    """Validate the query selection and zone-level demand."""

    if interval.days <= 0:
        raise PlaybackDataError("Invalid frame interval.")

    if zone_type not in ("pickup", "dropoff"):
        raise PlaybackDataError("Invalid zone type.")

    if not isinstance(response, Mapping):
        raise PlaybackDataError("Invalid zone response.")

    data = response.get("data")

    if not isinstance(data, Mapping):
        raise PlaybackDataError("Missing or invalid zone data.")

    if (
        data.get("start") != interval.start.isoformat()
        or data.get("end_exclusive")
        != interval.end_exclusive.isoformat()
    ):
        raise PlaybackDataError("Inconsistent query window.")

    if data.get("zone_type") != zone_type:
        raise PlaybackDataError("Inconsistent zone type.")

    rows = data.get("rows")

    if not isinstance(rows, list):
        raise PlaybackDataError("Invalid zone rows.")

    seen = set()
    zones = []

    for row in rows:
        if not isinstance(row, Mapping):
            raise PlaybackDataError("Invalid zone row.")

        zone_id = row.get("zone_id")
        trip_count = row.get("trip_count")

        if type(zone_id) is not int:
            raise PlaybackDataError("Invalid zone ID.")

        if zone_id in seen:
            raise PlaybackDataError(
                f"Duplicate zone ID: {zone_id}."
            )

        if type(trip_count) is not int or trip_count < 0:
            raise PlaybackDataError(
                f"Invalid trip count for zone {zone_id}."
            )

        seen.add(zone_id)

        zones.append(
            ZoneDemand(
                zone_id=zone_id,
                trip_count=trip_count,
            )
        )

    return PlaybackFrame(
        interval=interval,
        zones=tuple(zones),
    )


def reconcile_playback_frames(
    frames: Sequence[PlaybackFrame],
    full_window: PlaybackFrame,
) -> None:
    """Reconcile consecutive frames against full-window counts."""

    if not frames:
        raise PlaybackDataError("No playback frames.")

    expected_interval = full_window.interval
    cursor = expected_interval.start

    actual_counts: Counter[int] = Counter()

    for frame in frames:
        interval = frame.interval

        if (
            interval.start != cursor
            or interval.days <= 0
            or interval.end_exclusive
            > expected_interval.end_exclusive
        ):
            raise PlaybackDataError(
                "Playback intervals are not contiguous."
            )

        for zone in frame.zones:
            actual_counts[zone.zone_id] += zone.trip_count

        cursor = interval.end_exclusive

    if cursor != expected_interval.end_exclusive:
        raise PlaybackDataError(
            "Playback does not cover the full window."
        )

    expected_counts = {
        zone.zone_id: zone.trip_count
        for zone in full_window.zones
    }

    all_zone_ids = (
        set(actual_counts) | set(expected_counts)
    )

    mismatched_ids = sorted(
        zone_id
        for zone_id in all_zone_ids
        if actual_counts.get(zone_id, 0)
        != expected_counts.get(zone_id, 0)
    )

    if mismatched_ids:
        raise PlaybackDataError(
            "Playback reconciliation failed for zones: "
            + ", ".join(map(str, mismatched_ids))
        )



DEFAULT_PREPARATION_TIMEOUT = 30.0
DEFAULT_REQUEST_TIMEOUT = 5.0


class PlaybackTimeoutError(PlaybackDataError):
    """The playback preparation budget was exhausted."""


@dataclass(frozen=True)
class PlaybackDataset:
    """A complete and reconciled playback dataset."""

    interval: PlaybackInterval
    zone_type: str
    gold_release_id: str
    activation_id: str
    frames: tuple[PlaybackFrame, ...]

    @property
    def zone_ids(self) -> tuple[int, ...]:
        return tuple(
            sorted({
                zone.zone_id
                for frame in self.frames
                for zone in frame.zones
            })
        )

    @property
    def total_trips(self) -> int:
        return sum(
            frame.total_trips
            for frame in self.frames
        )

    @property
    def max_trips_per_day(self) -> float:
        return max(
            (
                value
                for frame in self.frames
                for value in frame.trips_per_day.values()
            ),
            default=0.0,
        )


def prepare_playback(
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
    cancel_event: Event | None = None,
) -> PlaybackDataset:
    """Retrieve and reconcile historical playback frames.

    Uses a cooperative deadline and bounded HTTP timeouts.
    Does not guarantee interruption of an in-flight request.
    """

    for name, value in (
        ("Preparation timeout", preparation_timeout),
        ("Request timeout", request_timeout),
    ):
        if (
            type(value) not in (int, float)
            or not math.isfinite(value)
            or value <= 0
        ):
            raise PlaybackDataError(
                f"{name} must be finite and positive."
            )

    deadline = monotonic() + preparation_timeout

    def remaining_time() -> float:
        if (
            cancel_event is not None
            and cancel_event.is_set()
        ):
            raise PlaybackTimeoutError(
                "Playback preparation was cancelled."
            )

        remaining = deadline - monotonic()

        if remaining <= 0:
            raise PlaybackTimeoutError(
                "Playback preparation timed out."
            )

        return remaining

    identity = client.release_identity(overview)

    if (
        client.release_identity(full_zone_response)
        != identity
    ):
        raise ServingError(
            "Inconsistent release identity. "
            "Refresh the dashboard.",
            status_code=409,
        )

    full_interval = PlaybackInterval(
        start=start,
        end_exclusive=end_exclusive,
    )

    full_window = validate_zone_response(
        full_zone_response,
        full_interval,
        zone_type,
    )

    try:
        logical_window = overview["logical_window"]

        release_start = date.fromisoformat(
            logical_window["start"]
        )

        release_end = date.fromisoformat(
            logical_window["end_exclusive"]
        )

    except (KeyError, TypeError, ValueError) as error:
        raise PlaybackDataError(
            "Invalid release window."
        ) from error

    if (
        start < release_start
        or end_exclusive > release_end
    ):
        raise PlaybackDataError(
            "Playback window is outside "
            "the certified release."
        )

    intervals = build_playback_intervals(
        start,
        end_exclusive,
    )

    frames = []

    for interval in intervals:

        timeout = min(
            request_timeout,
            remaining_time(),
        )

        response = client.get_pinned(
            "/api/v1/zones",
            overview,
            timeout=timeout,
            start=interval.start.isoformat(),
            end_exclusive=(
                interval.end_exclusive.isoformat()
            ),
            zone_type=zone_type,
        )

        remaining_time()

        frame = validate_zone_response(
            response,
            interval,
            zone_type,
        )

        frames.append(frame)

    reconcile_playback_frames(
        frames,
        full_window,
    )

    dataset = PlaybackDataset(
        interval=full_interval,
        zone_type=zone_type,
        gold_release_id=overview["gold_release_id"],
        activation_id=overview["activation_id"],
        frames=tuple(frames),
    )

    remaining_time()

    return dataset
