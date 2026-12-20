"""Durable cache-host reservation; callers must share the publish lock.

This is a storage primitive, not an activation authorization boundary.
"""

import json
import os
import re
import tempfile
from pathlib import Path
from dataclasses import dataclass, asdict

from scripts import serving_cache_store as cache_store
from scripts.refresh_state import RefreshStateError

NAME = ".refresh_delivery_reservation.json"


@dataclass(frozen=True)
class DeliveryReservation:
    candidate_id: str
    activation_id: str
    predecessor_id: str | None

    def __post_init__(self):
        if not isinstance(self.candidate_id, str) or not re.fullmatch(
            r"refresh-[0-9a-f]{64}", self.candidate_id
        ):
            raise RefreshStateError("Invalid candidate identity")
        for value in (self.activation_id, self.predecessor_id):
            if (
                value is None
                and self.predecessor_id is None
                and self.activation_id is not None
            ):
                continue
            if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
                raise RefreshStateError("Invalid activation identity")


def read_reservation(root):
    """Caller holds the cache publish lock."""
    path = Path(root) / NAME
    if path.is_symlink():
        raise RefreshStateError("Unsafe reservation path")
    if not path.exists():
        return None
    if not path.is_file():
        raise RefreshStateError("Unsafe reservation path")
    try:
        return DeliveryReservation(**json.loads(path.read_bytes()))
    except (ValueError, TypeError) as exc:
        raise RefreshStateError("Invalid reservation") from exc


def reserve_locked(root, reservation):
    """Persist before activation; caller holds the cache publish lock."""
    root = Path(root)
    if not isinstance(reservation, DeliveryReservation):
        raise RefreshStateError("Invalid reservation")
    current = read_reservation(root)
    if current is not None:
        if current != reservation:
            raise RefreshStateError("Another delivery is reserved")
        cache_store._fsync_directory(root)
        return current
    fd, name = tempfile.mkstemp(prefix=".reservation-", dir=root)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(asdict(reservation), stream, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, root / NAME)
        cache_store._fsync_directory(root)
    finally:
        temporary.unlink(missing_ok=True)
    return reservation


def release_committed_reservation(root, reservation, committed):
    """Trusted operator only: acknowledge a durably committed watermark.

    The transport must authenticate the producer. This is not a public API.
    """
    from scripts.refresh_state import CommittedWatermark
    from scripts.refresh_delivery_verifier import observe_cache
    from scripts.refresh_recovery import ObservationStatus

    if not isinstance(reservation, DeliveryReservation) or not isinstance(
        committed, CommittedWatermark
    ):
        raise RefreshStateError("Invalid release acknowledgment")
    if (
        committed.candidate_id != reservation.candidate_id
        or committed.delivery.activation_id != reservation.activation_id
    ):
        raise RefreshStateError("Committed watermark differs from reservation")
    root = Path(root)
    if not root.is_dir() or root.is_symlink():
        raise RefreshStateError("Missing or unsafe cache root")
    with cache_store._publish_lock(root):
        current = read_reservation(root)
        if current is not None and current != reservation:
            raise RefreshStateError("Another delivery is reserved")
        observed = observe_cache(root)
        if (
            observed.status is not ObservationStatus.VERIFIED
            or observed.identity != committed.delivery
        ):
            raise RefreshStateError("Active cache differs from committed watermark")
        if current is not None:
            (root / NAME).unlink()
        cache_store._fsync_directory(root)
        return committed.delivery
