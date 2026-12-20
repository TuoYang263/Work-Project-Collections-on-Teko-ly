"""Validate a transferred release on the cache host without activating it."""

from pathlib import Path

from scripts.serving_cache_contract import validate_certified_release
from scripts.serving_cache_activation import _pointer
from scripts.refresh_state import DeliveryIdentity, RefreshStateError


def verify_staged_delivery(
    source_dir, manifest_bytes, publication, reconciliation, *, expected
):
    """Return the independently reconstructed identity; never write active.json."""
    if not isinstance(expected, DeliveryIdentity):
        raise RefreshStateError("Expected reserved delivery identity")
    contract = validate_certified_release(
        Path(source_dir), manifest_bytes, publication, reconciliation
    )
    actual = DeliveryIdentity.from_active_pointer(_pointer(contract))
    if actual != expected:
        raise RefreshStateError("Staged delivery identity mismatch")
    return actual
