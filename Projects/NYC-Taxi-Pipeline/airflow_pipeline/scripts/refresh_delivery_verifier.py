"""Cache-host readback and certification; no remote transport or state writes."""
from pathlib import Path

from scripts import serving_cache_activation as activation
from scripts.serving_cache_contract import validate_certified_release
from scripts.refresh_recovery import CacheObservation, ObservationStatus
from scripts.refresh_state import DeliveryIdentity


def observe_cache(cache_root: Path) -> CacheObservation:
    """Verify actual active inventory. Missing root is not an empty cache."""
    root = Path(cache_root)
    if not root.is_dir() or root.is_symlink():
        return CacheObservation(ObservationStatus.INVALID)
    try:
        pointer = activation._read_active(root)
        if pointer is None:
            return CacheObservation(ObservationStatus.ABSENT)
        return CacheObservation(ObservationStatus.VERIFIED,
                                DeliveryIdentity.from_active_pointer(pointer))
    except (ValueError, KeyError, TypeError, RuntimeError, OSError):
        return CacheObservation(ObservationStatus.INVALID)


def verify_certified_active(cache_root: Path, manifest_bytes: bytes,
                            publication: dict, reconciliation: dict) -> DeliveryIdentity:
    """Rebuild certification from trusted artifacts and actual cached bytes.

    This is only cache evidence, not proof of execution lineage. Caller must
    exclude concurrent activation/rollback through the commit boundary.
    """
    root = Path(cache_root)
    observed = observe_cache(root)
    if observed.status is not ObservationStatus.VERIFIED:
        raise ValueError("No verified active cache")
    directory = activation._release_directory(root, observed.identity.gold_release_id)
    contract = validate_certified_release(directory, manifest_bytes,
                                          publication, reconciliation)
    certified = DeliveryIdentity.from_active_pointer(activation._pointer(contract))
    if certified != observed.identity:
        raise ValueError("Certified active identity mismatch")
    if observe_cache(root) != observed:
        raise ValueError("Active cache changed during verification")
    return certified
