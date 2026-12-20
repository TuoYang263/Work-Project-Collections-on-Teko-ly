"""R5.2C: atomic activation of an immutable certified serving release."""

import hashlib
import json
import os
import re
import tempfile

from pathlib import Path

from scripts import serving_cache_store as store
from scripts.redshift_publication_coordinator import active_identity
from scripts.serving_snapshot_integrity import (
    RELEASE_PATTERN,
    json_bytes,
)

ACTIVE_NAME = "active.json"

POINTER_FIELDS = (
    "schema_version",
    "gold_release_id",
    "activation_id",
    "audit_id",
    "manifest_sha256",
    "plan_sha256",
    "logical_window",
)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _hex_id(value, size):
    return (
        isinstance(value, str)
        and re.fullmatch(
            r"[0-9a-f]{%d}" % size,
            value,
        )
        is not None
    )


def _release_metadata(contract):
    return {key: contract[key] for key in store.RELEASE_FIELDS}


def _pointer(contract):
    metadata = _release_metadata(contract)

    return {
        **{key: contract[key] for key in POINTER_FIELDS},
        "release_metadata_sha256": hashlib.sha256(json_bytes(metadata)).hexdigest(),
    }


def _release_directory(root, release_id):
    _require(
        isinstance(release_id, str) and RELEASE_PATTERN.fullmatch(release_id),
        "Invalid cache release ID",
    )

    releases = root / "releases"

    _require(
        releases.is_dir() and not releases.is_symlink(),
        "Missing or unsafe releases directory",
    )

    directory = releases / release_id

    _require(
        directory.is_dir() and not directory.is_symlink(),
        "Missing or unsafe cached release",
    )

    return directory


def _read_active(root):
    path = root / ACTIVE_NAME

    if not path.exists() and not path.is_symlink():
        return None

    _require(
        path.is_file() and not path.is_symlink(),
        "Unsafe active cache pointer",
    )

    raw = path.read_bytes()
    pointer = json.loads(raw)

    _require(
        isinstance(pointer, dict)
        and set(pointer) == set(POINTER_FIELDS) | {"release_metadata_sha256"}
        and type(pointer["schema_version"]) is int
        and pointer["schema_version"] == 1
        and _hex_id(pointer["activation_id"], 64)
        and _hex_id(pointer["audit_id"], 32)
        and _hex_id(pointer["plan_sha256"], 64)
        and _hex_id(pointer["manifest_sha256"], 64)
        and _hex_id(pointer["release_metadata_sha256"], 64),
        "Invalid active cache pointer",
    )

    directory = _release_directory(
        root,
        pointer["gold_release_id"],
    )

    metadata_path = directory / store.METADATA_NAME

    _require(
        metadata_path.is_file() and not metadata_path.is_symlink(),
        "Missing or unsafe release metadata",
    )

    metadata_bytes = metadata_path.read_bytes()

    _require(
        hashlib.sha256(metadata_bytes).hexdigest()
        == pointer["release_metadata_sha256"],
        "Active metadata digest mismatch",
    )

    metadata = json.loads(metadata_bytes)

    _require(
        isinstance(metadata, dict)
        and set(metadata) == set(store.RELEASE_FIELDS)
        and all(
            metadata[key] == pointer[key]
            for key in POINTER_FIELDS
            if key in store.RELEASE_FIELDS
        ),
        "Active release identity mismatch",
    )

    store._verify_release(
        directory,
        metadata,
    )

    return pointer


def _write_active(root, pointer):
    fd, name = tempfile.mkstemp(
        prefix=".active-",
        suffix=".tmp",
        dir=root,
    )

    temporary = Path(name)

    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(json_bytes(pointer))
            stream.flush()
            os.fsync(stream.fileno())

        os.replace(
            temporary,
            root / ACTIVE_NAME,
        )

        store._fsync_directory(root)

    finally:
        temporary.unlink(missing_ok=True)


def activate_certified_release(
    cache_root: Path,
    source_dir: Path,
    manifest_bytes: bytes,
    publication: dict,
    reconciliation: dict,
    *,
    expected_active: str | None,
    delivery_reservation=None,
    cache_predecessor=None,
) -> dict:
    """Certify/store release, then compare-and-swap the active pointer.

    None explicitly means an empty cache. Bootstrap may select any certified
    release; subsequent changes require its certified predecessor identity.
    Identical activation replay verifies and returns without rewriting.
    """

    _require(
        expected_active is None or _hex_id(expected_active, 64),
        "Invalid expected active activation",
    )

    root = Path(cache_root)

    contract = store.store_certified_release(
        root,
        source_dir,
        manifest_bytes,
        publication,
        reconciliation,
    )

    pointer = _pointer(contract)

    # Store obtains this same lock internally and releases it before return.
    # Reacquire for the pointer CAS; never nest the two lock acquisitions.
    with store._publish_lock(root):
        current = _read_active(root)

        from scripts.refresh_delivery_reservation import (
            DeliveryReservation,
            read_reservation,
        )

        reserved = read_reservation(root)
        if reserved is not None or delivery_reservation is not None:
            _require(
                isinstance(delivery_reservation, DeliveryReservation)
                and reserved == delivery_reservation,
                "Cache activation requires matching delivery reservation",
            )
            _require(
                reserved.activation_id == pointer["activation_id"]
                and reserved.predecessor_id == expected_active,
                "Reserved activation identity mismatch",
            )

        from scripts.refresh_state import DeliveryIdentity

        if cache_predecessor is not None:
            _require(
                reserved is not None
                and isinstance(cache_predecessor, DeliveryIdentity)
                and cache_predecessor.activation_id == expected_active,
                "Invalid reserved cache predecessor",
            )

        directory = _release_directory(
            root,
            contract["gold_release_id"],
        )

        store._verify_release(
            directory,
            _release_metadata(contract),
        )

        if current == pointer:
            store._fsync_directory(root)
            return pointer

        current_id = current["activation_id"] if current else None

        _require(
            current_id == expected_active,
            "Stale expected active activation",
        )

        if cache_predecessor is not None:
            _require(
                current is not None
                and DeliveryIdentity.from_active_pointer(current) == cache_predecessor,
                "Pinned cache predecessor mismatch",
            )
        elif current is not None:
            # Legacy callers retain the warehouse-lineage constraint.
            _require(
                publication["previous_active"] == active_identity(current),
                "Certified predecessor mismatch",
            )

        _write_active(
            root,
            pointer,
        )

        return pointer
