"""R5.2B: persistent immutable serving cache on a local linux filesystem."""

import fcntl
import os
import shutil
import tempfile

from contextlib import contextmanager
from pathlib import Path

from scripts.serving_cache_contract import validate_certified_release
from scripts.serving_snapshot_integrity import (
    TABLES,
    json_bytes,
    scan_parts,
)

METADATA_NAME = "release_metadata.json"

RELEASE_FIELDS = (
    "schema_version",
    "gold_release_id",
    "manifest_sha256",
    "plan_sha256",
    "logical_window",
    "tables",
)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _ensure_directory(path):
    path.mkdir(parents=True, exist_ok=True)

    _require(
        path.is_dir() and not path.is_symlink(),
        f"Unsafe cache directory: {path.name}",
    )


def _fsync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)

    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextmanager
def _publish_lock(root, *, blocking=True):
    # Keep the lock file: removing it can create
    # two independently locked inodes.
    _ensure_directory(root)

    fd = os.open(
        root / ".publish.lock",
        os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW,
        0o600,
    )

    with os.fdopen(fd, "a+b") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))

        try:
            yield
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _copy_part(source, destination):
    with (
        source.open("rb") as src,
        destination.open("xb") as dst,
    ):
        shutil.copyfileobj(
            src,
            dst,
            length=1024 * 1024,
        )

        dst.flush()
        os.fsync(dst.fileno())


def _verify_release(directory, metadata):
    _require(
        directory.is_dir() and not directory.is_symlink(),
        "Unsafe cached release directory",
    )

    metadata_path = directory / METADATA_NAME

    _require(
        metadata_path.is_file()
        and not metadata_path.is_symlink(),
        "Missing or unsafe cached release metadata",
    )

    _require(
        metadata_path.read_bytes() == json_bytes(metadata),
        "Cached release metadata mismatch",
    )

    for name in TABLES:
        _require(
            scan_parts(directory, name)
            == metadata["tables"][name]["files"],
            f"Cached Parquet inventory mismatch: {name}",
        )


def store_certified_release(
    cache_root: Path,
    source_dir: Path,
    manifest_bytes: bytes,
    publication: dict,
    reconciliation: dict,
) -> dict:
    """Store a certified release and return its verified activation contract.

    This operation never changes active.json.
    """

    contract = validate_certified_release(
        source_dir,
        manifest_bytes,
        publication,
        reconciliation,
    )

    metadata = {
        key: contract[key]
        for key in RELEASE_FIELDS
    }

    cache_root = Path(cache_root)
    source_dir = Path(source_dir)

    releases = cache_root / "releases"
    staging = cache_root / "staging"

    target = releases / contract["gold_release_id"]

    with _publish_lock(cache_root):
        _ensure_directory(releases)
        _ensure_directory(staging)

        _fsync_directory(cache_root)

        if target.exists() or target.is_symlink():
            _verify_release(target, metadata)
            _fsync_directory(releases)
            _fsync_directory(staging)
            return contract

        with tempfile.TemporaryDirectory(
            prefix="release-",
            dir=staging,
        ) as temp_dir:
            stage = Path(temp_dir)

            for name in TABLES:
                directory = stage / name
                directory.mkdir()

                for item in metadata["tables"][name]["files"]:
                    source = source_dir / name / item["name"]

                    _require(
                        source.is_file() and not source.is_symlink(),
                        "Missing or unsafe source Parquet part",
                    )

                    _copy_part(
                        source,
                        directory / item["name"],
                    )

                _fsync_directory(directory)

            with (stage / METADATA_NAME).open("xb") as handle:
                handle.write(json_bytes(metadata))
                handle.flush()
                os.fsync(handle.fileno())

            # Check the copied bytes before making the release visible.
            _verify_release(stage, metadata)
            _fsync_directory(stage)

            os.rename(stage, target)
            _fsync_directory(releases)
            _fsync_directory(staging)

        return contract
