"""R5.3A: pin one verified activation to an immutable local release."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from scripts import serving_cache_activation as activation
from scripts import serving_cache_store as store
from scripts.serving_snapshot_integrity import TABLES, json_bytes


@dataclass(frozen=True)
class PinnedRelease:
    """One read session; no further lookup of the active pointer."""

    directory: Path
    _identity_bytes: bytes
    _metadata_bytes: bytes

    @property
    def identity(self) -> dict:
        return json.loads(self._identity_bytes)

    def table_metadata(self, name: str) -> dict:
        if name not in TABLES:
            raise ValueError(f"Unknown serving table: {name}")

        return json.loads(self._metadata_bytes)["tables"][name]

    def parquet_files(self, name: str) -> tuple[Path, ...]:
        table = self.table_metadata(name)

        return tuple(
            self.directory / name / item["name"]
            for item in table["files"]
        )


def pin_active_release(cache_root: Path) -> PinnedRelease:
    """Validate the active pointer and pin its exact release and inventory.

    Published releases are immutable and must be retained for open readers.
    No cloud calls, writes, or fallback to another release are performed.
    """
    root = Path(cache_root)

    if not root.is_dir() or root.is_symlink():
        raise ValueError("Missing or unsafe cache root")

    root = root.resolve(strict=True)
    pointer = activation._read_active(root)

    if pointer is None:
        raise ValueError("No active certified release")

    directory = activation._release_directory(
        root, pointer["gold_release_id"]
    )
    metadata_path = directory / store.METADATA_NAME

    if not metadata_path.is_file() or metadata_path.is_symlink():
        raise ValueError("Missing or unsafe release metadata")

    metadata_bytes = metadata_path.read_bytes()

    if (
        hashlib.sha256(metadata_bytes).hexdigest()
        != pointer["release_metadata_sha256"]
    ):
        raise ValueError("Pinned release metadata digest mismatch")

    return PinnedRelease(directory, json_bytes(pointer), metadata_bytes)
