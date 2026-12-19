"""Pure, version-pinned identity of a production raw revision."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

DEFAULT_PREFIX = "raw/nyc_tlc/yellow/revisions"


def build_revision_key(
    data_month: str, sha256: str, *, prefix: str = DEFAULT_PREFIX
) -> str:
    """The writer/reader validate the permitted prefix at their entry points."""
    if (
        not isinstance(data_month, str)
        or not re.fullmatch(r"[0-9]{4}-(0[1-9]|1[0-2])", data_month)
        or int(data_month[:4]) < 2009
    ):
        raise ValueError("Invalid raw revision month")
    if not isinstance(sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", sha256):
        raise ValueError("Invalid raw revision SHA-256")
    return f"{prefix}/{data_month[:4]}/{data_month[5:]}/{sha256}.parquet"


@dataclass(frozen=True)
class RawRevisionReference:
    data_month: str
    bucket: str
    sha256: str
    raw_key: str
    raw_version_id: str
    manifest_key: str
    manifest_version_id: str

    def __post_init__(self) -> None:
        key = build_revision_key(self.data_month, self.sha256)
        if self.raw_key != key or self.manifest_key != f"{key}.manifest.json":
            raise ValueError("Expected production revision object and manifest keys")
        if (
            not isinstance(self.bucket, str)
            or not self.bucket.strip()
            or self.bucket != self.bucket.strip()
        ):
            raise ValueError("Invalid raw bucket")
        for value in (self.raw_version_id, self.manifest_version_id):
            if (
                not isinstance(value, str)
                or not value.strip()
                or value.strip() == "null"
                or value != value.strip()
            ):
                raise ValueError("Exact non-null S3 version IDs required")

    @classmethod
    def from_ingestion_result(cls, result: dict) -> RawRevisionReference:
        """Extract identity from ingest_revision's verified result, omitting statuses.

        This validates shape, not remote ownership or object availability.
        """
        if not isinstance(result, dict):
            raise ValueError("Invalid raw ingestion result")
        try:
            return cls(**{name: result[name] for name in cls.__dataclass_fields__})
        except KeyError as exc:
            raise ValueError("Incomplete raw ingestion result") from exc

    def as_reader_reference(self) -> dict:
        return asdict(self)
