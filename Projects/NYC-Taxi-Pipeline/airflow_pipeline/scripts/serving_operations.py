"""R5.4C-1: read-only operational release evidence."""

from pathlib import Path

from scripts.serving_api import _build_response
from scripts.serving_cache_reader import pin_active_release
from scripts.serving_mobility import _validate_activation
from scripts.serving_snapshot_integrity import TABLES


def get_operations_summary(
    cache_root: Path,
    *,
    expected_activation_id: str | None = None,
) -> dict:
    """Return operational evidence for one pinned certified activation.

    Certification describes historical release evidence.
    It does not establish current Airflow or Redshift availability.
    """

    pinned = pin_active_release(cache_root)

    _validate_activation(
        pinned,
        expected_activation_id,
    )

    tables = []

    for name in TABLES:

        metadata = pinned.table_metadata(name)

        tables.append(
            {
                "table_name": name,
                "row_count": metadata["row_count"],
                "file_count": len(metadata["files"]),
            }
        )

    data = {
        "evidence_source": "CERTIFIED_CACHE",
        "cache_integrity": "VERIFIED",
        "publication_status": "VERIFIED_AT_CERTIFICATION",
        "reconciliation_status": "VERIFIED_AT_CERTIFICATION",
        "quality_gate_status": "NOT_AVAILABLE",
        "pipeline_status": "UNKNOWN",
        "live_status_available": False,
        "table_count": len(tables),
        "file_count": sum(
            table["file_count"]
            for table in tables
        ),
        "total_row_count": sum(
            table["row_count"]
            for table in tables
        ),
        "tables": tables,
    }

    return _build_response(
        pinned,
        data,
    )