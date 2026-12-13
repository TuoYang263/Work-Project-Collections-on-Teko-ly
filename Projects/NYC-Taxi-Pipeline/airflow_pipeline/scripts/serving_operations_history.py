"""R5.4C-2: sanitized historical operational evidence."""

import hashlib
import json

from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

from scripts.serving_cache_contract import (
    validate_certified_release,
)

from scripts.serving_snapshot_integrity import TABLES


MAX_RECORD_BYTES = 1024 * 1024
MAX_RUN_RECORDS = 100

R45E_SUMMARY_SHA256 = (
    "ade5f3eb270b8598dd486fc7d3073b97e"
    "62627bfe5f2581f546a948c05adf7db"
)

KNOWN_DAGS = {
    "nyc_taxi_medallion_delta",
    "nyc_lifecycle_probe",
    "nyc_bronze_s3_smoke",
}

KNOWN_STAGES = {
    "validate_execution_contract",
    "route_execution",
    "ingest_raw_to_s3",
    "bronze_ingest_delta",
    "silver_clean_delta",
    "prepare_gold_release",
    "gold_aggregate_delta",
    "gold_backfill_delta",
    "publish_full_refresh",
    "quality_backfill",
    "harmless_task",
    "OTHER_OR_UNKNOWN",
}


class StrictModel(BaseModel):

    model_config = ConfigDict(extra="forbid")


class HistoricalRun(StrictModel):

    run_ref: str = Field(pattern=r"^[0-9a-f]{64}$")

    dag_id: Literal[
        "nyc_taxi_medallion_delta",
        "nyc_lifecycle_probe",
        "nyc_bronze_s3_smoke",
    ]

    provenance: Literal[
        "OBSERVED_WORKFLOW_RUN",
        "OBSERVED_TEST_RUN",
    ]

    status: Literal["SUCCEEDED", "FAILED"]

    started_at: AwareDatetime
    finished_at: AwareDatetime

    failure_stage: str | None

    @model_validator(mode="after")
    def validate_record(self):

        if self.finished_at < self.started_at:

            raise ValueError("Invalid run chronology")

        if self.status == "SUCCEEDED":

            if self.failure_stage is not None:

                raise ValueError(
                    "Successful run has a failure stage"
                )

        elif self.failure_stage not in KNOWN_STAGES:

            raise ValueError("Invalid failure stage")

        expected = (
            "OBSERVED_WORKFLOW_RUN"
            if self.dag_id == "nyc_taxi_medallion_delta"
            else "OBSERVED_TEST_RUN"
        )

        if self.provenance != expected:

            raise ValueError("Invalid run provenance")

        return self


class PublicationEvent(StrictModel):

    event_type: Literal[
        "PUBLICATION",
        "ROLLBACK",
    ]

    provenance: Literal["HISTORICAL_ACCEPTANCE"]

    gold_release_id: str = Field(
        pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$"
    )

    activation_id: str = Field(
        pattern=r"^[0-9a-f]{64}$"
    )

    publication_status: Literal[
        "PUBLISHED_VERIFIED"
    ]

    reconciliation_status: Literal[
        "RECONCILED"
    ]

    reconciled_table_count: Literal[6]


class DocumentedIncident(StrictModel):

    incident_code: Literal[
        "COPY_PERMISSION_FAILURE",
        "INTERRUPTED_ROLLBACK",
    ]

    provenance: Literal[
        "DOCUMENTED_HISTORICAL_ACCEPTANCE"
    ]

    recovery_status: Literal["RECOVERED"]

    source_document: Literal[
        "nyc_v2_r45e_publication_acceptance.md"
    ]


class OperationsHistory(StrictModel):

    schema_version: Literal[1]

    evidence_mode: Literal[
        "HISTORICAL_SNAPSHOT"
    ]

    generated_at: AwareDatetime

    live_status_available: Literal[False]

    runs: list[HistoricalRun] = Field(
        max_length=MAX_RUN_RECORDS
    )

    publication_events: list[PublicationEvent] = Field(
        min_length=3,
        max_length=3,
    )

    documented_incidents: list[DocumentedIncident] = Field(
        max_length=2
    )


def _read_bytes(path: Path) -> bytes:

    if path.is_symlink() or not path.is_file():

        raise ValueError("Missing or unsafe evidence file")

    with path.open("rb") as stream:

        raw = stream.read(MAX_RECORD_BYTES + 1)

    if len(raw) > MAX_RECORD_BYTES:

        raise ValueError("Evidence file too large")

    return raw


def _read_json(path: Path) -> dict:

    record = json.loads(_read_bytes(path))

    if not isinstance(record, dict):

        raise ValueError("Invalid evidence structure")

    return record


def build_run_history(
    evidence_root: Path,
) -> list[HistoricalRun]:

    root = Path(evidence_root) / "v2"

    if root.is_symlink() or not root.is_dir():

        raise ValueError("Run evidence unavailable")

    records = []

    for file in sorted(root.glob("*.json")):

        record = _read_json(file)

        if (
            type(record.get("schema_version")) is not int
            or record["schema_version"] != 2
        ):

            raise ValueError("Invalid run schema")

        dag_id = record["dag_id"]
        run_id = record["run_id"]

        if dag_id not in KNOWN_DAGS:

            continue

        if not isinstance(run_id, str) or not run_id:

            raise ValueError("Invalid run identity")

        identity = json.dumps(
            [dag_id, run_id],
            ensure_ascii=False,
            separators=(",", ":"),
        )

        run_ref = hashlib.sha256(
            identity.encode("utf-8")
        ).hexdigest()

        if file.name != f"{run_ref}.json":

            raise ValueError("Run evidence identity mismatch")

        status = record["status"]

        # A recorded RUNNING status is not a live check.
        if status == "RUNNING":

            continue

        if status not in {"SUCCEEDED", "FAILED"}:

            raise ValueError("Invalid run status")

        stage = record.get("failure_stage")

        if status == "FAILED":

            if (
                not isinstance(stage, str)
                or stage not in KNOWN_STAGES
            ):

                stage = "OTHER_OR_UNKNOWN"

        records.append(
            HistoricalRun(
                run_ref=run_ref,
                dag_id=dag_id,
                provenance=(
                    "OBSERVED_WORKFLOW_RUN"
                    if dag_id == "nyc_taxi_medallion_delta"
                    else "OBSERVED_TEST_RUN"
                ),
                status=status,
                started_at=record["started_at"],
                finished_at=record["finished_at"],
                failure_stage=stage,
            )
        )

    records.sort(
        key=lambda item: (
            item.finished_at,
            item.run_ref,
        ),
        reverse=True,
    )

    return records[:MAX_RUN_RECORDS]


def build_publication_history(
    evidence_root: Path,
    source_root: Path,
) -> list[PublicationEvent]:

    evidence_root = Path(evidence_root)
    source_root = Path(source_root)

    summary_bytes = _read_bytes(
        evidence_root / "acceptance_summary.json"
    )

    if (
        hashlib.sha256(summary_bytes).hexdigest()
        != R45E_SUMMARY_SHA256
    ):

        raise ValueError(
            "Acceptance summary digest mismatch"
        )

    cases = (
        (
            "A_publication",
            "A_reconciliation",
            "PUBLICATION",
        ),
        (
            "B_publication",
            "B_reconciliation",
            "PUBLICATION",
        ),
        (
            "A_rollback",
            "A_rollback_reconciliation",
            "ROLLBACK",
        ),
    )

    events = []
    previous_active = None

    for publication_name, reconciliation_name, kind in cases:

        publication = _read_json(
            evidence_root / f"{publication_name}.json"
        )

        reconciliation = _read_json(
            evidence_root / f"{reconciliation_name}.json"
        )

        release_id = publication["gold_release_id"]

        # Restrict release paths before opening any files.
        from scripts.serving_snapshot_integrity import (
            RELEASE_PATTERN,
        )

        if (
            not isinstance(release_id, str)
            or not RELEASE_PATTERN.fullmatch(release_id)
        ):

            raise ValueError("Invalid release identity")

        release_dir = source_root / release_id

        manifest = _read_bytes(
            release_dir / "release_manifest.json"
        )

        contract = validate_certified_release(
            source_dir=release_dir,
            manifest_bytes=manifest,
            publication=publication,
            reconciliation=reconciliation,
        )

        if len(contract["tables"]) != len(TABLES):

            raise ValueError("Invalid table inventory")

        if events:

            if publication["previous_active"] != previous_active:

                raise ValueError(
                    "Publication history predecessor mismatch"
                )

        events.append(
            PublicationEvent(
                event_type=kind,
                provenance="HISTORICAL_ACCEPTANCE",
                gold_release_id=contract["gold_release_id"],
                activation_id=contract["activation_id"],
                publication_status="PUBLISHED_VERIFIED",
                reconciliation_status="RECONCILED",
                reconciled_table_count=len(contract["tables"]),
            )
        )

        previous_active = publication["active_release"]

    if len({
        event.activation_id
        for event in events
    }) != 3:

        raise ValueError("Duplicate historical activation")

    if (
        events[0].gold_release_id
        != events[2].gold_release_id
        or events[0].gold_release_id
        == events[1].gold_release_id
    ):

        raise ValueError("Invalid publication rollback sequence")

    return events


def build_operations_history(
    run_evidence_root: Path,
    publication_evidence_root: Path,
    source_root: Path,
) -> OperationsHistory:

    runs = build_run_history(run_evidence_root)

    publications = build_publication_history(
        publication_evidence_root,
        source_root,
    )

    # These are documented historical findings,
    # not independently retrieved journal records.
    incidents = [
        DocumentedIncident(
            incident_code=code,
            provenance="DOCUMENTED_HISTORICAL_ACCEPTANCE",
            recovery_status="RECOVERED",
            source_document=(
                "nyc_v2_r45e_publication_acceptance.md"
            ),
        )
        for code in (
            "COPY_PERMISSION_FAILURE",
            "INTERRUPTED_ROLLBACK",
        )
    ]

    return OperationsHistory(
        schema_version=1,
        evidence_mode="HISTORICAL_SNAPSHOT",
        generated_at=datetime.now(timezone.utc),
        live_status_available=False,
        runs=runs,
        publication_events=publications,
        documented_incidents=incidents,
    )


def load_operations_history(
    snapshot_path: Path,
    *,
    expected_sha256: str,
) -> OperationsHistory:
    """Load one pinned, sanitized historical evidence snapshot."""

    path = Path(snapshot_path)

    if not path.is_absolute():

        raise ValueError(
            "History snapshot path must be absolute"
        )

    if (
        not isinstance(expected_sha256, str)
        or len(expected_sha256) != 64
        or any(
            char not in "0123456789abcdef"
            for char in expected_sha256
        )
    ):

        raise ValueError(
            "Invalid history snapshot digest"
        )

    raw = _read_bytes(path)

    actual_sha256 = hashlib.sha256(
        raw
    ).hexdigest()

    if actual_sha256 != expected_sha256:

        raise ValueError(
            "History snapshot digest mismatch"
        )

    return OperationsHistory.model_validate_json(
        raw
    )
