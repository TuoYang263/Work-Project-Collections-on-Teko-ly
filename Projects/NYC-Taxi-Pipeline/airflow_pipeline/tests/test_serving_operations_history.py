"""R5.4C-2: historical operational evidence tests."""

import json

import pytest

from test_run_evidence import _contract

from scripts.run_evidence import (
    start_run_evidence,
    finalize_run_evidence,
)

from scripts.serving_operations_history import (
    build_run_history,
    build_publication_history,
)


DAG_ID = "nyc_taxi_medallion_delta"


def create_run(
    root,
    run_id,
    *,
    dag_id=DAG_ID,
    status="FAILED",
    failure_stage="bronze_ingest_delta",
):

    start_run_evidence(
        run_id,
        _contract(),
        directory=root,
        dag_id=dag_id,
        started_at="2026-10-10T10:00:00+00:00",
    )

    if status != "RUNNING":

        finalize_run_evidence(
            run_id,
            status,
            directory=root,
            dag_id=dag_id,
            failure_stage=(
                failure_stage
                if status == "FAILED"
                else None
            ),
            finished_at="2026-10-10T10:05:00+00:00",
        )


def test_failed_run_projection(tmp_path):

    create_run(
        tmp_path,
        "private-run-id",
    )

    records = build_run_history(tmp_path)

    assert len(records) == 1

    record = records[0]

    assert record.status == "FAILED"

    assert record.failure_stage == "bronze_ingest_delta"

    assert record.provenance == "OBSERVED_WORKFLOW_RUN"

    assert len(record.run_ref) == 64

    assert "private-run-id" not in record.model_dump_json()


def test_successful_run(tmp_path):

    create_run(
        tmp_path,
        "success",
        status="SUCCEEDED",
    )

    record = build_run_history(tmp_path)[0]

    assert record.status == "SUCCEEDED"

    assert record.failure_stage is None


def test_probe_provenance(tmp_path):

    create_run(
        tmp_path,
        "probe-failure",
        dag_id="nyc_lifecycle_probe",
        failure_stage="harmless_task",
    )

    record = build_run_history(tmp_path)[0]

    assert record.provenance == "OBSERVED_TEST_RUN"

    assert record.failure_stage == "harmless_task"


def test_excludes_nonterminal_runs(tmp_path):

    create_run(
        tmp_path,
        "still-running",
        status="RUNNING",
    )

    assert build_run_history(tmp_path) == []


def test_unknown_failure_stage_is_sanitized(tmp_path):

    create_run(
        tmp_path,
        "unknown-failure",
        failure_stage="private-error-containing-secret",
    )

    record = build_run_history(tmp_path)[0]

    assert record.failure_stage == "OTHER_OR_UNKNOWN"

    assert (
        "private-error-containing-secret"
        not in record.model_dump_json()
    )


def test_identity_conflict_rejected(tmp_path):

    create_run(
        tmp_path,
        "original-run",
    )

    path = next(
        (tmp_path / "v2").glob("*.json")
    )

    record = json.loads(path.read_bytes())

    record["run_id"] = "modified-run"

    path.write_text(json.dumps(record))

    with pytest.raises(
        ValueError,
        match="identity mismatch",
    ):

        build_run_history(tmp_path)


def test_missing_run_evidence(tmp_path):

    with pytest.raises(
        ValueError,
        match="Run evidence unavailable",
    ):

        build_run_history(tmp_path)


def test_tampered_acceptance_summary(tmp_path):

    summary = tmp_path / "acceptance_summary.json"

    summary.write_text(
        '{"status": "modified"}'
    )

    with pytest.raises(
        ValueError,
        match="digest mismatch",
    ):

        build_publication_history(
            tmp_path,
            tmp_path,
        )