from __future__ import annotations

import argparse
import importlib
import json
import logging
import os
import signal
import time
import subprocess
import sys

from pathlib import Path
from typing import Any, Mapping

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOGGER = logging.getLogger(__name__)

STAGE_FUNCTIONS = {
    "bronze": "bronze_task",
    "silver": "silver_task",
    "gold": "gold_task",
    "quality": "quality_task",
    "publish": "publish_gold_task",
    "export": "export_bq_all_task",
}


def validate_stage(stage: str) -> None:
    if stage not in STAGE_FUNCTIONS:
        raise ValueError(f"Unsupported pipeline stage: {stage}")


def validate_release_spec(
    stage: str,
    release_spec: Mapping[str, Any] | None,
) -> None:
    if release_spec is not None:
        if stage not in {"gold", "publish"}:
            raise ValueError("Release specification supports gold/publish only")

        if not isinstance(release_spec, Mapping):
            raise ValueError("release_spec must be an object")

        required = {
            "release_id",
            "candidate_root",
            "active_manifest",
        }

        if set(release_spec) != required or any(
            not isinstance(release_spec[key], str) or not release_spec[key].strip()
            for key in required
        ):
            raise ValueError("Invalid release specification")

    if stage == "publish" and release_spec is None:
        raise ValueError("publish requires release_spec")


def submit_stage(
    stage: str,
    execution_contract: Mapping[str, Any],
    raw_references: list[dict] | None = None,
    release_spec: Mapping[str, Any] | None = None,
    automatic_authorization=None,
) -> None:
    """Airflow entry point; Spark runs in a child process."""

    validate_stage(stage)
    validate_release_spec(stage, release_spec)

    command = [
        sys.executable,
        "-m",
        "scripts.pipeline_runner",
        stage,
        "--execution-contract-json",
        json.dumps(
            dict(execution_contract),
            sort_keys=True,
            separators=(",", ":"),
        ),
    ]

    if raw_references is not None:
        if stage != "bronze":
            raise ValueError("Raw references are supported only for Bronze")

        command.extend(
            [
                "--raw-references-json",
                json.dumps(
                    raw_references,
                    sort_keys=True,
                    separators=(",", ":"),
                ),
            ]
        )

    if release_spec is not None:
        command.extend(
            [
                "--release-spec-json",
                json.dumps(
                    dict(release_spec),
                    sort_keys=True,
                    separators=(",", ":"),
                ),
            ]
        )

    LOGGER.info("Submitting pipeline stage=%s", stage)

    if automatic_authorization is None:
        subprocess.run(command, cwd=str(PROJECT_ROOT), check=True)
    else:
        command.extend(
            [
                "--automatic-candidate-id",
                automatic_authorization.candidate_id,
                "--automatic-run-id",
                automatic_authorization.run_id,
            ]
        )
        from scripts.refresh_execution import DAG_ID
        from scripts.run_evidence import start_supervised_stage, record_supervised_exit

        run_id = automatic_authorization.run_id
        start_supervised_stage(run_id, DAG_ID, stage)
        _run_before_deadline(
            command,
            automatic_authorization.expires_at,
            on_quiescent=lambda succeeded: record_supervised_exit(
                run_id, DAG_ID, stage, succeeded=succeeded
            ),
        )


def _wait_group_exit(pgid, *, timeout=10):
    """Observe absence in the current process namespace after the leader is reaped.

    This is not a host-wide check, nor proof that external systems stopped.
    If the group remains (including zombies or permission ambiguity), do not
    record an exit or proceed to the next stage.
    """
    deadline = time.monotonic() + timeout
    while True:
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return
        if time.monotonic() >= deadline:
            raise RuntimeError("Automatic ETL process group not quiescent")
        time.sleep(0.1)


def _run_before_deadline(command, expires_at, *, on_quiescent=None):
    """Bound a local Spark process group; retain ownership on ambiguity."""
    if time.time() >= expires_at:
        raise TimeoutError("Automatic ETL deadline expired before subprocess")
    process = subprocess.Popen(command, cwd=str(PROJECT_ROOT), start_new_session=True)
    try:
        remaining = expires_at - time.time()
        if remaining <= 0:
            raise TimeoutError("Automatic ETL deadline expired during subprocess start")
        code = process.wait(timeout=remaining)
    except BaseException:
        # Reap the supervised group, not arbitrary process IDs from disk.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=10)
        _wait_group_exit(process.pid)
        if on_quiescent is not None:
            on_quiescent(False)
        raise
    _wait_group_exit(process.pid)
    if on_quiescent is not None:
        on_quiescent(code == 0)
    if code:
        raise subprocess.CalledProcessError(code, command)


def execute_stage(
    stage: str,
    execution_contract: Mapping[str, Any],
    raw_references: list[dict] | None = None,
    release_spec: Mapping[str, Any] | None = None,
    automatic_candidate_id=None,
    automatic_run_id=None,
) -> None:
    """Child process: revalidate automatic execution before importing compute."""

    validate_stage(stage)
    validate_release_spec(stage, release_spec)

    aws = None
    if automatic_candidate_id is not None or automatic_run_id is not None:
        from types import SimpleNamespace
        from scripts.refresh_authorization import (
            runtime_aws_session,
            require_runtime_authorization,
        )
        from scripts.refresh_execution import (
            DAG_ID,
            CONF_KEY,
            automatic_receipt,
            check_inputs,
        )
        from scripts.refresh_ownership import require_write_owner
        from scripts.refresh_state_store import RefreshStateStore
        from scripts.refresh_state import RefreshStateError
        from scripts.gold_release_plan import build_gold_release_spec

        if not automatic_candidate_id or not automatic_run_id:
            raise RefreshStateError("Incomplete automatic subprocess identity")
        if stage not in {"bronze", "silver", "gold", "publish"}:
            raise RefreshStateError("Stage is outside automatic ETL scope")
        store = RefreshStateStore()
        state = store.load()
        receipt = automatic_receipt(state, state.pending)
        if (
            receipt is None
            or receipt.candidate_id != automatic_candidate_id
            or receipt.run_id != automatic_run_id
        ):
            raise RefreshStateError("No matching automatic subprocess reservation")

        aws = runtime_aws_session()

        def gate(checked_store, *, candidate_id, run_id):
            return require_runtime_authorization(
                checked_store,
                candidate_id=candidate_id,
                run_id=run_id,
                aws_session=aws,
            )

        pending = require_write_owner(
            store,
            SimpleNamespace(
                dag_id=DAG_ID,
                run_id=automatic_run_id,
                conf={CONF_KEY: automatic_candidate_id},
            ),
            execution_contract,
            automatic_check=gate,
        )
        if stage == "bronze":
            if raw_references is None:
                raise RefreshStateError("Automatic Bronze requires raw pins")
            check_inputs(pending, execution_contract, raw_references)
        if stage in {"gold", "publish"} and release_spec != build_gold_release_spec(
            dag_id=DAG_ID, run_id=automatic_run_id, base_dir=str(PROJECT_ROOT)
        ):
            raise RefreshStateError("Automatic Gold release does not match bound run")

    pipeline = importlib.import_module("scripts.delta_medallion_pipeline")

    task = getattr(
        pipeline,
        STAGE_FUNCTIONS[stage],
    )

    task_kwargs = {
        "execution_contract": dict(execution_contract),
    }

    if raw_references is not None:
        if stage != "bronze":
            raise ValueError("Raw references are supported only for Bronze")
        task_kwargs["raw_references"] = raw_references

    if release_spec is not None:
        task_kwargs["release_spec"] = dict(release_spec)

    if aws is not None:
        # Importing Spark can take time. Recheck after import, immediately
        # before running the actual stage, using the same session.
        gate(store, candidate_id=automatic_candidate_id, run_id=automatic_run_id)

    if aws is not None and stage == "bronze":
        # Verify the exact session used by the actual S3 reader, not merely
        # a different STS session in the parent worker.
        client = aws.client("s3", region_name="eu-central-1")
        try:
            task(s3_client=client, **task_kwargs)
        finally:
            client.close()
    else:
        task(**task_kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(description="NYC Taxi pipeline stage runner")

    parser.add_argument(
        "stage",
        choices=tuple(STAGE_FUNCTIONS),
    )
    parser.add_argument(
        "--execution-contract-json",
        required=True,
    )
    parser.add_argument(
        "--raw-references-json",
        default=None,
    )
    parser.add_argument(
        "--release-spec-json",
        default=None,
    )

    parser.add_argument("--automatic-candidate-id")
    parser.add_argument("--automatic-run-id")
    args = parser.parse_args()

    execution_contract = json.loads(args.execution_contract_json)

    if not isinstance(execution_contract, dict):
        raise ValueError("Execution contract must be a JSON object")

    kwargs = {}

    if args.raw_references_json is not None:
        raw_references = json.loads(args.raw_references_json)

        if (
            not isinstance(raw_references, list)
            or not raw_references
            or any(not isinstance(ref, dict) for ref in raw_references)
        ):
            raise ValueError("Raw references must be a non-empty list of objects")

        kwargs["raw_references"] = raw_references

    if args.release_spec_json is not None:
        release_spec = json.loads(args.release_spec_json)

        validate_release_spec(
            args.stage,
            release_spec,
        )
        kwargs["release_spec"] = release_spec

    if args.automatic_candidate_id is not None or args.automatic_run_id is not None:
        kwargs.update(
            automatic_candidate_id=args.automatic_candidate_id,
            automatic_run_id=args.automatic_run_id,
        )
    execute_stage(
        args.stage,
        execution_contract,
        **kwargs,
    )


if __name__ == "__main__":
    main()
