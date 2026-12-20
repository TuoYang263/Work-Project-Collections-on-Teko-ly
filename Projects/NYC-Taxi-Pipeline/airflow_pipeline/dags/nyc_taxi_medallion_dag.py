"""NYC V2 medallion DAG: S3 raw input through validated Delta Gold.

Serving is not part of this DAG yet. The legacy GCP pipeline remains separate.
"""

import os
import sys

from datetime import datetime, timedelta

from airflow import DAG
from airflow.exceptions import AirflowFailException
from airflow.operators.python import (
    BranchPythonOperator,
    PythonOperator,
)

# Ensure project root & scripts/ are importable
DAG_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(DAG_DIR, os.pardir))
SCRIPTS_DIR = os.path.join(PROJECT_ROOT, "scripts")

for p in [SCRIPTS_DIR, PROJECT_ROOT]:
    if p not in sys.path:
        sys.path.append(p)

# Project imports must come AFTER sys.path setup.
from scripts import config as project_config
from scripts.execution_contract import (
    build_current_execution_contract,
)
from scripts.pipeline_runner import submit_stage
from scripts.airflow_raw_ingestion import run_raw_ingestion
from scripts.run_lifecycle import (
    start_pipeline_run,
    mark_pipeline_success,
    mark_pipeline_failure,
)
from scripts.gold_release_plan import build_gold_release_spec
from scripts.refresh_execution import (
    CONF_KEY,
    bound_pending,
    rolling_contract,
    check_inputs,
    capture_published_lineage,
    automatic_receipt,
    read_reserved_pending,
)
from scripts.refresh_state_store import RefreshStateStore, RefreshStateConflict
from scripts.refresh_authorization import require_runtime_authorization
from scripts.refresh_state import ExecutionBinding, ExecutionOwner
from scripts.refresh_ownership import (
    WRITE_POOL,
    admit_manual,
    require_write_owner,
    release_manual_success,
)
from scripts.refresh_ssh_transport import SSHTransport

from scripts import get_logger  # or scripts.logger, both ok

logger = get_logger("nyc_taxi_medallion_dag")

default_args = {
    "owner": "airflow",
    "start_date": datetime(2024, 1, 1),
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
    "email_on_failure": False,
    "email_on_retry": False,
}


def validate_execution_contract(**context):
    dag_run = context.get("dag_run")

    dag_run_conf = dict(dag_run.conf or {}) if dag_run is not None else {}

    if CONF_KEY in dag_run_conf:
        contract = rolling_contract(_pending_for_run(dag_run))
    else:
        contract = build_current_execution_contract(
            settings=project_config.SETTINGS,
            dag_run_conf=dag_run_conf,
        )
        # Lazy transport construction: no SSH for a known conflict or first run.
        admit_manual(
            RefreshStateStore(),
            dag_run,
            acknowledge=lambda committed: SSHTransport.from_environment().acknowledge(
                committed
            ),
        )

    airflow_run_id = dag_run.run_id if dag_run is not None else "<no-dag-run>"

    logger.info(f"[CONTROL] airflow_run_id={airflow_run_id}")

    logger.info(f"[CONTROL] execution_contract={contract}")

    start_pipeline_run(
        context,
        contract,
    )

    return contract


def _pending_for_run(dag_run):
    return bound_pending(
        RefreshStateStore(),
        dag_id=dag_run.dag_id,
        run_id=dag_run.run_id,
        conf=dict(dag_run.conf or {}),
        automatic_check=require_runtime_authorization,
    )


def _automatic_stage_kwargs(store, pending, context):
    if pending is None:
        return {}
    state = store.load()
    if state.pending != pending:
        raise RefreshStateConflict("Refresh reservation changed before subprocess")
    receipt = automatic_receipt(state, pending)
    if receipt is None:
        return {}
    # A worker can die before reaping a detached Spark process. Airflow retry
    # or task clear is not evidence that the earlier writer has stopped.
    ti = context.get("ti") or context.get("task_instance")
    if ti is None or ti.try_number != 1:
        raise AirflowFailException(
            "Automatic stage retry requires reconciled quiescence"
        )
    return {"automatic_authorization": receipt}


def resolve_raw_inputs(execution_contract, **context):
    dag_run = context["dag_run"]
    pending = require_write_owner(RefreshStateStore(), dag_run, execution_contract)
    if pending is None:
        return run_raw_ingestion(execution_contract=execution_contract)
    # Controlled refresh reads the already pinned immutable S3 revisions.
    # No legacy ingestion, mutable latest-object lookup or arbitrary overrides.
    return check_inputs(pending, execution_contract)


def execute_bronze(execution_contract, raw_references, **context):
    dag_run = context["dag_run"]
    store = RefreshStateStore()
    pending = require_write_owner(store, dag_run, execution_contract)
    if pending is not None:
        if raw_references is None:
            raise ValueError("Missing controlled raw inputs")
        check_inputs(pending, execution_contract, raw_references)
    submit_stage(
        stage="bronze",
        execution_contract=execution_contract,
        raw_references=raw_references,
        **_automatic_stage_kwargs(store, pending, context),
    )
    # Only a successfully completed Bronze subprocess can return these inputs.
    return raw_references


def execute_publish(execution_contract, release_spec, bronze_references, **context):
    dag_run = context["dag_run"]
    store = RefreshStateStore()
    pending = require_write_owner(store, dag_run, execution_contract)
    if pending is not None:
        if bronze_references is None:
            raise ValueError("Missing controlled Bronze evidence")
        check_inputs(pending, execution_contract, bronze_references)
        if release_spec != build_gold_release_spec(
            dag_id=dag_run.dag_id,
            run_id=dag_run.run_id,
            base_dir=project_config.BASE_DIR,
        ):
            raise ValueError("Gold release specification differs from bound run")
    submit_stage(
        stage="publish",
        execution_contract=execution_contract,
        release_spec=release_spec,
        **_automatic_stage_kwargs(store, pending, context),
    )
    if pending is not None:
        # Recording a completed side effect is not authorization for new work.
        if (
            read_reserved_pending(
                store,
                dag_id=dag_run.dag_id,
                run_id=dag_run.run_id,
                conf=dict(dag_run.conf or {}),
            )
            != pending
        ):
            raise ValueError("Refresh reservation changed during publish")
        capture_published_lineage(
            pending,
            execution_contract=execution_contract,
            bronze_references=bronze_references,
            release_spec=release_spec,
            base_dir=project_config.BASE_DIR,
        )


def execute_owned_stage(stage, execution_contract, release_spec=None, **context):
    store = RefreshStateStore()
    pending = require_write_owner(store, context["dag_run"], execution_contract)
    submit_stage(
        stage=stage,
        execution_contract=execution_contract,
        release_spec=release_spec,
        **_automatic_stage_kwargs(store, pending, context),
    )


def route_execution(
    execution_contract: dict,
    **_,
):
    mode = execution_contract.get("mode")
    write_scope = execution_contract.get("write_scope")

    if mode == "CONFIGURED_FULL_REFRESH":
        if write_scope != "FULL_TABLE_OVERWRITE":
            raise ValueError(
                "CONFIGURED_FULL_REFRESH requires " "write_scope='FULL_TABLE_OVERWRITE'"
            )

        return "ingest_raw_to_s3"

    if mode == "BACKFILL":
        execution_scope = execution_contract.get("execution_scope")

        if execution_scope != "GOLD_ONLY":
            raise ValueError(
                "BACKFILL currently supports only " "execution_scope='GOLD_ONLY'"
            )

        if write_scope != "WINDOW_REPLACE":
            raise ValueError(
                "GOLD_ONLY backfill requires " "write_scope='WINDOW_REPLACE'"
            )

        return "gold_backfill_delta"

    raise ValueError(f"Unsupported execution mode: {mode!r}")


def prepare_gold_release(**context):
    dag_run = context.get("dag_run")

    if dag_run is None:
        raise ValueError("Gold release requires an Airflow DAG run")

    return build_gold_release_spec(
        dag_id=dag_run.dag_id,
        run_id=dag_run.run_id,
        base_dir=project_config.BASE_DIR,
    )


def on_pipeline_success(context):
    mark_pipeline_success(context)
    dag_run = context["dag_run"]
    if CONF_KEY not in (dag_run.conf or {}):
        # If the callback is interrupted, the same evidence-checking release
        # can be retried after the authoritative success is visible.
        store = RefreshStateStore()
        binding = ExecutionBinding(dag_run.dag_id, dag_run.run_id)
        if store.load().effective_owner == ExecutionOwner.manual(binding):
            release_manual_success(store, binding)


def on_pipeline_failure(context):
    try:
        mark_pipeline_failure(context)

    except FileNotFoundError:
        logger.error(
            "[CONTROL] Run evidence missing. "
            "Execution may have failed before "
            "evidence creation.",
            exc_info=True,
        )


with DAG(
    dag_id="nyc_taxi_medallion_delta",
    on_success_callback=on_pipeline_success,
    on_failure_callback=on_pipeline_failure,
    default_args=default_args,
    description="NYC V2 manual configured or reserved rolling refresh; Delta Gold",
    schedule_interval=None,  # manual trigger for now
    catchup=False,
    max_active_runs=1,
    tags=["nyc_taxi", "delta", "medallion"],
) as dag:
    execution_contract = PythonOperator(
        task_id="validate_execution_contract",
        python_callable=validate_execution_contract,
        retries=0,
    )

    route = BranchPythonOperator(
        task_id="route_execution",
        python_callable=route_execution,
        op_kwargs={
            "execution_contract": execution_contract.output,
        },
        retries=0,
    )

    raw_ingestion = PythonOperator(
        task_id="ingest_raw_to_s3",
        python_callable=resolve_raw_inputs,
        pool=WRITE_POOL,
        op_kwargs={
            "execution_contract": execution_contract.output,
        },
    )

    gold_backfill = PythonOperator(
        task_id="gold_backfill_delta",
        python_callable=execute_owned_stage,
        pool=WRITE_POOL,
        op_kwargs={
            "stage": "gold",
            "execution_contract": execution_contract.output,
        },
    )

    bronze = PythonOperator(
        task_id="bronze_ingest_delta",
        python_callable=execute_bronze,
        pool=WRITE_POOL,
        op_kwargs={
            "execution_contract": execution_contract.output,
            "raw_references": raw_ingestion.output,
        },
    )

    silver = PythonOperator(
        task_id="silver_clean_delta",
        python_callable=execute_owned_stage,
        pool=WRITE_POOL,
        op_kwargs={
            "stage": "silver",
            "execution_contract": execution_contract.output,
        },
    )

    release_spec = PythonOperator(
        task_id="prepare_gold_release",
        python_callable=prepare_gold_release,
        retries=0,
    )

    gold = PythonOperator(
        task_id="gold_aggregate_delta",
        python_callable=execute_owned_stage,
        pool=WRITE_POOL,
        op_kwargs={
            "stage": "gold",
            "execution_contract": execution_contract.output,
            "release_spec": release_spec.output,
        },
        retries=0,
    )

    publish_full_refresh = PythonOperator(
        task_id="publish_full_refresh",
        python_callable=execute_publish,
        pool=WRITE_POOL,
        op_kwargs={
            "execution_contract": execution_contract.output,
            "release_spec": release_spec.output,
            "bronze_references": bronze.output,
        },
        retries=0,
    )

    quality_backfill = PythonOperator(
        task_id="quality_backfill",
        python_callable=execute_owned_stage,
        pool=WRITE_POOL,
        op_kwargs={
            "stage": "quality",
            "execution_contract": execution_contract.output,
        },
    )

    execution_contract >> route

    # Full refresh: publish validated local Gold and record controlled lineage.
    route >> raw_ingestion >> bronze
    bronze >> silver >> release_spec >> gold
    gold >> publish_full_refresh

    # Gold-only Backfill
    route >> gold_backfill
    gold_backfill >> quality_backfill
