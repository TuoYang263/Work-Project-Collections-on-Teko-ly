"""Daily source discovery; policy-bound automatic ETL is opt-in."""

import sys
from pathlib import Path
from datetime import timedelta

import pendulum
import requests

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.sensors.python import PythonSensor

PROJECT_ROOT = Path(__file__).resolve().parents[1]

for path in (PROJECT_ROOT / "scripts", PROJECT_ROOT):
    if str(path) not in sys.path:
        sys.path.append(str(path))


from scripts.refresh_discovery import run_discovery
from scripts.refresh_state_store import RefreshStateStore
from scripts.refresh_runtime import prepare_and_trigger, monitor_child
from scripts.refresh_runtime_preflight import before_new_candidate
from scripts.refresh_completion import recovery_request, certify_refresh, finish_refresh
from scripts.refresh_ownership import WRITE_POOL
from scripts.c4_admission import require_cloud_interval
from scripts.refresh_ssh_transport import SSHTransport
from scripts import get_logger

logger = get_logger("nyc_taxi_refresh_discovery")


def execute_discovery(**context):
    interval_start = context["data_interval_start"]
    require_cloud_interval(context.get("dag_run"), context.get("data_interval_end"))

    # Weekly safety verification on Monday (UTC).
    force_verification = interval_start.in_timezone("UTC").weekday() == 0

    def admit_new_candidate():
        require_cloud_interval(context.get("dag_run"), context.get("data_interval_end"))
        before_new_candidate()

    transport = SSHTransport.from_environment()
    with requests.Session() as session:
        outcome = run_discovery(
            RefreshStateStore(),
            session,
            acknowledge=transport.acknowledge,
            observe=transport.observe,
            force_content_verification=force_verification,
            before_new_candidate=admit_new_candidate,
        )

    result = {
        "action": outcome.action.value,
        "candidate_id": outcome.candidate_id,
        "state_revision": outcome.state_revision,
        "force_content_verification": force_verification,
    }

    logger.info("[DISCOVERY] %s", result)

    return result


def execute_automatic_etl(discovery):
    store = RefreshStateStore()
    result = recovery_request(store, discovery)
    if result is None:
        result = prepare_and_trigger(store, discovery)
    logger.info("[REFRESH] %s", result)
    return result


def observe_automatic_etl(result):
    if result["action"] == "RECOVER_PUBLICATION":
        return True
    return monitor_child(RefreshStateStore(), result)


def execute_publication(**context):
    result = context["ti"].xcom_pull(task_ids="prepare_and_trigger_etl")
    if result is None:
        raise RuntimeError("Missing automatic refresh result")
    return certify_refresh(RefreshStateStore(), result)


def execute_completion(**context):
    ti = context["ti"]
    dag_run = context["dag_run"]
    upstream_ok = all(
        (task := dag_run.get_task_instance(task_id)) is not None
        and task.state == "success"
        for task_id in (
            "discover_refresh_candidate",
            "prepare_and_trigger_etl",
            "monitor_etl",
            "certify_redshift_publication",
        )
    )
    return finish_refresh(
        RefreshStateStore(),
        ti.xcom_pull(task_ids="prepare_and_trigger_etl"),
        upstream_ok=upstream_ok,
    )


with DAG(
    dag_id="nyc_taxi_refresh_discovery",
    description="Scheduled TLC refresh, certification, delivery and cleanup",
    start_date=pendulum.datetime(2024, 1, 1, tz="UTC"),
    schedule_interval="0 6 * * *",
    catchup=False,
    max_active_runs=1,
    max_active_tasks=1,
    is_paused_upon_creation=True,
    dagrun_timeout=timedelta(hours=26),
    default_args={
        "owner": "airflow",
        "retries": 0,
        "email_on_failure": False,
        "email_on_retry": False,
    },
    tags=["nyc_taxi", "refresh", "discovery"],
) as dag:
    discover = PythonOperator(
        task_id="discover_refresh_candidate",
        python_callable=execute_discovery,
        execution_timeout=timedelta(minutes=50),
    )

    automatic = PythonOperator(
        task_id="prepare_and_trigger_etl",
        python_callable=execute_automatic_etl,
        op_kwargs={"discovery": discover.output},
        pool=WRITE_POOL,
        execution_timeout=timedelta(hours=24),
    )

    observe = PythonSensor(
        task_id="monitor_etl",
        python_callable=observe_automatic_etl,
        op_kwargs={"result": automatic.output},
        mode="reschedule",
        poke_interval=30,
        timeout=24 * 60 * 60,
        execution_timeout=timedelta(minutes=2),
    )

    certify = PythonOperator(
        task_id="certify_redshift_publication",
        python_callable=execute_publication,
        pool=WRITE_POOL,
        execution_timeout=timedelta(hours=24),
    )

    complete = PythonOperator(
        task_id="complete_refresh",
        python_callable=execute_completion,
        trigger_rule="all_done",
        pool=WRITE_POOL,
        execution_timeout=timedelta(minutes=50),
    )

    discover >> automatic >> observe >> certify >> complete
