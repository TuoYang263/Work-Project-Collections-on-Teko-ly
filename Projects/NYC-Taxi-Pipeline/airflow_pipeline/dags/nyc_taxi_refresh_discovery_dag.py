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
from scripts.refresh_ownership import WRITE_POOL
from scripts.refresh_ssh_transport import SSHTransport
from scripts import get_logger

logger = get_logger("nyc_taxi_refresh_discovery")


def execute_discovery(**context):
    interval_start = context["data_interval_start"]

    # Weekly safety verification on Monday (UTC).
    force_verification = interval_start.in_timezone("UTC").weekday() == 0

    transport = SSHTransport.from_environment()
    with requests.Session() as session:
        outcome = run_discovery(
            RefreshStateStore(),
            session,
            acknowledge=transport.acknowledge,
            observe=transport.observe,
            force_content_verification=force_verification,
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
    result = prepare_and_trigger(RefreshStateStore(), discovery)
    logger.info("[REFRESH] %s", result)
    return result


def observe_automatic_etl(result):
    return monitor_child(RefreshStateStore(), result)


with DAG(
    dag_id="nyc_taxi_refresh_discovery",
    description="Scheduled TLC discovery, safety verification and authorized ETL",
    start_date=pendulum.datetime(2024, 1, 1, tz="UTC"),
    schedule_interval="0 6 * * *",
    catchup=False,
    max_active_runs=1,
    max_active_tasks=1,
    is_paused_upon_creation=True,
    dagrun_timeout=timedelta(hours=25),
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

    discover >> automatic >> observe
