from datetime import timedelta
from unittest.mock import Mock

import pytest

pytest.importorskip("airflow")

import pendulum

from dags import nyc_taxi_refresh_discovery_dag as discovery_dag
from scripts.refresh_discovery import (
    DiscoveryAction,
    DiscoveryOutcome,
)


def test_dag_configuration():
    dag = discovery_dag.dag

    assert dag.dag_id == "nyc_taxi_refresh_discovery"
    assert dag.catchup is False
    assert dag.max_active_runs == 1
    assert dag.max_active_tasks == 1
    assert dag.is_paused_upon_creation is True
    assert dag.dagrun_timeout == timedelta(hours=26)


def test_dag_uses_one_scheduler_and_rescheduling_sensor():
    from scripts.refresh_ownership import WRITE_POOL

    dag = discovery_dag.dag
    assert set(dag.task_ids) == {
        "discover_refresh_candidate",
        "prepare_and_trigger_etl",
        "monitor_etl",
        "certify_redshift_publication",
        "complete_refresh",
    }
    task = dag.get_task("discover_refresh_candidate")
    trigger = dag.get_task("prepare_and_trigger_etl")
    monitor = dag.get_task("monitor_etl")
    assert task.retries == trigger.retries == monitor.retries == 0
    assert task.execution_timeout == timedelta(minutes=50)
    assert task.downstream_task_ids == {"prepare_and_trigger_etl"}
    assert trigger.downstream_task_ids == {"monitor_etl"}
    assert trigger.pool == WRITE_POOL
    assert monitor.pool != WRITE_POOL
    assert monitor.mode == "reschedule"
    assert monitor.timeout == 86400
    certify = dag.get_task("certify_redshift_publication")
    complete = dag.get_task("complete_refresh")
    assert monitor.downstream_task_ids == {"certify_redshift_publication"}
    assert certify.downstream_task_ids == {"complete_refresh"}
    assert certify.pool == complete.pool == WRITE_POOL
    assert certify.retries == complete.retries == 0
    assert complete.trigger_rule == "all_done"
    assert not complete.downstream_task_ids


@pytest.mark.parametrize(
    "day, expected_force",
    [
        (14, True),  # Monday
        (15, False),  # Tuesday
        (16, False),  # Wednesday
        (17, False),  # Thursday
        (18, False),  # Friday
        (19, False),  # Saturday
        (20, False),  # Sunday
    ],
)
def test_weekly_safety_verification(
    monkeypatch,
    day,
    expected_force,
):
    store = Mock()
    transport = Mock()
    monkeypatch.setattr(
        discovery_dag.SSHTransport, "from_environment", Mock(return_value=transport)
    )

    monkeypatch.setattr(
        discovery_dag,
        "RefreshStateStore",
        Mock(return_value=store),
    )

    runner = Mock(
        return_value=DiscoveryOutcome(
            action=DiscoveryAction.NO_CHANGE,
            candidate_id=None,
            state_revision=3,
        )
    )

    monkeypatch.setattr(
        discovery_dag,
        "run_discovery",
        runner,
    )

    result = discovery_dag.execute_discovery(
        data_interval_start=pendulum.datetime(2026, 12, day, 6, tz="UTC")
    )

    runner.assert_called_once()

    args, kwargs = runner.call_args

    assert args[0] is store
    assert kwargs["force_content_verification"] is expected_force
    assert kwargs["acknowledge"] is transport.acknowledge
    assert kwargs["observe"] is transport.observe

    assert result == {
        "action": "NO_CHANGE",
        "candidate_id": None,
        "state_revision": 3,
        "force_content_verification": expected_force,
    }


def test_discovery_failure_propagates(monkeypatch):
    monkeypatch.setattr(
        discovery_dag.SSHTransport, "from_environment", Mock(return_value=Mock())
    )
    runner = Mock(side_effect=RuntimeError("Discovery failed"))

    monkeypatch.setattr(
        discovery_dag,
        "run_discovery",
        runner,
    )

    with pytest.raises(
        RuntimeError,
        match="Discovery failed",
    ):
        discovery_dag.execute_discovery(
            data_interval_start=pendulum.datetime(2026, 12, 14, 6, tz="UTC")
        )


def test_missing_transport_config_fails_before_discovery(monkeypatch):
    from scripts.refresh_state import RefreshStateError

    runner = Mock()
    monkeypatch.setattr(discovery_dag, "run_discovery", runner)
    monkeypatch.setattr(
        discovery_dag.SSHTransport,
        "from_environment",
        Mock(side_effect=RefreshStateError("Missing delivery configuration")),
    )

    with pytest.raises(RefreshStateError, match="Missing delivery configuration"):
        discovery_dag.execute_discovery(
            data_interval_start=pendulum.datetime(2026, 12, 14, 6, tz="UTC")
        )
    runner.assert_not_called()
