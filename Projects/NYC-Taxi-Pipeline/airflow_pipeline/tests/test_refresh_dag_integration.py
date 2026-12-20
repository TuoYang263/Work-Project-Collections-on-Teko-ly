"""Airflow task wiring and safe manual routing. No actual compute."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from scripts.refresh_execution import DAG_ID, CONF_KEY, rolling_contract, check_inputs
from scripts.refresh_state_store import RefreshStateStore
from scripts.refresh_state import RefreshStateError
from test_refresh_execution import reserve
from scripts.refresh_ownership import require_write_owner, WRITE_POOL
from scripts.run_evidence import start_run_evidence
from scripts.refresh_state import ExecutionBinding
from scripts.refresh_state_store import RefreshStateConflict


class RefreshDagTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import airflow  # noqa: F401
        except ModuleNotFoundError as exc:
            if exc.name == "airflow":
                raise unittest.SkipTest("Airflow runtime is not installed")
            raise
        from dags import nyc_taxi_medallion_dag
        cls.module = nyc_taxi_medallion_dag

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.evidence = Path(temp.name) / "evidence"
        self.store = RefreshStateStore(Path(temp.name) / "refresh")
        self.store.initialize()
        self.pending = reserve(self.store).pending
        self.contract = rolling_contract(self.pending)
        start_run_evidence(self.pending.execution.run_id, self.contract,
                           dag_id=DAG_ID, directory=self.evidence)
        self.guard_patch = patch.object(
            self.module, "require_write_owner",
            side_effect=lambda store, run, contract: require_write_owner(
                store, run, contract, directory=self.evidence
            ),
        )
        self.guard_patch.start()
        self.addCleanup(self.guard_patch.stop)
        self.context = {"dag_run": SimpleNamespace(
            dag_id=DAG_ID, run_id=self.pending.execution.run_id,
            conf={CONF_KEY: self.pending.candidate_id},
        )}

    def test_graph(self):
        dag = self.module.dag
        self.assertEqual(dag.max_active_runs, 1)
        self.assertFalse(dag.catchup)
        self.assertIsNone(dag.schedule_interval)
        self.assertEqual(dag.get_task("ingest_raw_to_s3").python_callable,
                         self.module.resolve_raw_inputs)
        self.assertEqual(dag.get_task("publish_full_refresh").op_kwargs[
            "bronze_references"].operator.task_id, "bronze_ingest_delta")
        for task_id in ("ingest_raw_to_s3", "bronze_ingest_delta", "silver_clean_delta",
                        "gold_aggregate_delta", "publish_full_refresh", "gold_backfill_delta",
                        "quality_backfill"):
            self.assertEqual(dag.get_task(task_id).pool, WRITE_POOL)
        for task_id in ("silver_clean_delta", "gold_aggregate_delta",
                        "gold_backfill_delta", "quality_backfill"):
            self.assertEqual(dag.get_task(task_id).python_callable, self.module.execute_owned_stage)
        self.assertNotIn("publish_full_refresh",
                         dag.get_task("gold_backfill_delta").downstream_task_ids)

    def test_controlled_trigger_and_raw_pin_bypass(self):
        with patch.object(self.module, "RefreshStateStore", return_value=self.store),                 patch.object(self.module, "start_pipeline_run") as start,                 patch.object(self.module, "run_raw_ingestion") as legacy,                 patch.object(self.module, "submit_stage") as submit:
            contract = self.module.validate_execution_contract(**self.context)
            self.assertEqual(contract, self.contract)
            start.assert_called_once()
            refs = self.module.resolve_raw_inputs(contract, **self.context)
            self.assertEqual(refs, check_inputs(self.pending, contract))
            self.assertEqual(self.module.execute_bronze(contract, refs, **self.context), refs)
            submit.assert_called_once_with(stage="bronze", execution_contract=contract,
                                           raw_references=refs)
            legacy.assert_not_called()

    def test_wrong_reserved_run_does_not_start(self):
        self.context["dag_run"].run_id = "wrong-run"
        with patch.object(self.module, "RefreshStateStore", return_value=self.store),                 patch.object(self.module, "start_pipeline_run") as start:
            with self.assertRaises(RefreshStateError):
                self.module.validate_execution_contract(**self.context)
            start.assert_not_called()

    def test_subprocess_failure_has_no_bronze_receipt(self):
        with patch.object(self.module, "RefreshStateStore", return_value=self.store),                 patch.object(self.module, "submit_stage", side_effect=RuntimeError("failed")):
            with self.assertRaises(RuntimeError):
                self.module.execute_bronze(self.contract, check_inputs(self.pending, self.contract),
                                           **self.context)

    def test_failed_publish_cannot_record_lineage(self):
        from scripts.gold_release_plan import build_gold_release_spec
        spec = build_gold_release_spec(
            dag_id=DAG_ID, run_id=self.pending.execution.run_id,
            base_dir=self.module.project_config.BASE_DIR,
        )
        with patch.object(self.module, "RefreshStateStore", return_value=self.store), patch.object(
            self.module, "submit_stage", side_effect=RuntimeError("failed")
        ), patch.object(self.module, "capture_published_lineage") as capture:
            with self.assertRaises(RuntimeError):
                self.module.execute_publish(
                    self.contract, spec, check_inputs(self.pending, self.contract), **self.context
                )
            capture.assert_not_called()

    def test_all_owned_stage_writers_reject_wrong_run(self):
        self.context["dag_run"].run_id = "wrong-run"
        with patch.object(self.module, "RefreshStateStore", return_value=self.store), patch.object(
            self.module, "submit_stage"
        ) as submit:
            for stage in ("silver", "gold", "quality"):
                with self.subTest(stage=stage), self.assertRaises(RefreshStateError):
                    self.module.execute_owned_stage(stage, self.contract, **self.context)
            submit.assert_not_called()

    def test_legacy_and_backfill_routing_preserved(self):
        self.context["dag_run"].conf = {}
        with patch.object(self.module, "RefreshStateStore", return_value=self.store), patch.object(
            self.module, "run_raw_ingestion", return_value=["legacy"]
        ) as legacy:
            with self.assertRaises(RefreshStateConflict):
                self.module.resolve_raw_inputs(self.contract, **self.context)
            legacy.assert_not_called()
        manual_store = RefreshStateStore(self.evidence.parent / "manual-state")
        manual_store.initialize()
        manual_run = "manual__independent"
        self.context["dag_run"].run_id = manual_run
        manual_store.acquire_manual(ExecutionBinding(DAG_ID, manual_run),
                                    expected_revision=0)
        start_run_evidence(manual_run, self.contract, dag_id=DAG_ID, directory=self.evidence)
        with patch.object(self.module, "RefreshStateStore", return_value=manual_store), patch.object(
            self.module, "run_raw_ingestion", return_value=["legacy"]
        ) as legacy:
            self.assertEqual(self.module.resolve_raw_inputs(self.contract, **self.context), ["legacy"])
            legacy.assert_called_once_with(execution_contract=self.contract)
        self.assertEqual(self.module.route_execution(self.contract), "ingest_raw_to_s3")
        self.assertEqual(self.module.route_execution({
            "mode": "BACKFILL", "execution_scope": "GOLD_ONLY", "write_scope": "WINDOW_REPLACE"
        }), "gold_backfill_delta")


if __name__ == "__main__":
    unittest.main()
