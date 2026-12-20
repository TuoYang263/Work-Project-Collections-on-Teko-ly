"""Offline rolling execution and receipt verification (no Spark or AWS)."""
import json
import tempfile
import sys
from types import ModuleType
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from scripts.gold_release_plan import build_gold_release_spec
from scripts.refresh_execution import (
    DAG_ID, CONF_KEY, bound_pending, rolling_contract, check_inputs,
    capture_published_lineage, load_successful_lineage, verify_staged_lineage,
    reserve_failed_run_retry,
)
from scripts.refresh_state import ExecutionBinding, RefreshStateError
from scripts.refresh_state_store import RefreshStateStore, RefreshStateConflict
from scripts.run_evidence import start_run_evidence, finalize_run_evidence, load_run_evidence
from scripts.serving_snapshot_integrity import TABLES
from test_refresh_state import candidate, references


def reserve(store, *, value=None, run_id="manual__refresh"):
    value = value or candidate()
    state = store.load()
    state = store.begin_candidate(value, expected_revision=state.revision)
    for ref in references(value):
        state = store.record_raw_reference(value.candidate_id, ref, expected_revision=state.revision)
    return store.bind_execution(value.candidate_id, dag_id=DAG_ID, run_id=run_id,
                                expected_revision=state.revision)


def publish_receipt(pending, base, directory, *, finalize=True):
    binding = pending.execution
    contract = rolling_contract(pending)
    spec = build_gold_release_spec(dag_id=binding.dag_id, run_id=binding.run_id, base_dir=str(base))
    start_run_evidence(binding.run_id, contract, dag_id=binding.dag_id, directory=directory)
    manifest = Path(spec["active_manifest"])
    manifest.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "schema_version": 1, "release_id": binding.gold_release_id,
        "logical_window": contract["logical_window"],
        "table_paths": {name: str(Path(spec["candidate_root"]) / name) for name in TABLES},
        "table_versions": {name: index for index, name in enumerate(TABLES)},
    }
    manifest.write_text(json.dumps(data))
    lineage = capture_published_lineage(
        pending, execution_contract=contract, bronze_references=check_inputs(pending, contract),
        release_spec=spec, base_dir=base, directory=directory,
    )
    if finalize:
        finalize_run_evidence(binding.run_id, "SUCCEEDED", dag_id=binding.dag_id, directory=directory)
    return lineage


def staged_manifest(lineage):
    return {key: lineage[key] for key in ("gold_release_id", "logical_window", "gold_delta_versions")} | {
        "schema_version": 2
    }


class RefreshExecutionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.directory = self.root / "evidence"
        self.store = RefreshStateStore(self.root / "refresh")
        self.store.initialize()
        self.state = reserve(self.store)
        self.pending = self.state.pending
        self.binding = self.pending.execution
        self.conf = {CONF_KEY: self.pending.candidate_id}

    def test_exact_reservation_and_cross_year(self):
        result = bound_pending(self.store, dag_id=DAG_ID, run_id=self.binding.run_id, conf=self.conf)
        self.assertEqual(result, self.pending)
        contract = rolling_contract(result)
        self.assertEqual(contract["read_scope"]["raw_file_months"],
                         ["2026-10", "2026-11", "2026-12", "2027-01"])
        self.assertEqual(contract["window_end_exclusive"], "2027-02-01")
        self.assertEqual(len(check_inputs(result, contract)), 4)

    def test_reject_arbitrary_trigger(self):
        for dag, run, conf in [
            ("other", self.binding.run_id, self.conf),
            (DAG_ID, "wrong", self.conf),
            (DAG_ID, self.binding.run_id, {CONF_KEY: "wrong"}),
            (DAG_ID, self.binding.run_id, {**self.conf, "months": [1]}),
        ]:
            with self.subTest(dag=dag, run=run, conf=conf), self.assertRaises(RefreshStateError):
                bound_pending(self.store, dag_id=dag, run_id=run, conf=conf)

    def test_reject_wrong_exact_raw_version_and_contract(self):
        contract = rolling_contract(self.pending)
        refs = check_inputs(self.pending, contract)
        refs[0]["manifest_version_id"] = "different"
        with self.assertRaises(RefreshStateError):
            check_inputs(self.pending, contract, refs)
        with self.assertRaises(RefreshStateError):
            check_inputs(self.pending, {**contract, "window_start": "2023-01-01"})

    def test_lineage_requires_successful_terminal_run(self):
        lineage = publish_receipt(self.pending, self.root, self.directory, finalize=False)
        with self.assertRaises(RefreshStateError):
            load_successful_lineage(self.pending, directory=self.directory)
        finalize_run_evidence(self.binding.run_id, "SUCCEEDED", dag_id=DAG_ID, directory=self.directory)
        self.assertEqual(load_successful_lineage(self.pending, directory=self.directory), lineage)
        self.assertEqual(verify_staged_lineage(
            self.pending, json.dumps(staged_manifest(lineage)).encode(), directory=self.directory
        ), lineage)

    def test_success_without_receipt_is_not_proof(self):
        start_run_evidence(self.binding.run_id, rolling_contract(self.pending),
                           dag_id=DAG_ID, directory=self.directory)
        finalize_run_evidence(self.binding.run_id, "SUCCEEDED", dag_id=DAG_ID, directory=self.directory)
        with self.assertRaises(RefreshStateError):
            load_successful_lineage(self.pending, directory=self.directory)

    def test_staged_wrong_versions_or_identity(self):
        lineage = publish_receipt(self.pending, self.root, self.directory)
        for key, wrong in [
            ("gold_release_id", "other"),
            ("gold_delta_versions", {name: 42 for name in TABLES}),
            ("gold_delta_versions", {name: False for name in TABLES}),
            ("logical_window", {}),
        ]:
            with self.subTest(key=key, wrong=wrong), self.assertRaises(RefreshStateError):
                verify_staged_lineage(self.pending, json.dumps(
                    {**staged_manifest(lineage), key: wrong}
                ).encode(), directory=self.directory)

    def test_lineage_rejects_mutated_pin(self):
        publish_receipt(self.pending, self.root, self.directory)
        modified = replace(self.pending, raw_references=(
            replace(self.pending.raw_references[0], raw_version_id="different"),
            *self.pending.raw_references[1:],
        ))
        with self.assertRaises(RefreshStateError):
            load_successful_lineage(modified, directory=self.directory)

    def test_gold_manifest_wrong_release_rejected(self):
        publish_receipt(self.pending, self.root, self.directory, finalize=False)
        spec = build_gold_release_spec(dag_id=DAG_ID, run_id=self.binding.run_id, base_dir=str(self.root))
        path = Path(spec["active_manifest"])
        manifest = json.loads(path.read_bytes())
        manifest["release_id"] = "other"
        path.write_text(json.dumps(manifest))
        with self.assertRaises(RefreshStateError):
            capture_published_lineage(
                self.pending, execution_contract=rolling_contract(self.pending),
                bronze_references=check_inputs(self.pending, rolling_contract(self.pending)),
                release_spec=spec, base_dir=self.root, directory=self.directory,
            )

    def test_terminal_record_cannot_be_rewritten(self):
        publish_receipt(self.pending, self.root, self.directory)
        from scripts.run_evidence import record_refresh_lineage
        with self.assertRaises(RuntimeError):
            record_refresh_lineage(self.binding.run_id, DAG_ID, {}, directory=self.directory)
        self.assertEqual(load_run_evidence(self.binding.run_id, dag_id=DAG_ID,
                                         directory=self.directory)["status"], "SUCCEEDED")


    def test_explicit_failed_retry_requires_authoritative_failure(self):
        start_run_evidence(self.binding.run_id, rolling_contract(self.pending),
                           dag_id=DAG_ID, directory=self.directory)
        finalize_run_evidence(self.binding.run_id, "FAILED", failure_stage="bronze_ingest_delta",
                              dag_id=DAG_ID, directory=self.directory)
        adapter = ModuleType("scripts.reconciliation_airflow")
        def inspect(dag_id, run_id, **kwargs):
            if run_id == self.binding.run_id:
                return {"dag_state": "failed", "evidence_status": "FAILED",
                        "evidence_format": "v2", "decision": "ALREADY_CONSISTENT"}
            raise LookupError("Not found")
        adapter.inspect_reconciliation = inspect
        with patch.dict(sys.modules, {"scripts.reconciliation_airflow": adapter}):
            for verifier in (None, lambda binding: None):
                with self.assertRaises(RefreshStateError):
                    reserve_failed_run_retry(
                        self.store, old_execution=self.binding, new_run_id="manual__retry",
                        expected_revision=self.state.revision, directory=self.directory,
                        verify_quiescence=verifier,
                    )
                self.assertEqual(self.store.load(), self.state)
            retried = reserve_failed_run_retry(
                self.store, old_execution=self.binding, new_run_id="manual__retry",
                expected_revision=self.state.revision, directory=self.directory,
                verify_quiescence=lambda binding: binding,
            )
        self.assertEqual(retried.pending.raw_references, self.pending.raw_references)
        self.assertEqual(retried.pending.candidate_id, self.pending.candidate_id)
        self.assertNotEqual(retried.pending.execution.gold_release_id, self.binding.gold_release_id)

    def test_retry_running_or_ambiguous_stops(self):
        adapter = ModuleType("scripts.reconciliation_airflow")
        adapter.inspect_reconciliation = lambda *a, **k: {
            "dag_state": "running", "evidence_status": "RUNNING",
            "evidence_format": "v2", "decision": "WAIT",
        }
        with patch.dict(sys.modules, {"scripts.reconciliation_airflow": adapter}):
            with self.assertRaises(RefreshStateError):
                reserve_failed_run_retry(
                    self.store, old_execution=self.binding, new_run_id="manual__retry",
                    expected_revision=self.state.revision, directory=self.directory,
                    verify_quiescence=lambda binding: binding,
                )
        self.assertEqual(self.store.load(), self.state)


if __name__ == "__main__":
    unittest.main()
