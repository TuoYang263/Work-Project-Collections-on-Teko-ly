"""Offline cross-DAG admission and recovery tests; no AWS, SSH or Spark."""

import json
import multiprocessing
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

from scripts.refresh_commit import (
    VerifiedDeliveryEvidence,
    commit_and_acknowledge_delivery,
)
from scripts.refresh_execution import CONF_KEY, DAG_ID, rolling_contract
from scripts.refresh_ownership import (
    admit_manual,
    release_completed_refresh,
    release_manual_success,
    require_write_owner,
)
from scripts.refresh_recovery import (
    CacheObservation,
    ObservationStatus,
    RecoveryAction,
    decide_recovery,
)
from scripts.refresh_state import (
    DeliveryIdentity,
    ExecutionBinding,
    ExecutionOwner,
    PendingCandidate,
    RefreshState,
    RefreshStateError,
    state_from_dict,
    state_to_dict,
)
from scripts.refresh_state_store import RefreshStateConflict, RefreshStateStore
from scripts.run_evidence import finalize_run_evidence, start_run_evidence
from test_refresh_execution import reserve
from test_refresh_state import candidate, committed, pointer


def compete(directory, manual, barrier, result):
    store = RefreshStateStore(Path(directory))
    barrier.wait(timeout=10)
    try:
        if manual:
            store.acquire_manual(
                ExecutionBinding(DAG_ID, "manual"), expected_revision=0
            )
        else:
            store.begin_candidate(candidate(), expected_revision=0)
    except RefreshStateConflict:
        result.put("conflict")
    else:
        result.put("acquired")


class OwnershipTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.store = RefreshStateStore(self.root / "refresh")
        self.store.initialize()
        self.evidence = self.root / "evidence"
        self.manual = ExecutionBinding(DAG_ID, "manual")
        self.run = SimpleNamespace(dag_id=DAG_ID, run_id="manual", conf={})
        self.contract = rolling_contract(PendingCandidate(candidate()))

    def admit(self, acknowledge=None):
        return admit_manual(
            self.store,
            self.run,
            acknowledge=acknowledge or Mock(side_effect=AssertionError),
            directory=self.evidence,
        )

    def guard(self, run=None, contract=None):
        return require_write_owner(
            self.store,
            run or self.run,
            contract or self.contract,
            directory=self.evidence,
        )

    def start(self, binding=None):
        binding = binding or self.manual
        start_run_evidence(
            binding.run_id,
            self.contract,
            dag_id=binding.dag_id,
            directory=self.evidence,
        )

    def commit(self):
        pending = reserve(self.store).pending
        delivery = DeliveryIdentity.from_active_pointer(pointer(pending.execution))
        state = self.store.bind_expected_delivery(
            pending.candidate_id, delivery, expected_revision=self.store.load().revision
        )
        evidence = VerifiedDeliveryEvidence(
            pending.candidate_id, pending.raw_references, pending.execution, delivery
        )
        return state, evidence

    def test_legacy_revision_nine_and_pending_compatibility(self):
        legacy = RefreshState(9, committed(candidate()))
        record = state_to_dict(legacy)
        self.assertEqual(record["schema_version"], 1)
        self.assertEqual(state_from_dict(record), legacy)
        self.store.path.write_text(json.dumps(record))
        before = self.store.path.read_bytes()
        self.assertIsNone(self.store.load().effective_owner)
        self.assertEqual(self.store.path.read_bytes(), before)
        prior = legacy.committed.delivery
        v2 = RefreshState(2, initial_predecessor=prior)
        self.assertEqual(state_to_dict(v2)["schema_version"], 2)
        self.assertEqual(state_from_dict(state_to_dict(v2)), v2)
        old = RefreshState(1, pending=PendingCandidate(candidate()))
        self.store.path.write_text(json.dumps(state_to_dict(old)))
        self.assertEqual(
            self.store.load().effective_owner,
            ExecutionOwner.refresh(candidate().candidate_id),
        )
        with self.assertRaises(RefreshStateConflict):
            self.admit()

    def test_legacy_committed_ack_preflight(self):
        legacy = RefreshState(9, committed(candidate()))
        self.store.path.write_text(json.dumps(state_to_dict(legacy)))
        with self.assertRaises(RefreshStateError):
            self.admit(Mock(return_value=None))
        self.assertEqual(self.store.load(), legacy)
        ack = Mock(return_value=legacy.committed.delivery)
        state = self.admit(ack)
        ack.assert_called_once_with(legacy.committed)
        self.assertEqual(state.revision, 10)
        self.assertEqual(state.effective_owner, ExecutionOwner.manual(self.manual))

    def test_manual_blocks_discovery_and_is_idempotent(self):
        owner = self.admit()
        self.assertEqual(state_to_dict(owner)["schema_version"], 3)
        self.assertEqual(self.admit(), owner)
        self.assertEqual(RefreshStateStore(self.store.directory).load(), owner)
        with self.assertRaises(RefreshStateConflict):
            self.store.begin_candidate(candidate(), expected_revision=owner.revision)
        with self.assertRaises(RefreshStateConflict):
            self.store.acquire_manual(
                ExecutionBinding(DAG_ID, "other"), expected_revision=owner.revision
            )
        with self.assertRaises(RefreshStateConflict):
            self.store._release_reconciled_owner(
                ExecutionOwner.manual(ExecutionBinding(DAG_ID, "other")),
                expected_revision=owner.revision,
            )
        self.assertEqual(self.store.load(), owner)

    def test_refresh_blocks_manual_and_cannot_release_pending(self):
        state = self.store.begin_candidate(candidate(), expected_revision=0)
        with self.assertRaises(RefreshStateConflict):
            self.admit()
        self.assertEqual(
            self.store.begin_candidate(candidate(), expected_revision=state.revision),
            state,
        )
        with self.assertRaises(RefreshStateConflict):
            self.store._release_reconciled_owner(
                state.effective_owner, expected_revision=state.revision
            )
        self.assertEqual(self.store.load(), state)

    def test_cross_process_admission_only_one_wins(self):
        ctx = multiprocessing.get_context("fork")
        barrier, queue = ctx.Barrier(2), ctx.Queue()
        processes = [
            ctx.Process(
                target=compete, args=(str(self.store.directory), manual, barrier, queue)
            )
            for manual in (False, True)
        ]
        for process in processes:
            process.start()
        try:
            self.assertCountEqual(
                [queue.get(timeout=10), queue.get(timeout=10)], ["acquired", "conflict"]
            )
        finally:
            for process in processes:
                process.join(timeout=10)
                if process.is_alive():
                    process.terminate()
                    process.join()
        self.assertEqual([p.exitcode for p in processes], [0, 0])
        self.assertEqual(self.store.load().revision, 1)

    def test_manual_write_requires_owner_running_evidence_and_contract(self):
        with self.assertRaises(RefreshStateConflict):
            self.guard()
        self.admit()
        with self.assertRaises(FileNotFoundError):
            self.guard()
        self.start()
        self.assertIsNone(self.guard())
        with self.assertRaises(RefreshStateConflict):
            self.guard(SimpleNamespace(dag_id=DAG_ID, run_id="wrong", conf={}))
        with self.assertRaises(RefreshStateError):
            self.guard(contract={**self.contract, "mode": "BACKFILL"})
        finalize_run_evidence(
            self.manual.run_id,
            "FAILED",
            dag_id=DAG_ID,
            failure_stage="silver",
            directory=self.evidence,
        )
        with self.assertRaises(RefreshStateError):
            self.guard()
        self.assertEqual(
            self.store.load().effective_owner, ExecutionOwner.manual(self.manual)
        )

    def test_controlled_write_requires_exact_binding_and_active_evidence(self):
        state = reserve(self.store)
        binding = state.pending.execution
        self.start(binding)
        run = SimpleNamespace(
            dag_id=DAG_ID,
            run_id=binding.run_id,
            conf={CONF_KEY: state.pending.candidate_id},
        )
        self.assertEqual(self.guard(run), state.pending)
        run.run_id = "stale"
        with self.assertRaises(RefreshStateError):
            self.guard(run)
        run.run_id = binding.run_id
        finalize_run_evidence(
            binding.run_id, "SUCCEEDED", dag_id=DAG_ID, directory=self.evidence
        )
        with self.assertRaises(RefreshStateError):
            self.guard(run)

    def test_manual_success_release_needs_metadata_and_durable_evidence(self):
        self.admit()
        self.start()
        report = {
            "dag_id": DAG_ID,
            "run_id": self.manual.run_id,
            "dag_state": "success",
            "evidence_status": "SUCCEEDED",
            "evidence_format": "v2",
            "decision": "ALREADY_CONSISTENT",
            "failed_task_ids": [],
        }
        adapter = ModuleType("scripts.reconciliation_airflow")
        adapter.inspect_reconciliation = Mock(return_value=report)
        with patch.dict(sys.modules, {"scripts.reconciliation_airflow": adapter}):
            with self.assertRaises(RefreshStateError):
                release_manual_success(self.store, self.manual, directory=self.evidence)
            finalize_run_evidence(
                self.manual.run_id, "SUCCEEDED", dag_id=DAG_ID, directory=self.evidence
            )
            adapter.inspect_reconciliation.return_value = {
                **report,
                "dag_state": "failed",
            }
            with self.assertRaises(RefreshStateError):
                release_manual_success(self.store, self.manual, directory=self.evidence)
            adapter.inspect_reconciliation.return_value = report
            done = release_manual_success(
                self.store, self.manual, directory=self.evidence
            )
        self.assertIsNone(done.effective_owner)
        self.assertEqual(done.revision, 2)
        with self.assertRaises(RefreshStateError):
            self.admit()
        self.assertIsNone(self.store.load().effective_owner)

    def test_postcommit_ack_loss_and_cleanup_gate(self):
        _, evidence = self.commit()
        with self.assertRaises(OSError):
            commit_and_acknowledge_delivery(
                self.store, evidence, acknowledge=Mock(side_effect=OSError)
            )
        state = self.store.load()
        owner = ExecutionOwner.refresh(evidence.candidate_id)
        self.assertIsNone(state.pending)
        self.assertEqual(state.effective_owner, owner)
        self.assertEqual(
            decide_recovery(
                state, CacheObservation(ObservationStatus.VERIFIED, evidence.delivery)
            ),
            RecoveryAction.RECONCILE_COMPLETION,
        )
        with self.assertRaises(RefreshStateConflict):
            self.admit()
        with self.assertRaises(RefreshStateConflict):
            self.store.begin_candidate(
                candidate(digest="b" * 64), expected_revision=state.revision
            )
        ack = Mock(return_value=evidence.delivery)
        self.assertEqual(
            commit_and_acknowledge_delivery(self.store, evidence, acknowledge=ack),
            state,
        )
        cleanup = Mock(return_value=None)
        with self.assertRaises(RefreshStateError):
            release_completed_refresh(
                self.store,
                evidence.candidate_id,
                acknowledge=ack,
                verify_cleanup=cleanup,
            )
        self.assertEqual(self.store.load(), state)
        cleanup.return_value = evidence.candidate_id
        released = release_completed_refresh(
            self.store, evidence.candidate_id, acknowledge=ack, verify_cleanup=cleanup
        )
        self.assertIsNone(released.effective_owner)
        self.assertEqual(released.committed, state.committed)
        self.assertEqual(released.revision, state.revision + 1)
        self.assertIsNotNone(
            self.store.begin_candidate(
                candidate(digest="b" * 64), expected_revision=released.revision
            ).pending
        )

    def test_schema_rejects_mismatched_owner(self):
        state = self.store.begin_candidate(candidate(), expected_revision=0)
        with self.assertRaises(RefreshStateError):
            replace(state, execution_owner=ExecutionOwner.manual(self.manual))
        record = state_to_dict(state)
        record["execution_owner"]["candidate_id"] = candidate(
            digest="b" * 64
        ).candidate_id
        with self.assertRaises(RefreshStateError):
            state_from_dict(record)

    def test_stale_release_cannot_remove_new_owner(self):
        first = self.admit()
        # Exercise the private CAS primitive in isolation; production release
        # must go through the verified completion functions.
        second = self.store._release_reconciled_owner(
            first.effective_owner, expected_revision=first.revision
        )
        third = self.store.begin_candidate(
            candidate(), expected_revision=second.revision
        )
        with self.assertRaises(RefreshStateConflict):
            self.store._release_reconciled_owner(
                first.effective_owner, expected_revision=first.revision
            )
        self.assertEqual(self.store.load(), third)


if __name__ == "__main__":
    unittest.main()
