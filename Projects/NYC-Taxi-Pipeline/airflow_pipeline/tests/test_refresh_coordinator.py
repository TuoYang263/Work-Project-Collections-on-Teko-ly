"""Exercise the actual local certification, cache activation and atomic commit.

Synthetic reconciliation and file bytes only: no cloud/Parquet/Spark execution.
"""
import hashlib
import json
import multiprocessing
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import serving_cache_activation as activation
from scripts import serving_cache_store as cache_store
from scripts.redshift_copy_plan import build_copy_plan
from scripts.redshift_publication_plan import build_publication_plan
from scripts.redshift_publication_coordinator import active_identity, activation_request
from scripts.redshift_reconciliation import BUSINESS_METRICS
from scripts.redshift_sql_executor import fingerprint
from scripts.refresh_coordinator import (
    register_historical_cache, prepare_certified_delivery, recover_and_commit,
)
from scripts.refresh_commit import VerifiedDeliveryEvidence
from scripts.refresh_recovery import RecoveryAction as Action
from scripts.refresh_ownership import release_completed_refresh
from scripts.refresh_state import DeliveryIdentity, RefreshStateError
from scripts.refresh_state_store import (
    RefreshStateStore, RefreshStateConflict, RefreshStateDurabilityError,
)
from scripts.serving_snapshot_integrity import TABLES
from test_refresh_execution import reserve, publish_receipt, staged_manifest
from test_refresh_state import candidate


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def certificate(root, lineage, predecessor=None, audit_id="a" * 32):
    """Build deterministic, synthetically reconciled artifacts with real validators."""
    manifest = staged_manifest(lineage)
    release_id = manifest["gold_release_id"]
    source_dir = root / release_id
    manifest["r1_inventory_sha256"] = "b" * 64
    manifest["tables"] = {}
    bucket = "nyc-test-bucket"
    prefix = f"s3://{bucket}/serving/releases/{release_id}"
    for table in TABLES:
        folder = source_dir / table
        folder.mkdir(parents=True, exist_ok=True)
        payload = f"synthetic-{table}".encode()
        filename = "part-00000-test.parquet"
        (folder / filename).write_bytes(payload)
        staging = f"{table}_r{digest(release_id.encode())[:12]}"
        manifest["tables"][table] = {
            "row_count": 3, "columns": ["value"], "staging_table": staging,
            "create_table_sql": f'CREATE TABLE nyc_stage."{staging}" (\n  "value" BIGINT\n);',
            "copy_manifest": f"{prefix}/copy_manifests/{table}.json",
            "files": [{"url": f"{prefix}/{table}/{filename}", "size_bytes": len(payload),
                       "sha256": digest(payload)}],
        }
    raw = json.dumps(manifest, sort_keys=True).encode()
    plan = build_copy_plan(raw, approved_sha256=digest(raw), bucket=bucket, release_id=release_id)
    plan_bytes = (json.dumps(plan, indent=2, sort_keys=True) + "\n").encode()
    deployment = {
        "namespace_arn": "arn:aws:redshift-serverless:eu-central-1:123456789012:namespace/"
                         "87654321-4321-4321-4321-210987654321",
        "workgroup_arn": "arn:aws:redshift-serverless:eu-central-1:123456789012:workgroup/"
                         "12345678-1234-1234-1234-123456789012",
        "database": "nyc_v2",
    }
    report = {
        "schema_version": 1, "status": "RECONCILED", "publication_allowed": False,
        "audit_id": audit_id, "gold_release_id": release_id,
        "plan_sha256": digest(plan_bytes), "manifest_sha256": digest(raw),
        **deployment, "tables": {},
    }
    for table in plan["tables"]:
        name = table["table"]
        totals = {"row_count": 3, "metrics": {k: 1 for k in BUSINESS_METRICS[name]}}
        report["tables"][name] = {
            "status": "PASS", "staging_table": table["staging_table"], "schema": table["columns"],
            "expected": totals, "actual": totals,
            "schema_statement_id": f"schema-{name}", "metrics_statement_id": f"metrics-{name}",
        }
    publication = build_publication_plan(
        plan_bytes, raw, approved_plan_sha256=digest(plan_bytes),
        approved_manifest_sha256=digest(raw), bucket=bucket, release_id=release_id,
        reconciliation=report, deployment=deployment, expected_active=predecessor,
    )
    _, sqls = activation_request(publication, predecessor)
    publication.update(status="PUBLISHED_VERIFIED", previous_active=predecessor,
                       active_release=active_identity(publication), sql_sha256=fingerprint(sqls))
    return dict(source_dir=source_dir, manifest_bytes=raw, publication=publication,
                reconciliation=report)


def competing_commit(directory, evidence, revision, barrier, queue):
    try:
        barrier.wait(timeout=10)
        state = RefreshStateStore(Path(directory)).commit_verified_delivery(
            evidence.candidate_id, evidence, expected_revision=revision
        )
        queue.put(("ok", state.revision))
    except RefreshStateConflict:
        queue.put(("conflict", None))
    except Exception as exc:
        queue.put(("error", repr(exc)))


class RefreshCoordinatorTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.cache = self.root / "cache"
        self.cache.mkdir()
        self.evidence_dir = self.root / "evidence"
        self.store = RefreshStateStore(self.root / "refresh")
        self.store.initialize()

    def historical(self):
        historical = {
            "gold_release_id": "airflow-historical", "gold_delta_versions": {name: 0 for name in TABLES},
            "logical_window": {"start": "2023-01-01", "end_exclusive": "2023-04-01",
                               "anchor": "PICKUP_DATETIME"},
        }
        args = certificate(self.root, historical)
        return activation.activate_certified_release(self.cache, **args, expected_active=None)

    def prepare(self, predecessor=None):
        state = reserve(self.store)
        lineage = publish_receipt(state.pending, self.root, self.evidence_dir)
        inputs = certificate(self.root, lineage, predecessor, audit_id="c" * 32)
        state = prepare_certified_delivery(
            self.store, self.cache, **inputs, expected_revision=state.revision,
            directory=self.evidence_dir,
        )
        return state, inputs

    def recover(self, inputs=None):
        args = {k: v for k, v in (inputs or {}).items() if k != "source_dir"}
        return recover_and_commit(self.store, self.cache, **args, directory=self.evidence_dir)

    def test_first_refresh_from_historical_cache(self):
        old = self.historical()
        self.assertEqual(self.recover()[0], Action.STOP)
        adopted = register_historical_cache(
            self.store, self.cache, approved_activation_id=old["activation_id"], expected_revision=0
        )
        self.assertIsNone(adopted.committed_sources)
        self.assertEqual(self.store.load(), adopted)
        self.assertEqual(self.recover()[0], Action.IDLE)
        state, inputs = self.prepare(active_identity(old))
        self.assertEqual(self.recover()[0], Action.RETRY_DELIVERY)
        activation.activate_certified_release(self.cache, **inputs, expected_active=old["activation_id"])
        self.assertEqual(self.recover()[0], Action.STOP)  # pointer alone is insufficient
        action, committed = self.recover(inputs)
        self.assertEqual(action, Action.COMMIT)
        self.assertEqual(committed.revision, state.revision + 1)
        self.assertIsNone(committed.initial_predecessor)
        self.assertIsNone(committed.pending)
        self.assertEqual(self.recover(inputs)[0], Action.RECONCILE_COMPLETION)

    def test_next_revision_preserves_committed_until_new_activation(self):
        state, inputs = self.prepare()
        first = activation.activate_certified_release(self.cache, **inputs, expected_active=None)
        _, old = self.recover(inputs)
        # This is a local synthetic delivery fixture with no temporary stack;
        # use trusted test adapters, never these lambdas in the live runtime.
        release_completed_refresh(
            self.store, old.committed.candidate_id,
            acknowledge=lambda c: c.delivery, verify_cleanup=lambda c: c.candidate_id,
        )
        next_state = reserve(self.store, value=candidate(digest="b" * 64), run_id="manual__second")
        self.assertEqual(next_state.committed, old.committed)
        lineage = publish_receipt(next_state.pending, self.root, self.evidence_dir)
        successor = certificate(self.root, lineage, active_identity(first), audit_id="d" * 32)
        bound = prepare_certified_delivery(
            self.store, self.cache, **successor, expected_revision=next_state.revision,
            directory=self.evidence_dir,
        )
        self.assertEqual(bound.committed, old.committed)
        self.assertEqual(self.recover(successor)[0], Action.RETRY_DELIVERY)
        activation.activate_certified_release(
            self.cache, **successor, expected_active=first["activation_id"]
        )
        action, updated = self.recover(successor)
        self.assertEqual(action, Action.COMMIT)
        self.assertNotEqual(updated.committed.candidate_id, old.committed.candidate_id)

    def test_wrong_historical_approval(self):
        self.historical()
        with self.assertRaises(RefreshStateError):
            register_historical_cache(self.store, self.cache, approved_activation_id="wrong",
                                      expected_revision=0)
        self.assertEqual(self.store.load().revision, 0)

    def test_interrupted_activation_and_recovery(self):
        state, inputs = self.prepare()
        self.assertEqual(self.recover(inputs)[0], Action.RETRY_DELIVERY)
        activation.activate_certified_release(self.cache, **inputs, expected_active=None)
        with patch("scripts.refresh_state_store.os.replace", side_effect=OSError("injected")):
            with self.assertRaises(OSError):
                self.recover(inputs)
        self.assertEqual(self.store.load(), state)
        self.assertEqual(self.recover(inputs)[0], Action.COMMIT)

    def test_directory_fsync_uncertain_then_recover(self):
        state, inputs = self.prepare()
        activation.activate_certified_release(self.cache, **inputs, expected_active=None)
        # load(), commit read(), then commit's after-replace fsync.
        with patch("scripts.refresh_state_store._fsync_directory",
                   side_effect=[None, None, OSError("injected")]):
            with self.assertRaises(RefreshStateDurabilityError):
                self.recover(inputs)
        self.assertEqual(self.store.load().revision, state.revision + 1)
        self.assertEqual(self.recover(inputs)[0], Action.RECONCILE_COMPLETION)

    def test_tampered_active_file_stops(self):
        state, inputs = self.prepare()
        pointer = activation.activate_certified_release(self.cache, **inputs, expected_active=None)
        path = self.cache / "releases" / pointer["gold_release_id"] / TABLES[0] / "part-00000-test.parquet"
        path.write_bytes(b"tampered")
        self.assertEqual(self.recover(inputs)[0], Action.STOP)
        self.assertEqual(self.store.load(), state)

    def test_staged_cert_wrong_versions_rejected_before_binding(self):
        state = reserve(self.store)
        lineage = publish_receipt(state.pending, self.root, self.evidence_dir)
        bad = {**lineage, "gold_delta_versions": {name: 999 for name in TABLES}}
        inputs = certificate(self.root, bad)
        with self.assertRaises(RefreshStateError):
            prepare_certified_delivery(self.store, self.cache, **inputs,
                                       expected_revision=state.revision, directory=self.evidence_dir)
        self.assertEqual(self.store.load(), state)

    def test_publication_lock_excludes_recovery(self):
        with cache_store._publish_lock(self.cache):
            with self.assertRaises(BlockingIOError):
                self.recover()

    def test_commit_cas_two_processes(self):
        state, _ = self.prepare()
        pending = state.pending
        e = VerifiedDeliveryEvidence(pending.candidate_id, pending.raw_references,
                                     pending.execution, pending.expected_delivery)
        ctx = multiprocessing.get_context("fork")
        barrier, queue = ctx.Barrier(2), ctx.Queue()
        jobs = [ctx.Process(target=competing_commit, args=(
            str(self.store.directory), e, state.revision, barrier, queue
        )) for _ in range(2)]
        for job in jobs:
            job.start()
        try:
            results = [queue.get(timeout=10) for _ in jobs]
            self.assertCountEqual(results, [("ok", state.revision + 1), ("conflict", None)])
        finally:
            for job in jobs:
                job.join(timeout=10)
                if job.is_alive():
                    job.terminate()
                    job.join()
        self.assertIsNone(self.store.load().pending)


if __name__ == "__main__":
    unittest.main()
